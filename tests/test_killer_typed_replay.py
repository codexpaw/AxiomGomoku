import random
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

from training import killer_replay_buffer as replay
from training.killer_trainer import KillerTrainer


def put(buf, ordinal, *, side=9, label=0, verified=False):
    rng = np.random.default_rng(ordinal)
    black = rng.choice(np.arange(side*side), size=5, replace=False)
    free = np.ones(side*side, dtype=bool)
    free[black] = False
    feat = np.zeros((21,side,side), dtype=np.float32)
    feat[0].flat[black] = 1
    feat[6] = 1
    feat[7].flat[:] = free
    feat[20].flat[:] = free
    pi = rng.uniform(size=side*side)
    return buf.add_observation(feat,label,free,pi.argmax(),pi,verified=verified)


def snapshot(buf):
    return [(p.identity(i), p[i].belief.tobytes(), p[i].feat.tobytes(),
             p[i].candidate_mask.tobytes(), None if p[i].target_probs is None else p[i].target_probs.tobytes(),
             p[i].target_move, p[i].verified)
             for p in (buf.win_buffer,buf.loss_buffer,buf.none_buffer) for i in range(len(p))]


def test_ring_save_roundtrip_and_future_evictions(tmp_path):
    a = replay.KillerReplayBuffer(30)
    for i in range(60):
        put(a,i,side=9 if i%2 else 15,label=i%3,verified=i%3!=2 and i%7==0)
    assert len(a)==30 and all(getattr(a,n+"_pos") for n in ("win","loss","none"))
    file=tmp_path/"p.pt"
    a.save_to_disk(file)
    assert replay.read_replay(file)["schema_version"] == 8
    b=replay.KillerReplayBuffer(30)
    assert b.load_from_disk(file)==len(a)
    assert snapshot(a)==snapshot(b)
    assert a.hash_to_slot==b.hash_to_slot
    random.seed(334); aa=a.sample_packed_batch()
    random.seed(334); bb=b.sample_packed_batch()
    for k,x in aa.items():
        assert torch.equal(x,bb[k]) if isinstance(x,torch.Tensor) else x==bb[k]
    for i in range(60,110):
        for obj in (a,b):
            put(obj,i,side=9 if i%2 else 15,label=i%3)
        assert a.hash_to_slot==b.hash_to_slot
    assert snapshot(a)==snapshot(b)
    shrink=replay.KillerReplayBuffer(12)
    assert 0 < shrink.load_from_disk(file) <= 12


def test_snapshot_does_not_block_mutation_and_is_released(tmp_path,monkeypatch):
    buf=replay.KillerReplayBuffer(13)
    for i in range(18):
        put(buf,i,label=i%3)
    expected=snapshot(buf)
    entered=threading.Event()
    proceed=threading.Event()
    orig=buf._write_snapshot
    def disk(data,path):
        entered.set()
        assert proceed.wait(5)
        orig(data,path)
    monkeypatch.setattr(buf,"_write_snapshot",disk)
    path=tmp_path/"p.pt"
    t=threading.Thread(target=buf.save_to_disk,args=(path,))
    t.start()
    try:
        assert entered.wait(5)
        for i in range(50,66):
            put(buf,i,side=9 if i%2 else 15,label=i%3)
        assert snapshot(buf)!=expected
    finally:
        proceed.set()
        t.join(5)
    assert not t.is_alive()
    assert all(p._pinned is None for p in (buf.win_buffer,buf.loss_buffer,buf.none_buffer))
    restored=replay.KillerReplayBuffer(13)
    assert restored.load_from_disk(path)
    assert snapshot(restored)==expected


def test_schema4_and_corrupt_schema5_backup(tmp_path):
    seed=replay.KillerReplayBuffer(30)
    for i in range(9):
        put(seed,i,label=i%3)
    version4=dict(schema_version=4,total_inserted=9,total_merged=0)
    for n in ("win","loss","none"):
        version4[n+"_pos"]=0
        version4[n+"_buffer"]=list(getattr(seed,n+"_buffer"))
    p=tmp_path/"p.pt"
    torch.save(version4,p)
    b=replay.KillerReplayBuffer(30); assert b.load_from_disk(p)==9
    b.save_to_disk(p); b.save_to_disk(p)
    p.write_bytes(b"not a pickle")
    c=replay.KillerReplayBuffer(30); assert c.load_from_disk(p)==9
    assert snapshot(b)==snapshot(c)

@pytest.mark.parametrize("device", ["cpu","cuda"])
def test_hot_sync_skips_unchanged_and_preserves_identity(tmp_path,device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    t=KillerTrainer(save_dir=tmp_path,hidden_size=32,num_layers=2,device=torch.device(device),compile_enabled=False)
    assert not t.sync_infer_model()
    p=next(t.raw_model.parameters())
    d=next(t.infer_model.parameters())
    old=d.data_ptr()
    tab=t.infer_model.rope_2d._cached_tables
    tab["test"] = object()
    with torch.no_grad():
        p[0].add_(1)
    # Checkpoint loads can explicitly publish without incrementing a train step.
    assert t.sync_infer_model(force=True)
    assert not tab and d.data_ptr()==old and torch.equal(p,d)
    revision=t.infer_model._search_revision
    assert not t.sync_infer_model() and t.infer_model._search_revision==revision
    t.save_checkpoint()
    with torch.no_grad():
        p[0].sub_(1)
    t.load_checkpoint()
    assert torch.equal(p,d) and t.infer_model._search_revision==revision+1
    actual=replay.KillerReplayBuffer(30)
    for i in range(7): put(actual,i,label=i%3)
    res=t.train_step(actual.sample_packed_batch(batch_size=4,device=torch.device(device)))
    assert not res.get("skipped",False)
    assert t.sync_infer_model() and t.infer_model._search_revision==revision+2
    assert not t.sync_infer_model()
