from training.replay_archive import read_replay
import threading
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import numpy as np, pytest, torch
from mcgs.pure_mcgs import PureMCGS
from mcgs.killer_mcgs import KillerMCGS
from training.muon import MuonWithAdamW
from training.killer_replay_buffer import KillerReplayBuffer, KillerSample
from training.killer_trainer import KillerTrainer

def test_different_group_base_lrs_survive_resume():
    net=torch.nn.Sequential(torch.nn.Linear(4,4), torch.nn.LayerNorm(4))
    opt=MuonWithAdamW(net,muon_lr=.003,adamw_lr=.0004)
    old=opt.state_dict()
    for sub in ('muon','adamw'):
        for group in old[sub]['param_groups']:
            group.pop('base_lr',None); group['lr']=.001
    opt.load_state_dict(old)
    trainer=SimpleNamespace(optimizer=opt,lr=.0004,_loaded_scheduler_state={'last_epoch':4})
    KillerTrainer.configure_scheduler(trainer,120)
    assert opt.param_groups[0]['initial_lr']==pytest.approx(.003)
    assert opt.param_groups[-1]['initial_lr']==pytest.approx(.0004)
    assert opt.param_groups[0]['lr']/opt.param_groups[-1]['lr']==pytest.approx(7.5)

def test_pure_two_retries_then_frozen_model():
    calls=[]
    raw=SimpleNamespace(_search_revision=0)
    lock=threading.Lock()
    obj=object.__new__(PureMCGS)
    obj.model=raw; obj.model_lock=lock; obj.weight_version=None
    obj.draw_utility=0; obj._last_root_player=None
    obj.cpp_engine=SimpleNamespace(reset=lambda **_: None)
    def factory(*args, model_locked=False, **kwargs):
        def cb(a,b):
            calls.append(model_locked)
            if not model_locked:
                raw._search_revision+=1
            else:
                assert lock.locked()
            return raw._search_revision
        return (cb,)
    obj._make_eval_callback=factory
    assert obj._search_snapshot(SimpleNamespace(current_player=1),None,15,False,lambda cb:cb(None,None))==(2,[])
    assert calls==[False,False,True]

def test_killer_keeps_network_independent_proof():
    obj=object.__new__(KillerMCGS); obj.model=SimpleNamespace(_search_revision=0)
    obj.lock=threading.Lock(); obj.model_lock=threading.Lock(); obj._tree_revision=None
    old=[];obj.cpp_engine=SimpleNamespace(reset=lambda **_:None)
    def proof(*args,check_revision,model_locked):
        obj.model._search_revision+=1;old.append(1)
        return (1,2,3),False
    obj._search=proof
    assert obj.search(None)==(1,2,3)
    assert old==[1]

def feature(q):
    f=np.zeros((17,5,5),np.float32)
    f[0].flat[q]=1
    f[16].fill(.65)
    return f

def test_compact_replay_migrates_and_validates_before_replace():
    with TemporaryDirectory() as tmp:
        path=Path(tmp)/"killer.pt"
        mask=np.ones(25,dtype=bool)
        probs=np.full(25,1/25,np.float32)
        old=KillerSample(feature(1),0,2,probs,mask,verified=True)
        old.feat=feature(1); old.target_probs=probs
        torch.save(dict(schema_version=2,win_buffer=[old],loss_buffer=[],none_buffer=[]),path)
        obj=KillerReplayBuffer(20)
        assert obj.load_from_disk(path)==1
        item=obj.win_buffer[0]
        assert item.feat.dtype==np.int8 and item.target_probs.dtype==np.float16
        from engine.gomoku_board import GomokuBoard
        from model.killer_feature_encoder import KillerFeatureEncoder
        b=GomokuBoard(5); b.current_player=-1; b.board.flat[1]=-1
        expected,_,_=KillerFeatureEncoder().encode(b)
        np.testing.assert_array_equal(item.feat.astype(np.float32)/100,np.rint(expected*100)/100)
        np.testing.assert_array_equal(item.candidate_mask,expected[7].reshape(-1)>0.5)
        assert obj._compute_hash_from_feat(item.feat)==obj._compute_hash_from_feat(expected)
        obj.save_to_disk(path)
        archive = read_replay(path)
        assert archive["schema_version"] == 8
        assert "policy_buffer" in archive
        assert Path(f"{path}.bak").exists()
        path.write_text("invalid main file")
        recovered=KillerReplayBuffer(20)
        assert recovered.load_from_disk(path)==1
        good_backup=Path(f"{path}.bak").read_bytes()
        recovered.save_to_disk(path)
        assert Path(f"{path}.bak").read_bytes()==good_backup
        path.write_text("invalid main file again")
        Path(f"{path}.bak").write_text("invalid backup")
        assert obj.load_from_disk(path)==0 and len(obj)==1
