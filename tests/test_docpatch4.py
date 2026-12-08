from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np
import pytest
import torch
from engine import genius_tss_ext
from engine.gomoku_board import GomokuBoard
from mcgs.inference import BatchInferenceServer, search_forward
from model.killer_net import GomokuKillerNet
from model.killer_feature_encoder import KillerFeatureEncoder
from training.killer_replay_buffer import _killer_feature_layout

def test_dist4_cross_axis_and_padded_candidate_mask():
    n=9
    b=GomokuBoard(n)
    b.board[4,0]=b.board[0,4]=1
    b.board[5,8]=b.board[8,5]=-1
    x,moves,c=KillerFeatureEncoder().encode(b,target_size=15)
    assert x.shape==(21,15,15)
    assert x[18,7,7]==1 and 7*15+7 in moves
    assert x[19,8,8]==1
    np.testing.assert_array_equal(np.flatnonzero(x[20]),moves)
    assert not x[10:,:3].any()
    solver=genius_tss_ext.GeniusPastimeSolver(n)
    solver.set_board(b.board.astype(np.int32),1)
    assert hasattr(solver.solve_play(1,0), 'status')

def test_replay_layout_moves_mask_and_zeroes_missing_planes():
    for old in (17,19,21):
        feat=np.arange(old*9,dtype=np.float32).reshape(old,3,3)
        x=_killer_feature_layout(feat)
        np.testing.assert_array_equal(x[:old-1],feat[:old-1])
        np.testing.assert_array_equal(x[20],feat[-1])
        assert not x[old-1:20].any()

@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))])
def test_batched_search_uses_tactical_outputs(device):
    model=GomokuKillerNet(hidden_size=32,num_layers=1,num_heads=4).to(device).eval()
    a=torch.randn(3,21,7,7)
    mask=torch.ones(3,49,dtype=torch.bool)
    mask[:,3]=False
    dtype=torch.bfloat16 if device=="cuda" and torch.cuda.is_bf16_supported() else (torch.float16 if device=="cuda" else torch.float32)
    server=BatchInferenceServer(model,device,dtype,threading.Lock(),max_wait_s=.005,tactical=True)
    try:
        with torch.inference_mode(),torch.autocast("cuda",dtype=dtype,enabled=device=="cuda"):
            ref=search_forward(model,a.to(device),mask.to(device),dtype,tactical=True,full_board=True)
        with ThreadPoolExecutor(2) as pool:
            fut=pool.submit(server.submit,a[:2],mask[:2])
            out=server.submit(a[2:],mask[2:])
            merged={k:torch.cat([fut.result()[k],out[k]]) for k in out}
        for k in ("policy_probs","outcome_probs"):
            torch.testing.assert_close(ref[k].float().cpu(),merged[k].float(),rtol=2e-5,atol=5e-6)
    finally:
        server.close()

def test_trainer_load_keeps_legacy_stem_and_updates_optimizer(tmp_path):
    from training.killer_trainer import KillerTrainer
    old=GomokuKillerNet(19,hidden_size=32,num_layers=1,stem_type="mlp").eval()
    torch.save({"model_state":old.state_dict()},tmp_path/"killer_net_latest.pt")
    t=KillerTrainer(tmp_path,hidden_size=32,num_layers=1,device=torch.device("cpu"),compile_enabled=False)
    assert hasattr(t.raw_model.token_stem,"ffn1") and hasattr(t.infer_model.token_stem,"ffn1")
    for k, v in old.token_stem.ffn1.state_dict().items():
        torch.testing.assert_close(t.raw_model.token_stem.ffn1.state_dict()[k],v)
    assert {id(x) for x in t.raw_model.parameters()}=={id(x) for g in t.optimizer.param_groups for x in g["params"]}
