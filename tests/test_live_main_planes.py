from pathlib import Path
import random

import numpy as np
import pytest
import torch

from engine.gomoku_board import GomokuBoard
from engine.gomoku_cpp import FastBoard, FastMCGSEngine
from mcgs.inference import search_forward
from mcgs.pure_mcgs import precision
from model.board_features import MAIN_LIVE_COLUMNS
from model.feature_encoder import GomokuFeatureEncoder
from model.gomoku_transformer import KataGoGomokuNet
from training.replay_buffer import ReplayBuffer

from test_replay_cleanup import args, game


def boards(side=9, target=9):
    enc = GomokuFeatureEncoder()
    board = GomokuBoard(side)
    board.step(side//2,side//2)
    board.step(side//2-1,side//2)
    old = enc.encode(board,target)
    live = enc.encode(board,target,compact=True)
    np.testing.assert_array_equal(old[list(MAIN_LIVE_COLUMNS)], live)
    assert enc.state_hash(old) == enc.state_hash(live)
    return torch.from_numpy(np.stack((old,old))), torch.from_numpy(np.stack((live,live)))


@pytest.mark.parametrize("stem,use_local",[("cnn",False),("mlp",True)])
@pytest.mark.parametrize("side,target",[(9,9),(9,15)])
def test_dense_padded_legacy_and_compact_forward(stem,use_local,side,target):
    torch.manual_seed(431)
    net=KataGoGomokuNet(hidden_size=32,num_layers=1,num_heads=4,stem_type=stem,local_stem=use_local).eval()
    old,live=boards(side,target)
    with torch.inference_mode():
        a,b=(net(x, search_only=True, need_ownership=True) for x in (old,live))
        assert a.keys()==b.keys()
        for key in a:
            torch.testing.assert_close(a[key],b[key],atol=2e-6,rtol=1e-5)
        old[:,3]=1
        altered=net(old, search_only=True)
        assert not torch.equal(altered["value"],b["value"])


def test_packed_gradient_and_optimizer_layout_equal():
    torch.manual_seed(432)
    a=KataGoGomokuNet(hidden_size=32,num_layers=1,num_heads=4)
    b=KataGoGomokuNet(hidden_size=32,num_layers=1,num_heads=4)
    # Strict 10-plane checkpoint still has identical parameter keys/shapes.
    b.load_state_dict(a.state_dict(), strict=True)
    assert a.token_stem.input_proj.weight.shape[1] == 10
    ao,bo=[torch.optim.AdamW(n.parameters(),lr=1e-3) for n in (a,b)]
    old_x, live_x=boards()
    y,x=torch.meshgrid(torch.arange(9),torch.arange(9),indexing="ij")
    offsets=torch.tensor([0,81,162],dtype=torch.int32)
    coords=(offsets,y.flatten().repeat(2),x.flatten().repeat(2),torch.arange(2).repeat_interleave(81),81)
    out=[]
    for net,opt,f in ((a,ao,old_x),(b,bo,live_x)):
        f=f.permute(0,2,3,1).reshape(162,-1)
        p=net.forward_packed(f,*coords)
        (p["wdl_logits"].square().mean()+p["policy_logits_packed"].square().mean()
         +p["next_shape_loc_packed"].square().mean()).backward()
        for proj in (net.token_stem.input_proj,net.token_stem.reduce):
            assert not proj.weight.grad[:,2:6].count_nonzero()
        out.append(p)
    for key in out[0]:
        torch.testing.assert_close(out[0][key],out[1][key],atol=2e-6,rtol=1e-5)
    for pa,pb in zip(a.parameters(),b.parameters()):
        if pa.grad is not None:
            torch.testing.assert_close(pa.grad,pb.grad,atol=3e-6,rtol=1e-4)
    ao.step()
    bo.load_state_dict(ao.state_dict())
    assert ao.state_dict()["param_groups"] == bo.state_dict()["param_groups"]


def test_replay_cpu_to_gpu_feature_payload():
    buf=ReplayBuffer(80)
    for seed in range(3):
        states=game(9,20,seed)
        buf.push_game(*args(states,9),board_size=9)
    assert next(iter(buf.full_buffer))["state"].shape==(6,9,9)
    batch=buf.sample_packed_batch(8,device=torch.device("cpu"))
    features=batch["board_features"]
    assert features.shape[-1]==6
    assert (features[:,5]==1).all()


@pytest.mark.skipif(not hasattr(FastBoard,"encode_compact_planes"),reason="native compact feature extension not built")
@pytest.mark.parametrize("gumbel",[False,True])
def test_native_search_legacy_and_compact_callback(gumbel):
    board=FastBoard(9)
    seen=[]
    def search(compact):
        eng=FastMCGSEngine(compact_main_features=compact)
        def callback(feats, mask):
            seen.append(feats.shape[1])
            torch.testing.assert_close(feats[:,3 if compact else 7] > 0.5,mask.reshape(-1,9,9))
            probs=mask.float()
            probs=probs/probs.sum(dim=1,keepdim=True).clamp(min=1)
            return probs, torch.zeros((len(feats),1))
        if gumbel:
            return eng.search_gumbel(board,4,7,9,callback)
        return eng.search(board,4,0.0,False,0.3,0.25,9,callback,-1,1.0,4)
    search(False); search(True)
    assert {6,10}==set(seen)


@pytest.mark.skipif(not torch.cuda.is_available(),reason="needs CUDA")
def test_cuda_autocast_and_graph():
    dev=torch.device("cuda")
    torch.manual_seed(424)
    net=KataGoGomokuNet(hidden_size=32,num_layers=1,num_heads=4).to(dev).eval()
    old,live=(x.to(dev) for x in boards())
    mask=(old[:,7].flatten(1)>0.5)
    dtype=precision(dev)
    with torch.inference_mode(),torch.autocast("cuda",dtype=dtype):
        refs=[search_forward(net,x,mask,dtype,ownership=True) for x in (old,live)]
        outputs=[search_forward(net,x,mask,dtype,ownership=True,to_host=True) for x in (old,live)]
        for key in ("policy_probs","value","wdl_probs","moves_left_fraction","ownership"):
            torch.testing.assert_close(refs[0][key],refs[1][key],atol=3e-4,rtol=3e-3)
            torch.testing.assert_close(outputs[0][key].cpu(),outputs[1][key].cpu(),atol=3e-4,rtol=3e-3)
