import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from engine.gomoku_board import GomokuBoard
from mcgs.pure_mcgs import PureMCGS
from model.feature_encoder import GomokuFeatureEncoder
from model.board_features import main_tail_offset
from training.learning_rate import CreditRoundSchedule, round_warmup


class DrawNet(torch.nn.Module):
    def __init__(self, compact):
        super().__init__()
        self.live_input_channels = 6 if compact else 10
        self.widths = set()

    def forward(self, features, legal_mask, **_kwargs):
        self.widths.add(features.shape[1])
        batch = len(features)
        prob = legal_mask.reshape(batch, -1).float()
        prob /= prob.sum(1, keepdim=True).clamp_min(1)
        return {"policy_probs": prob, "value": features.new_full((batch,), .05),
                "wdl_probs": features.new_tensor([.2, .6, .2]).expand(batch, -1)}


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize("gumbel", [False, True])
@pytest.mark.parametrize("root_black", [False, True])
def test_draw_utility_reaches_native_callback(compact, gumbel, root_black):
    model = DrawNet(compact).eval()
    search = PureMCGS(model, GomokuFeatureEncoder(), torch.device("cpu"),
                      draw_utility=.3, root_proof_ms=0.)
    board = GomokuBoard(9)
    for r,c in ((4,4),(5,4),(3,6))[:2 if root_black else 3]:
        board.step(r,c)
    run = search.search_gumbel if gumbel else search.search
    policy, q, *_ = run(board, num_simulations=12, target_size=13, batch_k=4)
    assert len(model.widths) == 1 and model.live_input_channels in model.widths
    assert abs(float(policy.sum()) - 1.) < 1e-5 and -1 <= q <= 1

@pytest.mark.parametrize("channels", [6, 10])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("root_black", [False, True])
def test_draw_sign_and_padded_turn_plane(channels, batched, root_black):
    model = DrawNet(channels==6).eval()
    search = PureMCGS(model, GomokuFeatureEncoder(), torch.device("cpu"),
                      draw_utility=.4, root_proof_ms=0.)
    board = GomokuBoard(9)
    if not root_black:
        board.step(4,4)
    if batched:
        search.batch_infer = SimpleNamespace(submit=model.forward)
    cb, *_ = search._make_eval_callback(board, None, 13, False)
    feats = torch.zeros(2, channels, 13, 13)
    feats[0, main_tail_offset(channels), 2:11, 2:11] = 1
    mask = torch.ones(2, 169, dtype=torch.bool)
    _, v = cb(feats, mask)
    ref = [0.29, -0.19] if root_black else [-0.19, 0.29]
    torch.testing.assert_close(v, torch.tensor(ref))


def scheduler(total=10_000, elapsed=0, state=None):
    p=torch.nn.Parameter(torch.tensor([1.]))
    opt=torch.optim.AdamW([dict(params=[p], base_lr=.01)],lr=.03)
    return CreditRoundSchedule(opt,.03,total,elapsed,state)

def rate(s):
    return s.optimizer.param_groups[0]["lr"]

def test_credit_clock_capped_and_anneals_even_with_sparse_updates():
    assert round_warmup(1_000_000)==500 and round_warmup(10)==5
    s=scheduler()
    assert rate(s)==pytest.approx(.001)
    for index in (1,11,20,29,51,60):
        s.prepare(index)
        s.step(index)
    assert s.last_epoch==6
    s.prepare(9500)
    assert .001 < rate(s) < .0011
    s.step(9500)
    assert s.last_epoch==7
    resume=scheduler(elapsed=9700,state=s.state_dict())
    resume.prepare(9750)
    s.prepare(9750)
    assert rate(s)==rate(resume)
    s.step(9750); resume.step(9750)
    assert s.state_dict()==resume.state_dict()
    assert rate(s)==rate(resume)

def test_first_credit_late_in_round_starts_gently():
    s=scheduler()
    s.prepare(4000)
    assert rate(s)==pytest.approx(.001)
    assert s.last_epoch==0
    s.step(4000)
    s.prepare(4001)
    assert rate(s)==pytest.approx(.0028)
    old=scheduler(elapsed=480,state={"last_epoch":16})
    assert old.last_epoch==16 and old.elapsed==480

@pytest.mark.parametrize("mode", ["new", "modern", "legacy", "late", "library", "conflicting"])
def test_allocator_bootstrap_respects_callers(mode):
    env=os.environ.copy()
    for k in ("PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF"):
        env.pop(k,None)
    sources={
        "new": "configure_cuda_allocator(); assert a(cfg)=='expandable_segments:True' and a(legacy) is None",
        "modern": "os.environ[cfg]='backend:native'; configure_cuda_allocator(); assert a(cfg)=='backend:native' and a(legacy) is None",
        "legacy": "os.environ[legacy]='backend:native'; configure_cuda_allocator(); assert a(legacy)=='backend:native' and a(cfg) is None",
        "late": "sys.modules['torch']=object(); configure_cuda_allocator(); assert a(cfg) is None and a(legacy) is None",
        "library": "import torch; from training.train import GomokuTrainer; assert a(cfg) is None and a(legacy) is None",
        "conflicting": "os.environ[cfg]='backend:native'; os.environ[legacy]='expandable_segments:False'; configure_cuda_allocator(); assert a(cfg)=='backend:native' and a(legacy)=='expandable_segments:False'",
    }
    root=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,"-c",
        "import os,sys; from run_train import configure_cuda_allocator; a=os.getenv; cfg='PYTORCH_ALLOC_CONF'; legacy='PYTORCH_CUDA_ALLOC_CONF'; "+sources[mode]],
        cwd=root,env=env,capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    if mode=="late":
        assert "already imported" in result.stderr
    if mode=="conflicting":
        assert "Conflicting" in result.stderr
