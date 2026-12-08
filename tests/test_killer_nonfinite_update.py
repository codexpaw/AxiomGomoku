from copy import deepcopy

import pytest
import torch

from training.killer_trainer import KillerTrainer


class Fault(torch.autograd.Function):
    @staticmethod
    def forward(ctx, param, case):
        ctx.case = case
        return param[0] + (float("inf") if case == "loss" else 0)

    @staticmethod
    def backward(ctx, grad):
        if ctx.case == "loss":
            raise AssertionError("nonfinite loss reached backward")
        if ctx.case in ("inf", "overflow"):
            return grad.new_full((4,), float("inf") if ctx.case == "inf" else 1e21), None
        return grad.expand(4).contiguous(), None


class ToyKiller(torch.nn.Module):
    def __init__(self, device):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(4, device=device))
        self.case = "finite"

    def forward(self, *args, **kwargs):
        v = Fault.apply(self.weight, self.case)
        out = torch.stack((v, v * 0, v * 0))[None]
        policy = torch.stack((v * 0, v * 0))[None]
        return {"outcome_logits": out, "policy_logits": policy, "policy_logits_packed": policy.ravel()}


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("case", ["loss", "inf", "overflow"])
@pytest.mark.parametrize("amp", [False, True])
def test_train_step_rejects_nonfinite(device, packed, case, amp):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    t = KillerTrainer.__new__(KillerTrainer)
    t.model = t.raw_model = ToyKiller(device)
    t.device = torch.device(device)
    t.autocast_dtype = torch.float16
    t.packed_forward = t.model
    t.optimizer = torch.optim.AdamW(t.model.parameters(), lr=.1)
    t.scaler = torch.amp.GradScaler(device, init_scale=8., growth_interval=2, enabled=amp)
    t.scheduler = torch.optim.lr_scheduler.StepLR(t.optimizer, 1)
    t.step_count, t._infer_dirty, t.metrics_history = 0, False, []
    batch = {"outcomes": torch.tensor([1]), "targets": torch.tensor([-1])}
    if packed:
        batch.update(cu_seqlens=torch.tensor([0, 2]), sample_indices=torch.tensor([0, 0]),
                     board_features=torch.zeros(2, 1), grid_y=torch.zeros(2), grid_x=torch.zeros(2),
                     max_seqlen=2, target_policies_packed=torch.zeros(2))
    else:
        batch.update(features=torch.zeros(1, 1), candidate_masks=torch.ones(1, 2, dtype=torch.bool))

    t.train_step(batch)
    t._infer_dirty = False
    p = t.model.weight
    before = p.detach().clone()
    stats = deepcopy(t.optimizer.state[p])
    scheduler = t.scheduler.state_dict()
    t.model.case = case
    out = t.train_step(batch)
    assert out["skipped"] and t.step_count == 1 and len(t.metrics_history) == 1
    assert p.grad is None and torch.equal(p, before) and not t._infer_dirty
    assert t.scheduler.state_dict() == scheduler
    assert stats.keys() == t.optimizer.state[p].keys()
    for key, val in stats.items():
        torch.testing.assert_close(t.optimizer.state[p][key], val)
    if amp:
        scale = 8. if case == "loss" else 4.
        assert t.scaler.get_scale() == scale
        assert t.scaler.state_dict()["_growth_tracker"] == (1 if case == "loss" else 0)
    t.model.case = "finite"
    assert not t.train_step(batch).get("skipped")
    assert t.step_count == 2 and t._infer_dirty
    if amp:
        assert t.scaler.get_scale() == (16. if case == "loss" else 4.)
