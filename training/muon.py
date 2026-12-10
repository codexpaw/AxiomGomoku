"""
Muon (MomentUm Orthogonalized by Newton-Schulz) Optimizer for KataGo Gomoku AI.
Adapted from Keller Jordan (NanoGPT Speedrun) & hzyhhzy/KataGo_Transformer (muon_kissin.py).

Features:
1. 5th-Order Newton-Schulz Matrix Orthogonalization Kernel (FP32 Precision, Coefficients: 3.4445, -4.7750, 2.0315).
2. Parameter Partitioning:
   - Internal channel-mixing weights -> Muon
   - 1D Vectors / RMSNorm / Bias / Output Heads / Depthwise spatial kernels -> AdamW (LR ~ 1e-4)
3. Full PyTorch GradScaler, AMP (FP16/BF16), and LR-Scheduler Compatibility.
"""

from typing import Dict, Any
import torch
import torch.nn as nn

from model.board_stem import GomokuConvStem


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """
    Orthogonalizes 2D momentum/gradient matrix (U * V^T) via 5th-order Newton-Schulz iteration in float32.
    Coefficients (a, b, c) = (3.4445, -4.7750, 2.0315) are strictly optimized for minimal error.
    """
    assert G.ndim == 2, f"Muon requires 2D matrix, but got {G.ndim}D tensor"
    a, b, c = (3.4445, -4.7750, 2.0315)

    # Pure Float32 Precision
    X = G.float()
    X = X / (X.norm() + eps)

    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T

    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X

    if transposed:
        X = X.T

    return X.to(dtype=G.dtype)


class Muon(torch.optim.Optimizer):
    """
    Native Muon Optimizer for 2D weight matrices.
    """
    def __init__(
        self,
        params,
        lr: float = 1e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        weight_decay: float = 0.01,
        ns_steps: int = 5,
    ):
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            weight_decay=weight_decay,
            ns_steps=ns_steps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            weight_decay = group["weight_decay"]
            ns_steps = group["ns_steps"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                g = p.grad
                if g.ndim > 2:
                    orig_shape = g.shape
                    g_2d = g.view(orig_shape[0], -1)
                else:
                    g_2d = g

                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g_2d)

                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g_2d)

                if nesterov:
                    update = g_2d.add(buf, alpha=momentum)
                else:
                    update = buf

                ortho_update = zeropower_via_newtonschulz5(update, steps=ns_steps)
                ortho_update.mul_(0.2 * max(g_2d.shape) ** 0.5)

                if g.ndim > 2:
                    ortho_update = ortho_update.view(orig_shape)

                if weight_decay != 0:
                    p.mul_(1.0 - lr * weight_decay)

                p.add_(ortho_update, alpha=-lr)

        return loss


class MuonWithAdamW(torch.optim.Optimizer):
    """
    KataGo-style Unified Composite Optimizer:
    - Routes channel mixing to Muon and independent depthwise filters to AdamW.
    - Automatically partitions Norm, Bias, 1D weights, and Multi-Task Output Heads to AdamW (lr ~ 1e-4).
    - Inherits from torch.optim.Optimizer for 100% transparent compatibility with GradScaler & Schedulers.
    """
    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 1e-4,
        adamw_lr: float = 1e-4,
        muon_wd: float = 0.01,
        adamw_wd: float = 1e-4,
        momentum: float = 0.95,
        ns_steps: int = 5,
    ):
        # These owners declare two independent spatial filters; neither a
        # 3-D layout nor a parameter name alone implies channel mixing.
        depthwise_ids = {
            id(p)
            for module in model.modules()
            if isinstance(module, GomokuConvStem)
            for p in (module.line_kernel, module.cross_kernel)
        }
        current, prior, legacy = ([[], [], []] for _ in range(3))
        self._parameters_by_name = {}
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            self._parameters_by_name[name] = p
            is_noreg = (
                p.ndim < 2
                or any(k in name for k in (
                    "norm", "bias", "q_head_gain", "k_head_gain",
                    "q_head_log_scale", "head_log_theta_offset", "head_cross",
                ))
            )
            is_head = any(h in name for h in (
                "policy_head", "value_head", "outcome_head",
                "future_ownership_head", "next_shape_loc_head", "auxiliary_head", "input_proj",
                "readout_head", "future_occupancy_head", "future_color_head", "next_shape_residual_head", "terminal_residual_head",
            ))
            previous = 2 if is_noreg else (1 if is_head else 0)
            prior_route = 1 if id(p) in depthwise_ids else previous
            # Match an output module, not attention q_head_gain/log_scale.
            routed = 1 if not is_noreg and "q_head" in name.split(".") else prior_route
            legacy[previous].append(name)
            prior[prior_route].append(name)
            current[routed].append(name)
        self._legacy_partitions = self._partitions(legacy)
        self._prior_partitions = self._partitions(prior)
        self._current_partitions = self._partitions(current)
        muon_params, adamw_decay_params, adamw_noreg_params = (
            [self._parameters_by_name[k] for k in group] for group in current
        )

        self.muon_opt = Muon(
            muon_params,
            lr=muon_lr,
            momentum=momentum,
            weight_decay=muon_wd,
            ns_steps=ns_steps,
            nesterov=True
        ) if len(muon_params) > 0 else None

        self.adamw_opt = torch.optim.AdamW(
            [
                {"params": adamw_decay_params, "lr": adamw_lr, "weight_decay": adamw_wd},
                {"params": adamw_noreg_params, "lr": adamw_lr, "weight_decay": 0.0},
            ],
            betas=(0.9, 0.999),
        )

        adamw_params = adamw_decay_params + adamw_noreg_params

        param_groups = []
        if self.muon_opt is not None:
            param_groups.extend(self.muon_opt.param_groups)
        param_groups.extend(self.adamw_opt.param_groups)

        defaults = dict(lr=adamw_lr)
        super().__init__(param_groups, defaults)
        self._configured_lrs = (muon_lr, adamw_lr)
        self._bind_param_groups()

        self.muon_params = muon_params
        self.adamw_params = adamw_params

        print("Muon + AdamW initialized with FP32 orthogonalization")
        print(f"   • Muon  Params (2D Weights): {sum(p.numel() for p in muon_params):,} elements (LR={muon_lr})")
        print(f"   • AdamW Params (Norm/Bias/Heads/Depthwise): {sum(p.numel() for p in adamw_params):,} elements (LR={adamw_lr})")

    def _bind_param_groups(self):
        self.param_groups = []
        muon_lr, adamw_lr = self._configured_lrs
        if self.muon_opt is not None:
            for group in self.muon_opt.param_groups:
                group["base_lr"] = muon_lr
            self.param_groups.extend(self.muon_opt.param_groups)
        for group in self.adamw_opt.param_groups:
            group["base_lr"] = adamw_lr
        self.param_groups.extend(self.adamw_opt.param_groups)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if self.muon_opt is not None:
            self.muon_opt.step()
        self.adamw_opt.step()
        return loss

    def zero_grad(self, set_to_none: bool = True):
        if self.muon_opt is not None:
            self.muon_opt.zero_grad(set_to_none=set_to_none)
        self.adamw_opt.zero_grad(set_to_none=set_to_none)

    @staticmethod
    def _partitions(groups):
        # Preserve the old registration-order contract only for that topology.
        return {"muon": (tuple(groups[0]),) if groups[0] else (),
                "adamw": (tuple(groups[1]), tuple(groups[2]))}

    def state_dict(self) -> Dict[str, Any]:
        return {
            "muon": self.muon_opt.state_dict() if self.muon_opt is not None else None,
            "adamw": self.adamw_opt.state_dict(),
            "gomoku_param_names": self._current_partitions.copy(),
        }

    def _read_partitioned_state(self, checkpoint, partitions):
        by_name = {}
        for kind, groups in partitions.items():
            data = checkpoint[kind]
            if not groups:
                if data is not None:
                    raise ValueError(f"Unexpected {kind} optimizer")
                continue
            raw_groups = data["param_groups"]
            slots = data["state"]
            if len(raw_groups) != len(groups):
                raise ValueError(f"Wrong {kind} group count")
            used = set()
            for group, names in zip(raw_groups, groups):
                ids = group["params"]
                if len(ids) != len(names):
                    raise ValueError(f"Wrong {kind} group size")
                if "param_names" in group and tuple(group["param_names"]) != names:
                    raise ValueError(f"Wrong {kind} group names")
                for key, name in zip(ids, names):
                    if type(key) is not int or key in used:
                        raise ValueError(f"Invalid {kind} parameter index")
                    used.add(key)
                    slot = slots.get(key, {})
                    if slot:
                        p = self._parameters_by_name[name]
                        shape = tuple(p.shape)
                        if kind == "muon":
                            expected = (shape[0], p.numel() // shape[0]) if p.ndim > 2 else shape
                            tensors = ("momentum_buffer",)
                            if set(slot) != set(tensors):
                                raise ValueError(f"Unsupported {kind} slot for {name}")
                        else:
                            expected = shape
                            tensors = ("exp_avg", "exp_avg_sq")
                            if group.get("amsgrad", False):
                                tensors += ("max_exp_avg_sq",)
                            if set(slot) != {*tensors, "step"}:
                                raise ValueError(f"Unsupported {kind} slot for {name}")
                            step = slot["step"]
                            if not ((isinstance(step, torch.Tensor) and step.numel() == 1)
                                    or type(step) in (int, float)):
                                raise ValueError(f"Invalid {kind} step for {name}")
                        if not all(isinstance(slot[k], torch.Tensor) and tuple(slot[k].shape) == expected
                                   for k in tensors):
                            raise ValueError(f"Wrong {kind} slot shape for {name}")
                    by_name[name] = (kind, slot)
            if any(key not in used for key in slots):
                raise ValueError(f"Unknown {kind} optimizer slot")
        return by_name

    def _compatible_layout(self, checkpoint):
        metadata = checkpoint.get("gomoku_param_names")
        known = (self._current_partitions, self._prior_partitions, self._legacy_partitions)
        if metadata is not None:
            # Only support known registration-order layouts; reject reordered or
            # partially corrupted names instead of guessing from tensor shapes.
            if metadata not in known:
                raise ValueError("Incompatible named optimizer layout")
            return self._read_partitioned_state(checkpoint, metadata), metadata != self._current_partitions
        for layout in known:
            try:
                return self._read_partitioned_state(checkpoint, layout), layout != self._current_partitions
            except (TypeError, KeyError, ValueError, AttributeError) as exc:
                error = exc
        raise error

    def can_load_state_dict(self, state_dict: Dict[str, Any]) -> bool:
        try:
            self._compatible_layout(state_dict)
        except (TypeError, KeyError, ValueError, AttributeError):
            return False
        return True

    def load_state_dict(self, state_dict: Dict[str, Any]):
        by_name, migrate = self._compatible_layout(state_dict)
        if migrate:
            # Muon momentum is not Adam first/second moments. Start only the
            # rerouted parameters fresh; keep all unchanged state and group options.
            migrated = {}
            for kind, optimizer in (("muon", self.muon_opt), ("adamw", self.adamw_opt)):
                if optimizer is None:
                    migrated[kind] = None
                    continue
                fresh = optimizer.state_dict()
                previous = state_dict[kind]["param_groups"]
                for index, (group, names) in enumerate(zip(fresh["param_groups"], self._current_partitions[kind])):
                    ids = group["params"]
                    group.update({k: v for k, v in previous[index].items() if k not in ("params", "param_names")})
                    for key, name in zip(ids, names):
                        old_kind, slot = by_name[name]
                        if old_kind == kind and slot:
                            fresh["state"][key] = slot
                migrated[kind] = fresh
            state_dict = migrated
        if self.muon_opt is not None:
            self.muon_opt.load_state_dict(state_dict["muon"])
        self.adamw_opt.load_state_dict(state_dict["adamw"])
        self._bind_param_groups()


# Backward compatibility alias
MuonAdamWCompoundOptimizer = MuonWithAdamW
