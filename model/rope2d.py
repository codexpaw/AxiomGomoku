"""Shared learned 2D rotary coordinates for the policy and tactical models."""
import math
from typing import Optional

import torch
from torch import nn

from model.inference_pointwise import rotate_bf16


# =========================================================================
# 1. Learnable Per-Head 2D Rotary Position Embedding (RoPE)
# =========================================================================

class RotaryPositionEmbedding2D(nn.Module):
    """
    Learnable 2D RoPE with Per-Head Frequency Offsets (aligned with babylm_model_dynamic.py and KataGo -lrope).
    Each attention head learns individual spatial receptive field frequencies along Y and X axes.
    """
    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        theta: float = 32.0,
        per_head_theta: bool = True,
        head_theta_init_span: float = 0.5,
        head_theta_min_scale: float = 0.25,
        head_theta_max_scale: float = 4.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.half_dim = dim // 2
        self.quarter_dim = self.half_dim // 2
        self.theta = theta
        self.per_head_theta = per_head_theta
        self.head_theta_min_scale = head_theta_min_scale
        self.head_theta_max_scale = head_theta_max_scale

        self.register_buffer("base_theta", torch.tensor(self.theta, dtype=torch.float32), persistent=True)

        if self.per_head_theta:
            init_offsets = torch.linspace(-head_theta_init_span, head_theta_init_span, steps=self.num_heads, dtype=torch.float32)
            self.head_log_theta_offset_y = nn.Parameter(init_offsets.clone())
            self.head_log_theta_offset_x = nn.Parameter(init_offsets.flip(0).clone())
            self.head_cross = nn.Parameter(torch.linspace(-0.5, 0.5, steps=self.num_heads, dtype=torch.float32))
        else:
            self.register_parameter("head_log_theta_offset_y", None)
            self.register_parameter("head_log_theta_offset_x", None)
            self.register_parameter("head_cross", None)
        # 新增：静态缓存字典（cos/sin 查表，表内容依赖可学习 theta 参数）
        self._cached_tables = {}

        self.register_load_state_dict_pre_hook(self._prepare_checkpoint_load)

    def _prepare_checkpoint_load(self, *_):
        # Cache invalidation is independent of schema, including nested loads.
        self._cached_tables.clear()

    def train(self, mode: bool = True):
        if mode:
            self._cached_tables.clear()
        return super().train(mode)

    def _phase(self, grid_y, grid_x, device):
        dims = torch.arange(self.quarter_dim, dtype=torch.float32, device=device)
        exponent = dims / self.quarter_dim
        inv_y = self._get_head_theta("y", device, torch.float32)[:, None].pow(-exponent)
        inv_x = self._get_head_theta("x", device, torch.float32)[:, None].pow(-exponent)
        y = grid_y.to(device=device, dtype=torch.float32)[..., None]
        x = grid_x.to(device=device, dtype=torch.float32)[..., None]
        if self.per_head_theta and self.head_cross is not None:
            cross = torch.tanh(self.head_cross.to(device=device, dtype=torch.float32))
            y, x = y + x * cross, x - y * cross
        phase_y = y[..., None] * inv_y
        phase_x = x[..., None] * inv_x
        return torch.cat((phase_y, phase_y, phase_x, phase_x), dim=-1)

    def get_cos_sin_cached(self, size: int, device, dtype):
        key = (size, device, dtype)
        if key not in self._cached_tables:
            with torch.no_grad():
                coords = torch.arange(size, device=device)
                yy, xx = torch.meshgrid(coords, coords, indexing="ij")
                phase = self._phase(yy, xx, device)
                self._cached_tables[key] = phase.cos().to(dtype), phase.sin().to(dtype)
                if len(self._cached_tables) > 8:
                    self._cached_tables.pop(next(iter(self._cached_tables)))
        return self._cached_tables[key]

    def _get_head_theta(self, axis: str, device, dtype):
        base = self.base_theta.to(device=device, dtype=torch.float32)
        offset_param = self.head_log_theta_offset_y if axis == "y" else self.head_log_theta_offset_x
        if offset_param is None:
            return base.expand(self.num_heads).to(dtype=dtype)
        min_log = math.log(max(self.head_theta_min_scale, 1e-6))
        max_log = math.log(max(self.head_theta_max_scale, self.head_theta_min_scale + 1e-6))
        clamped_offset = offset_param.clamp(min=min_log, max=max_log).to(device=device, dtype=torch.float32)
        return (base * torch.exp(clamped_offset)).to(dtype=dtype)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    def forward_packed(
        self, x: torch.Tensor, grid_y: torch.Tensor, grid_x: torch.Tensor, table_size: Optional[int] = None
    ) -> torch.Tensor:
        if not self.training:
            if table_size is None:
                table_size = int(torch.maximum(grid_y.max(), grid_x.max()).item()) + 1
            cos, sin = self.eval_angles(grid_y, grid_x, table_size, x.device, x.dtype)
        else:
            phase = self._phase(grid_y, grid_x, x.device)
            cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)

        return self.rotate(x, cos, sin)

    def eval_angles(self, grid_y, grid_x, table_size, device, dtype):
        cos, sin = self.get_cos_sin_cached(table_size, device, dtype)
        return cos[grid_y, grid_x], sin[grid_y, grid_x]

    def rotate(self, x, cos, sin):
        if not self.training and torch.is_inference_mode_enabled():
            fused = rotate_bf16(x, cos, sin, self.quarter_dim)
            if fused is not None:
                return fused
        axis_dim = 2 * self.quarter_dim
        y, x_axis, tail = x.split((axis_dim, axis_dim, x.shape[-1] - 2 * axis_dim), dim=-1)
        rotated = torch.cat((self._rotate_half(y), self._rotate_half(x_axis)), dim=-1)
        rotated = x[..., :2 * axis_dim] * cos + rotated * sin
        return torch.cat((rotated, tail), dim=-1)
