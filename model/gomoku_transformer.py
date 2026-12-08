"""
KataGo-Style Gomoku Transformer Model aligned with babylm_model_dynamic.py.
Features:
- Zero-Padding 1D Packed Tensor Training (Aligned with babylm_model_dynamic.py)
- Non-Causal FlashAttention-2 Varlen Backend (`flash_attn_varlen_func`)
- 2D Rotary Position Embedding for Packed 1D Token Streams
- Spatial CNN Feature Stem + SE Gating + Multi-Task Output Heads
"""

import math
from typing import Dict, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

import importlib
import os

from model.board_stem import GomokuConvStem
from model.checkpoint_migration import load_model_checkpoint
from model.board_features import LEGACY_MAIN_CHANNELS, MAIN_LIVE_COLUMNS, MAIN_LIVE_COUNT, live_main_linear, main_tail_offset
from model.inference_pointwise import silu_product
from model.rope2d import RotaryPositionEmbedding2D
from model.eval_grid_cache import DenseEvalGridCache, DenseEvalGridOwner
from model.spatial_readout import BoardReadout, QueryBoardReadout, future_outputs, global_head, packed_readout_layout

# Optional local kernels are selected explicitly without mutating torch.nn.
_rmsnorm_module = os.environ.get("GOMOKU_RMSNORM_MODULE")
RMSNorm = importlib.import_module(_rmsnorm_module).StableRMSNorm if _rmsnorm_module else nn.RMSNorm

HAS_FLASH_ATTN = False
flash_attn_varlen_func = None
try:
    from flash_attn import flash_attn_varlen_func
    HAS_FLASH_ATTN = True
    print("✅ Gomoku Net: Successfully loaded FlashAttention varlen backend!")
except Exception:
    try:
        from flash_attn.flash_attn_interface import flash_attn_varlen_func
        HAS_FLASH_ATTN = True
        print("✅ Gomoku Net: Successfully loaded FlashAttention varlen backend!")
    except Exception:
        print("⚠️ Gomoku Net: FlashAttention not detected, using PyTorch SDPA backend fallback.")


# =========================================================================
# 2. SwiGLU FeedForward & Multi-Head Self-Attention (from babylm_model_dynamic)
# =========================================================================

class SwiGLUFeedForward(nn.Module):
    """SwiGLU FFN (from babylm_model_dynamic)."""
    def __init__(self, hidden_size: int, expansion_ratio: float = 2.5):
        super().__init__()
        intermediate_size = int(hidden_size * expansion_ratio)
        intermediate_size = ((intermediate_size + 7) // 8) * 8

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = self.gate_proj(x)
        if not self.training and torch.is_inference_mode_enabled() and gate.is_cuda and gate.dtype == torch.bfloat16:
            return self.down_proj(silu_product(gate, self.up_proj(x)))
        return self.down_proj(F.silu(gate) * self.up_proj(x))


class GomokuBoardAttention(nn.Module):
    """
    Non-Causal Multi-Head Self-Attention with FlashAttention-2 Varlen support.
    Supports RoPE/NoPE, learnable per-head gain & temperature scaling (from babylm_model_dynamic.py).
    """
    def __init__(self, hidden_size: int, num_heads: int, use_rope: bool = True):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.use_rope = use_rope
        assert hidden_size % num_heads == 0

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.attn_gate = nn.Linear(hidden_size, hidden_size)

        # Per-head gain and temperature calibration (from babylm_model_dynamic.py)
        self.q_head_gain = nn.Parameter(torch.ones(num_heads, self.head_dim))
        self.k_head_gain = nn.Parameter(torch.ones(num_heads, self.head_dim))
        self.q_head_log_scale = nn.Parameter(torch.linspace(-0.08, 0.08, steps=num_heads))

    def forward_packed(
        self,
        x: torch.Tensor,
        rope_2d: RotaryPositionEmbedding2D,
        grid_y: torch.Tensor,
        grid_x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        table_size: Optional[int] = None,
        angles: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Zero-Padding 1D Packed Attention forward pass.
        x: (Total_Tokens, D)
        """
        token_count = x.shape[0]
        q = self.q_proj(x).view(token_count, self.num_heads, self.head_dim)
        k = self.k_proj(x).view(token_count, self.num_heads, self.head_dim)
        v = self.v_proj(x).view(token_count, self.num_heads, self.head_dim)

        # Apply fused per-head gains & temperature scaling while preserving autocast dtype (e.g. FP16)
        q_scale = (self.q_head_gain * torch.exp(self.q_head_log_scale).unsqueeze(-1)).to(dtype=q.dtype)
        k_scale = self.k_head_gain.to(dtype=k.dtype)
        q = F.rms_norm(q, (self.head_dim,), eps=1e-5) * (0.55 * q_scale)
        k = F.rms_norm(k, (self.head_dim,), eps=1e-5) * (0.55 * k_scale)

        # Apply 2D RoPE if this layer is a RoPE layer (NoPE layers skip rotation for global semantic matching)
        if self.use_rope and rope_2d is not None:
            if angles is None:
                q = rope_2d.forward_packed(q, grid_y, grid_x, table_size)
                k = rope_2d.forward_packed(k, grid_y, grid_x, table_size)
            else:
                q = rope_2d.rotate(q, *angles)
                k = rope_2d.rotate(k, *angles)

        if HAS_FLASH_ATTN and x.is_cuda:
            # 100% Pure Non-Causal 1D Packed FlashAttention-2 Varlen Execution
            orig_dtype = q.dtype
            if q.dtype not in (torch.float16, torch.bfloat16):
                q_fa = q.to(dtype=torch.float16)
                k_fa = k.to(dtype=torch.float16)
                v_fa = v.to(dtype=torch.float16)
            else:
                q_fa, k_fa, v_fa = q, k, v

            out = flash_attn_varlen_func(
                q_fa.contiguous(),
                k_fa.contiguous(),
                v_fa.contiguous(),
                cu_seqlens_q=cu_seqlens,
                cu_seqlens_k=cu_seqlens,
                max_seqlen_q=max_seqlen,
                max_seqlen_k=max_seqlen,
                dropout_p=0.0,
                causal=False,
            )
            if orig_dtype != out.dtype:
                out = out.to(dtype=orig_dtype)
        else:
            # Fallback for environments without FlashAttention installed (CPU / Non-CUDA)
            batch_size = len(cu_seqlens) - 1
            if token_count == batch_size * max_seqlen:
                q_b = q.view(batch_size, max_seqlen, self.num_heads, self.head_dim).transpose(1, 2)
                k_b = k.view(batch_size, max_seqlen, self.num_heads, self.head_dim).transpose(1, 2)
                v_b = v.view(batch_size, max_seqlen, self.num_heads, self.head_dim).transpose(1, 2)
                out_b = F.scaled_dot_product_attention(q_b, k_b, v_b, is_causal=False)
                out = out_b.transpose(1, 2).reshape(token_count, self.num_heads, self.head_dim)
            else:
                cu_cpu = cu_seqlens.cpu().numpy()
                outs = []
                for b in range(batch_size):
                    s_start = int(cu_cpu[b])
                    s_end = int(cu_cpu[b + 1])
                    qb = q[s_start:s_end].unsqueeze(0).transpose(1, 2)  # (1, num_heads, N, head_dim)
                    kb = k[s_start:s_end].unsqueeze(0).transpose(1, 2)
                    vb = v[s_start:s_end].unsqueeze(0).transpose(1, 2)
                    out_b = F.scaled_dot_product_attention(qb, kb, vb, is_causal=False)
                    out_b = out_b.transpose(1, 2).squeeze(0)  # (N, num_heads, head_dim)
                    outs.append(out_b)
                out = torch.cat(outs, dim=0)

        out = out.contiguous().view(token_count, self.hidden_size)
        gate = torch.sigmoid(self.attn_gate(x))
        out = self.out_proj(out * gate)
        return out


class GomokuTransformerBlock(nn.Module):
    """Transformer Layer with Pre-RMSNorm, RoPE/NoPE Attention, and Residuals."""
    def __init__(self, hidden_size: int, num_heads: int, expansion_ratio: float = 2.5, use_rope: bool = True):
        super().__init__()
        self.use_rope = use_rope
        self.norm1 = RMSNorm(hidden_size)
        self.attn = GomokuBoardAttention(hidden_size, num_heads, use_rope=use_rope)
        self.norm2 = RMSNorm(hidden_size)
        self.ffn = SwiGLUFeedForward(hidden_size, expansion_ratio)

    def forward_packed(
        self,
        x: torch.Tensor,
        rope_2d: RotaryPositionEmbedding2D,
        grid_y: torch.Tensor,
        grid_x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        table_size: Optional[int] = None,
        angles: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> torch.Tensor:
        x = x + self.attn.forward_packed(
            self.norm1(x), rope_2d, grid_y, grid_x, cu_seqlens, max_seqlen, table_size, angles
        )
        x = x + self.ffn(self.norm2(x))
        return x



# =========================================================================
# 3. Complete KataGo Gomoku Transformer Model (Zero-Padding 1D Packed)
# =========================================================================

def shared_inference_angles(rope, tokens, grid_y, grid_x, table_size, replayable):
    # The linear Q/K projections use the active autocast dtype.
    device = tokens.device
    dtype = torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else tokens.dtype
    if replayable:
        # Captured search reads the current RoPE weights after in-place model synchronization.
        phase = rope._phase(grid_y[:table_size * table_size], grid_x[:table_size * table_size], device)
        repeats = tokens.shape[0] // phase.shape[0]
        return phase.cos().to(dtype).repeat(repeats, 1, 1), phase.sin().to(dtype).repeat(repeats, 1, 1)
    return rope.eval_angles(grid_y, grid_x, table_size, device, dtype)


class GomokuTokenStem(nn.Module):
    """
    Pure 1D Token-Level Frontend Stem (Zero 2D CNN, Zero BatchNorm2d, Zero 2D Spatial Padding).
    Maps variable-length packed token streams (Total_Tokens, in_channels) -> (Total_Tokens, hidden_size)
    so any board size (9x9, 15x15, 19x19, etc.) can be fed directly without scale matching.
    """
    def __init__(self, in_channels: int, hidden_size: int, expansion_ratio: float = 2.5, local_stem: bool = False):
        super().__init__()
        self.input_proj = nn.Linear(in_channels, hidden_size, bias=False)
        self.input_norm = RMSNorm(hidden_size)
        self.norm1 = RMSNorm(hidden_size)
        self.ffn1 = SwiGLUFeedForward(hidden_size, expansion_ratio=expansion_ratio)
        self.norm2 = RMSNorm(hidden_size)
        self.ffn2 = SwiGLUFeedForward(hidden_size, expansion_ratio=expansion_ratio)
        self.local_projection = None
        self.register_buffer("live_columns", torch.tensor(MAIN_LIVE_COLUMNS), persistent=False)
        if local_stem:
            self.enable_local()

    def enable_local(self):
        if self.local_projection is None:
            weight = self.input_proj.weight
            self.local_projection = nn.Linear(8 * 4, weight.shape[0], bias=False,
                                              device=weight.device, dtype=weight.dtype)
            nn.init.zeros_(self.local_projection.weight)
            if not hasattr(self, "local_offsets"):
                self.register_buffer("local_offsets", torch.tensor(
                    [(y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if (y, x) != (0, 0)],
                    device=weight.device, dtype=torch.int64,
                ), persistent=False)

    def _local(self, x, grid_y, grid_x, sample_indices, batch):
        # Use packed token IDs. A sentinel handles edges and any missing
        # coordinates without mixing two boards or adding padded tokens.
        limit = 25
        n = x.shape[0]
        keys = sample_indices * (limit * limit) + grid_y * limit + grid_x
        index = keys.new_full((batch * limit * limit,), n)
        index = index.scatter(0, keys, torch.arange(n, device=x.device, dtype=keys.dtype))
        y = grid_y[:, None] + self.local_offsets[:, 0]
        col = grid_x[:, None] + self.local_offsets[:, 1]
        valid = (y >= 0) & (y < limit) & (col >= 0) & (col < limit)
        target = sample_indices[:, None] * (limit * limit) + y.clamp(0, limit - 1) * limit + col.clamp(0, limit - 1)
        neighbor = torch.where(valid, index[target], n)
        # Stones, legal points and local density supply the spatial input.
        legal = main_tail_offset(x.shape[-1]) + 1
        channels = torch.cat((x[:, :2], x[:, legal:legal+2]), dim=-1)
        channels = torch.cat((channels, channels.new_zeros((1, 4))), dim=0)
        return self.local_projection(channels[neighbor].flatten(1))

    def forward(self, x: torch.Tensor, grid_y=None, grid_x=None, sample_indices=None, batch=None) -> torch.Tensor:
        projected = live_main_linear(self.input_proj, x, self.live_columns)
        if self.local_projection is not None:
            projected = projected + self._local(x, grid_y, grid_x, sample_indices, batch)
        h = self.input_norm(F.silu(projected))
        h = h + self.ffn1(self.norm1(h))
        h = h + self.ffn2(self.norm2(h))
        return h


def make_board_stem(in_channels, hidden_size, stem_type="cnn", local_stem=False):
    if stem_type == "cnn":
        return GomokuConvStem(in_channels, hidden_size, RMSNorm)
    if stem_type == "mlp":
        return GomokuTokenStem(in_channels, hidden_size, local_stem=local_stem)
    raise ValueError(f"Unknown Gomoku stem: {stem_type}")


def dense_board_stem(stem, raw, y, x, batch, height, width, frozen_indices=None):
    if isinstance(stem, GomokuConvStem):
        return stem.forward_dense(raw, y, x, batch, height, width, frozen_indices)
    if stem.local_projection is None:
        return stem(raw)
    sample_ids = torch.arange(batch, device=raw.device).repeat_interleave(height * width)
    return stem(raw, y, x, sample_ids, batch)


class KataGoGomokuNet(DenseEvalGridOwner, nn.Module):
    """
    Pure 1D Token-Packed Transformer Gomoku Neural Network.
    Directly consumes variable-length 1D token streams (Total_Tokens, in_channels)
    of any board size without 2D CNN padding or spatial scale matching.
    """
    def __init__(
        self,
        in_channels: int = LEGACY_MAIN_CHANNELS,
        hidden_size: int = 256,
        num_layers: int = 12,
        num_heads: int = 8,
        local_stem: bool = False,
        stem_type: Optional[str] = None,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.live_input_channels = (MAIN_LIVE_COUNT if in_channels == LEGACY_MAIN_CHANNELS
                                    else in_channels)
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.token_stem = make_board_stem(in_channels, hidden_size,
                                          stem_type or ("mlp" if local_stem else "cnn"), local_stem)

        # 2. Transformer Backbone: Alternating RoPE and NoPE Layers
        self.rope_2d = RotaryPositionEmbedding2D(
            dim=hidden_size // num_heads,
            num_heads=num_heads,
            per_head_theta=True,
        )
        self.layers = nn.ModuleList([
            GomokuTransformerBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                use_rope=(layer_idx % 2 == 0),
            )
            for layer_idx in range(num_layers)
        ])
        self.final_norm = RMSNorm(hidden_size)

        # 3. Multi-Task Output Heads
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.value_readout_head = QueryBoardReadout(hidden_size)
        self.value_head = global_head(3)
        self.auxiliary_readout_head = QueryBoardReadout(hidden_size)
        self.q_readout_head = QueryBoardReadout(hidden_size)
        self.fill_readout_head = BoardReadout(hidden_size)
        self.color_readout_head = BoardReadout(hidden_size)
        self.terminal_readout_head = BoardReadout(hidden_size)
        self.shape_readout_head = BoardReadout(hidden_size)
        self.auxiliary_head = global_head(1)
        self.q_head = global_head(1)
        self.future_occupancy_head = nn.Linear(48, 3)
        self.future_color_head = nn.Linear(48, 3)
        with torch.no_grad():
            self.future_occupancy_head.bias.copy_(torch.tensor([-3.48, -2.80, -2.18]))
        self.future_ownership_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.next_shape_loc_head = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.SiLU(),
            nn.Linear(hidden_size // 2, 1),
        )
        self.terminal_residual_head = nn.Linear(48, 1)
        nn.init.zeros_(self.terminal_residual_head.weight)
        nn.init.zeros_(self.terminal_residual_head.bias)
        self.next_shape_residual_head = nn.Linear(48, 1)
        nn.init.zeros_(self.next_shape_residual_head.weight)
        nn.init.zeros_(self.next_shape_residual_head.bias)

        self._eval_grid_cache = DenseEvalGridCache()

    def load_checkpoint_state_dict(self, state_dict: Dict, *, migrate_stem=False, assign=False):
        """Explicitly adapt a complete historical training/serving checkpoint."""
        return load_model_checkpoint(self, state_dict, make_board_stem,
                                     migrate_stem=migrate_stem, assign=assign)

    def _wdl(self, pooled):
        logits = self.value_head(pooled).float()
        probs = F.softmax(logits, dim=-1)
        return logits, probs, probs[:, :1] - probs[:, 2:]

    def _auxiliary(self, mlh, q, board_area):
        fraction = torch.sigmoid(self.auxiliary_head(mlh).float()[:,0])
        out = {"moves_left_fraction": fraction, "moves_left": fraction * board_area}
        if q is not None:
            out["search_value"] = torch.tanh(self.q_head(q).float()[:,0])
        return out

    def _maps(self, trunk, read):
        fill = self.future_occupancy_head(read(self.fill_readout_head))
        color = self.future_color_head(read(self.color_readout_head))
        terminal = self.future_ownership_head(trunk) + self.terminal_residual_head(read(self.terminal_readout_head))
        signed, compat, distribution = future_outputs(fill, color, terminal)
        shape = (self.next_shape_loc_head(trunk) + self.next_shape_residual_head(read(self.shape_readout_head))).squeeze(-1)
        return fill, color, terminal, signed, compat, distribution, shape

    def forward_packed(
        self,
        board_features: torch.Tensor,
        cu_seqlens: torch.Tensor,
        grid_y: torch.Tensor,
        grid_x: torch.Tensor,
        sample_indices: torch.Tensor,
        max_seqlen: int,
        *, search_only: bool = False, need_ownership: bool = False, readout_axis=None,
    ) -> Dict[str, torch.Tensor]:
        if board_features.ndim == 2:
            raw_tokens = board_features
            table_size = None if self.training else max(1, int(math.isqrt(max_seqlen)))
        else:
            raw_tokens = board_features[sample_indices, :, grid_y, grid_x]
            table_size = int(board_features.shape[2])

        tokens = self.token_stem(raw_tokens, grid_y, grid_x, sample_indices, len(cu_seqlens) - 1)

        for layer in self.layers:
            tokens = layer.forward_packed(
                tokens, self.rope_2d, grid_y, grid_x, cu_seqlens, max_seqlen, table_size
            )
        tokens = self.final_norm(tokens)

        policy_logits_packed = self.policy_head(tokens).squeeze(-1)
        # Match search-time policy normalization: occupied intersections never
        # participate in the policy softmax or its training gradients.
        mask_val = -1e4 if policy_logits_packed.dtype in (torch.float16, torch.bfloat16) else -1e9
        policy_logits_packed = policy_logits_packed.masked_fill(raw_tokens[:, main_tail_offset(raw_tokens.shape[-1]) + 1] <= 0.5, mask_val)
        height, width = (25, 25) if board_features.ndim == 2 else board_features.shape[-2:]
        layout = packed_readout_layout(grid_y, grid_x, sample_indices, cu_seqlens, height, width,
                                       readout_axis=readout_axis if board_features.ndim == 2 else None)
        def read(head):
            return head.packed(tokens, cu_seqlens, grid_y, grid_x, sample_indices, height, width,
                               layout=layout)
        _, value_pool = read(self.value_readout_head)
        _, aux_pool = read(self.auxiliary_readout_head)
        wdl_logits, wdl_probs, value = self._wdl(value_pool)
        def cells(head):
            return head.packed_cells(tokens, cu_seqlens, grid_y, grid_x, sample_indices, height, width, layout=layout)
        if search_only:
            aux = self._auxiliary(aux_pool, None, cu_seqlens.diff())
            out = {"policy_logits_packed":policy_logits_packed,"value":value,
                   "wdl_probs":wdl_probs,"moves_left_fraction":aux["moves_left_fraction"]}
            if need_ownership:
                terminal = self.future_ownership_head(tokens) + self.terminal_residual_head(cells(self.terminal_readout_head))
                out["ownership_packed"] = torch.tanh(terminal.float() * .5).squeeze(-1)
            return out
        _, q_pool = read(self.q_readout_head)
        fill, color, terminal, signed, compat, dist, shape = self._maps(tokens, cells)
        return {
            **self._auxiliary(aux_pool, q_pool, cu_seqlens.diff()),
            "future_fill_logits_packed": fill, "future_color_logits_packed": color,
            "terminal_ownership_logits_packed": terminal, "future_occupancy_probs_packed": dist,
            "policy_logits_packed": policy_logits_packed,
            "value_logits": (wdl_logits[:, :1] - wdl_logits[:, 2:]),
            "wdl_logits": wdl_logits,
            "wdl_probs": wdl_probs,
            "value": value,
            "future_ownership_logits_packed": compat,
            "future_ownership_packed": signed,
            "ownership_packed": signed[:, 3],
            "next_shape_loc_packed": shape,
        }

    def _forward_padded(self, x, legal, *, search_only=False, need_ownership=False):
        active = x[:, main_tail_offset(x.shape[1]) + 3] > 0.5
        counts = active.flatten(1).sum(dim=1, dtype=torch.int32)
        if not bool((counts > 0).all()):
            raise ValueError("Every sample must have an active board")
        sample, y, col = active.nonzero(as_tuple=True)
        bounds = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
        out = self.forward_packed(x, bounds, y, col, sample, x.shape[2] * x.shape[3],
                                  search_only=search_only, need_ownership=need_ownership)
        batch, _, height, width = x.shape
        index = y * width + col

        def spread(packed, fill=0.0):
            shape = (batch, height * width) + tuple(packed.shape[1:])
            dense = packed.new_full(shape, fill)
            dense[sample, index] = packed
            return dense

        logits = out["policy_logits_packed"]
        mask_val = -1e4 if logits.dtype in (torch.float16, torch.bfloat16) else -1e9
        logits = spread(logits, mask_val).masked_fill(~legal, mask_val)
        if search_only:
            result = {"policy_probs": F.softmax(logits, dim=-1).masked_fill(~legal, 0),
                      "value": out["value"], "wdl_probs": out["wdl_probs"],
                      "moves_left_fraction": out["moves_left_fraction"]}
            if need_ownership:
                result["ownership"] = spread(out["ownership_packed"])
            return result
        ownership = spread(out["ownership_packed"])
        location = spread(out["next_shape_loc_packed"])
        return {
            "policy_logits": logits,
            "policy_probs": F.softmax(logits, dim=-1).masked_fill(~legal, 0),
            "value_logits": out["value_logits"], "value": out["value"],
            "wdl_logits": out["wdl_logits"], "wdl_probs": out["wdl_probs"],
            "moves_left": out["moves_left"], "moves_left_fraction": out["moves_left_fraction"],
            "search_value": out["search_value"],
            "future_occupancy_probs": spread(out["future_occupancy_probs_packed"]),
            "future_ownership_logits": spread(out["future_ownership_logits_packed"]),
            "future_ownership": spread(out["future_ownership_packed"]),
            "ownership": ownership, "next_shape_loc": location,
            "next_shape_loc_probs": torch.sigmoid(location).masked_fill(~active.flatten(1), 0),
        }

    def forward(
        self, x: torch.Tensor, legal_mask: Optional[torch.Tensor] = None, *,
        assume_full_board: bool = False, search_only: bool = False, need_ownership: bool = False,
        replayable: bool = False, inference_angles=None, stem_indices=None,
    ) -> Dict[str, torch.Tensor]:
        B, C, H, W = x.shape
        N = H * W
        tail = main_tail_offset(C)
        active = x[:, tail+3].flatten(1) > 0.5
        legal = active & (x[:, tail+1].flatten(1) > 0.5)
        if legal_mask is not None:
            legal = legal & legal_mask.reshape(B, N).bool()
        if not assume_full_board and not bool(active.all()):
            return self._forward_padded(x, legal, search_only=search_only, need_ownership=need_ownership)
        tile_y, tile_x, cu_seqlens = self._eval_grid_cache.get(B, H, W, x.device)

        raw_tokens = x.flatten(2).transpose(1, 2).reshape(B * N, C)
        flat_tokens = dense_board_stem(self.token_stem, raw_tokens, tile_y, tile_x, B, H, W, stem_indices)

        table_size = max(H, W)
        angles = inference_angles
        if angles is None and not self.training and self.layers:
            angles = shared_inference_angles(self.rope_2d, flat_tokens, tile_y, tile_x, table_size, replayable)
        for layer in self.layers:
            flat_tokens = layer.forward_packed(
                flat_tokens, self.rope_2d, tile_y, tile_x, cu_seqlens, N, table_size, angles
            )
        flat_tokens = self.final_norm(flat_tokens)

        tokens = flat_tokens.view(B, N, self.hidden_size)
        policy_logits = self.policy_head(tokens).squeeze(-1)

        mask_val = -1e4 if policy_logits.dtype in (torch.float16, torch.bfloat16) else -1e9
        policy_logits = policy_logits.masked_fill(~legal, mask_val)

        _, value_pool = self.value_readout_head.dense(tokens, H, W)
        _, aux_pool = self.auxiliary_readout_head.dense(tokens, H, W)
        wdl_logits, wdl_probs, value = self._wdl(value_pool)
        q_pool = None if search_only else self.q_readout_head.dense(tokens,H,W)[1]
        auxiliary = self._auxiliary(aux_pool, q_pool, N)
        policy_probs = F.softmax(policy_logits, dim=-1).masked_fill(~legal, 0)
        if search_only:
            result = {"policy_probs": policy_probs, "value": value,
                      "wdl_probs": wdl_probs, "moves_left_fraction": auxiliary["moves_left_fraction"]}
            if need_ownership:
                result["ownership"] = torch.tanh((self.future_ownership_head(tokens) + self.terminal_residual_head(self.terminal_readout_head.dense_cells(tokens,H,W))).squeeze(-1).float() * .5)
            return result
        _, _, _, future_ownership, future_ownership_logits, dist, next_shape_loc = self._maps(tokens, lambda head: head.dense_cells(tokens,H,W))
        ownership = future_ownership[:, :, 3]

        return {
            **auxiliary,
            "future_occupancy_probs": dist,
            "policy_logits": policy_logits,
            "policy_probs": policy_probs,
            "value_logits": (wdl_logits[:, :1] - wdl_logits[:, 2:]),
            "wdl_logits": wdl_logits,
            "wdl_probs": wdl_probs,
            "value": value,
            "future_ownership_logits": future_ownership_logits,
            "future_ownership": future_ownership,
            "ownership": ownership,
            "next_shape_loc": next_shape_loc,
            "next_shape_loc_probs": torch.sigmoid(next_shape_loc),
        }
