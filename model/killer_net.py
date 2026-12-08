"""
Specialized Killer Neural Network (GomokuKillerNet) for Gomoku Solver AI.
Unified with KataGoGomokuNet Pure 1D Token-Packed Transformer Architecture:
  - Directional Depthwise Conv Stem (GomokuConvStem by default; legacy token stem optional)
  - Any mix of board sizes (9x9, 15x15, 19x19) fed directly as 1D token streams
  - Non-Causal FlashAttention-2 Varlen + Learnable 2D RoPE
  - 3-Class Outcome Head (WIN=0, LOSS=1, NONE=2) + Subspace-Masked Policy Head
"""

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.checkpoint_migration import load_model_checkpoint
from model.eval_grid_cache import DenseEvalGridCache, DenseEvalGridOwner
from model.spatial_readout import KillerQueryBoardReadout, global_head, packed_readout_layout
from model.rope2d import RotaryPositionEmbedding2D
from model.gomoku_transformer import (
    RMSNorm,
    make_board_stem,
    dense_board_stem,
    GomokuTransformerBlock,
    shared_inference_angles,
)


class GomokuKillerNet(DenseEvalGridOwner, nn.Module):
    def __init__(
        self,
        in_channels: int = 21,
        hidden_size: int = 256,
        num_layers: int = 8,
        num_heads: int = 8,
        rope_theta: float = 32.0,
        stem_type: str = 'cnn',
    ):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.num_heads = num_heads

        self.token_stem = make_board_stem(in_channels, hidden_size, stem_type)
        self.rope_2d = RotaryPositionEmbedding2D(
            dim=hidden_size // num_heads,
            num_heads=num_heads,
            theta=rope_theta,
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

        self.outcome_readout_head = KillerQueryBoardReadout(hidden_size)
        self.outcome_head = global_head(3)
        self.policy_head = nn.Sequential(
            nn.Linear(hidden_size, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

        self._eval_grid_cache = DenseEvalGridCache()

    def load_checkpoint_state_dict(self, state_dict: Dict, *, migrate_stem=False, assign=False):
        """Explicitly adapt a complete historical training/serving checkpoint."""
        return load_model_checkpoint(self, state_dict, make_board_stem,
                                     migrate_stem=migrate_stem, assign=assign, tactical=True)

    def forward_packed(
        self,
        board_features: torch.Tensor,
        cu_seqlens: torch.Tensor,
        grid_y: torch.Tensor,
        grid_x: torch.Tensor,
        sample_indices: torch.Tensor,
        max_seqlen: int,
        candidate_mask_packed: Optional[torch.Tensor] = None,
        *, readout_axis=None,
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
        if candidate_mask_packed is not None:
            mask_val = -1e4 if policy_logits_packed.dtype in (torch.float16, torch.bfloat16) else -1e9
            policy_logits_packed = policy_logits_packed.masked_fill(~candidate_mask_packed.bool(), mask_val)

        height, width = (25, 25) if board_features.ndim == 2 else board_features.shape[-2:]
        layout = packed_readout_layout(grid_y, grid_x, sample_indices, cu_seqlens, height, width,
                                       readout_axis=readout_axis if board_features.ndim == 2 else None)
        _, pooled, query = self.outcome_readout_head.packed(
            tokens, cu_seqlens, grid_y, grid_x, sample_indices, height, width,
            layout=layout,
        )
        outcome_logits = self.outcome_head(pooled) + query
        outcome_probs = F.softmax(outcome_logits, dim=-1)

        return {
            "outcome_logits": outcome_logits,
            "outcome_probs": outcome_probs,
            "policy_logits_packed": policy_logits_packed,
        }

    def forward(
        self,
        x: torch.Tensor,
        candidate_mask: Optional[torch.Tensor] = None, *,
        search_only: bool = False, replayable: bool = False, inference_angles=None, stem_indices=None,
    ) -> Dict[str, torch.Tensor]:
        B, C, H, W = x.shape
        N = H * W
        tile_y, tile_x, cu_seqlens = self._eval_grid_cache.get(B, H, W, x.device)

        raw_tokens = x.flatten(2).transpose(1, 2).reshape(B * N, C)
        flat_tokens = dense_board_stem(self.token_stem, raw_tokens, tile_y, tile_x, B, H, W, stem_indices)

        table_size = int(H)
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
        if candidate_mask is not None:
            if candidate_mask.ndim == 3:
                candidate_mask = candidate_mask.flatten(1)
            mask_invalid = ~candidate_mask.bool()
            mask_val = -1e4 if policy_logits.dtype in (torch.float16, torch.bfloat16) else -1e9
            # The intermediate logits/probabilities are private, so inference can
            # reuse their storage while preserving the original softmax and its masks.
            if not torch.is_grad_enabled():
                policy_logits.masked_fill_(mask_invalid, mask_val)
                policy_probs = F.softmax(policy_logits, dim=-1).masked_fill_(mask_invalid, 0.0)
            else:
                policy_logits = policy_logits.masked_fill(mask_invalid, mask_val)
                policy_probs = F.softmax(policy_logits, dim=-1).masked_fill(mask_invalid, 0.0)
        else:
            policy_probs = F.softmax(policy_logits, dim=-1)
        _, pooled, query = self.outcome_readout_head.dense(tokens, H, W)
        outcome_logits = self.outcome_head(pooled) + query
        outcome_probs = F.softmax(outcome_logits, dim=-1)

        if search_only:
            return {"policy_probs": policy_probs, "outcome_probs": outcome_probs}
        return {
            "outcome_logits": outcome_logits,
            "outcome_probs": outcome_probs,
            "policy_logits": policy_logits,
            "policy_probs": policy_probs,
        }
