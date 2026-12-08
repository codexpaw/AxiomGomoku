"""
KataGo-Aligned Spatial Feature Plane Encoder for Gomoku.
Encodes board states into multi-channel 2D spatial tensors (B, C, H, W).
Supports curriculum zero-padding (e.g. 9x9 board embedded in 15x15 tensor).
"""

from typing import Optional
import hashlib
import numpy as np
import torch
from engine.gomoku_board import GomokuBoard
from model.board_features import LEGACY_MAIN_CHANNELS, MAIN_LIVE_COUNT, compact_main_planes, main_tail_offset

try:
    from engine.gomoku_cpp import FastBoard
except ImportError:
    FastBoard = None


class GomokuFeatureEncoder:
    """
    Feature Channels (Total = 10 Channels):
      [0] Current player's stones (1.0 or 0.0)
      [1] Opponent's stones (1.0 or 0.0)
      [2..5] Reserved zero planes for existing checkpoints
      [6] Color/Turn Indicator (1.0 if Black, 0.0 if White)
      [7] Legal move mask (1.0 on empty spots, 0.0 on occupied)
      [8] Proximate tactical mask (1.0 within distance 2 of stones)
      [9] Board active bounds mask (1.0 inside N x N, 0.0 in outer padded margin)
    """
    NUM_CHANNELS = LEGACY_MAIN_CHANNELS

    @staticmethod
    def state_hash(features: np.ndarray) -> int:
        """Replay identity covers position features and tactical planes."""
        compact = features if features.dtype == np.int8 else np.rint(features * 100).astype(np.int8)
        hasher = hashlib.blake2b(digest_size=8)
        # Keep historical identities across representation-only replay migration.
        compact_layout = compact.shape[0] == MAIN_LIVE_COUNT
        shape = (LEGACY_MAIN_CHANNELS, *compact.shape[1:]) if compact_layout else compact.shape
        hasher.update(bytes(shape))
        hasher.update(compact[:2].tobytes())
        hasher.update(compact[2 if compact_layout else 6:].tobytes())
        digest = hasher.digest()
        return int.from_bytes(digest, "little")

    def encode(self, board: GomokuBoard, target_size: Optional[int] = None, *, compact: bool = False) -> np.ndarray:
        """
        Encodes public legacy 10 planes or the six live planes when requested.
        Defaults to native dynamic board size (0 artificial padding).
        """
        channels = MAIN_LIVE_COUNT if compact else self.NUM_CHANNELS
        tail = main_tail_offset(channels)
        N = board.size
        T = target_size if target_size is not None else N
        assert N <= T, f"Board size {N} cannot exceed target tensor size {T}"

        if FastBoard is not None and board.rule == "freestyle" and 5 <= N <= T <= 25:
            native = FastBoard(N)
            native.set_board(board.board, int(board.current_player))
            if compact and hasattr(native, "encode_compact_planes"):
                tensor = native.encode_compact_planes(T)
            else:
                tensor = native.encode_planes(T)
                if compact:
                    tensor = compact_main_planes(tensor)
            # The public board owns terminal state, including directly loaded analysis diagrams.
            offset = (T - N) // 2
            tensor[tail+1, offset:offset + N, offset:offset + N] = board.get_legal_mask()
            return tensor

        tensor = np.zeros((channels, T, T), dtype=np.float32)

        # Placement offsets (0 when native T == N)
        offset_r = (T - N) // 2
        offset_c = (T - N) // 2

        player = board.current_player
        opponent = -player

        # [0] Current player stones, [1] Opponent stones
        tensor[0, offset_r:offset_r + N, offset_c:offset_c + N] = (board.board == player).astype(np.float32)
        tensor[1, offset_r:offset_r + N, offset_c:offset_c + N] = (board.board == opponent).astype(np.float32)

        # [6] Color indicator (1.0 for Black, 0.0 for White)
        tensor[tail, offset_r:offset_r + N, offset_c:offset_c + N] = (1.0 if player == GomokuBoard.BLACK else 0.0)

        # [7] Legal move mask
        legal_mask = board.get_legal_mask()
        tensor[tail+1, offset_r:offset_r + N, offset_c:offset_c + N] = legal_mask.astype(np.float32)

        # [8] Live-Stone Soft Tactical Density Plane (Active 5x5 window=1.0, rad=0.85, outer=0.65)
        live_density = board.get_live_stone_density_map()
        tensor[tail+2, offset_r:offset_r + N, offset_c:offset_c + N] = live_density

        # [9] Active bounds mask (1.0 inside N x N, 0.0 in outer padding)
        tensor[tail+3, offset_r:offset_r + N, offset_c:offset_c + N] = 1.0

        return tensor

    def encode_torch(self, board: GomokuBoard, device: torch.device, target_size: Optional[int] = None) -> torch.Tensor:
        """Encodes board to a PyTorch tensor (1, C, H, W)."""
        np_arr = self.encode(board, target_size=target_size)
        return torch.from_numpy(np_arr).unsqueeze(0).to(device=device, dtype=torch.float32)
