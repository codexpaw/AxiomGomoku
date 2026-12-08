"""
Killer Feature Encoder for Gomoku Solver AI.
Combines 10 standard spatial board channels with 11 TSS threat branch origin planes:
Total = 21 Channels:
  [0..9]: Standard Gomoku Feature Channels
    [0] Current player's stones
    [1] Opponent's stones
    [2..3] Own and opposing cross-axis/open two builders
    [4..5] Own and opposing multiple threats (0.5 double three, 1.0 double four)
    [6] Color indicator (1.0 for Black, 0.0 for White)
    [7] Legal move mask
    [8] Proximate tactical mask
    [9] Board active bounds mask
  [10..20]: TSS Threat Space Hierarchy Origin Channels
    [10] Step 1: My Fives (CAT_FIVE)
    [11] Step 2: Opponent Fives (CAT_FIVE forced block)
    [12] Step 3: My Fours (Multi-Four / Live Four / Rush Four)
    [13] Step 4: Opponent Fours (Multi-Four / Live Four / Rush Four defense)
    [14] Step 5: My Threes (Multi-Three / Single Three)
    [15] Step 6: Opponent Threes (Multi-Three cross-block / Single Three defense)
    [16] Own two-stone windows (sleeping-three candidates)
    [17] Opposing two-stone windows
    [18] Own cross-axis, open and sleeping-two builders
    [19] Opposing cross-axis, open and sleeping-two builders
    [20] Tactical proposal (feature only, never restricts the legal policy)
"""

from typing import Optional, Dict, Tuple, List, Any
import numpy as np
from engine.gomoku_board import GomokuBoard
from model.feature_encoder import GomokuFeatureEncoder

from engine import genius_tss_ext


class KillerFeatureEncoder:
    NUM_BASE_CHANNELS = 10
    NUM_TSS_CHANNELS = 11
    TOTAL_CHANNELS = 21

    def __init__(self):
        self.base_encoder = GomokuFeatureEncoder()

    def encode(
        self,
        board: GomokuBoard,
        tss_solver: Optional[genius_tss_ext.GeniusPastimeSolver] = None,
        target_size: Optional[int] = None
    ) -> Tuple[np.ndarray, List[int], Dict[str, Any]]:
        """
        Encodes board state into (21, N, N) tensor along with TSS candidate moves.
        Returns:
            feature_tensor: np.ndarray of shape (21, T, T)
            candidate_moves: List of 1D move indices allowed by TSS hierarchy
            tss_meta: Dict with is_immediate_win, immediate_win_move, etc.
        """
        if board.rule != "freestyle":
            raise ValueError(
                f"KillerFeatureEncoder only supports 'freestyle' rule, got '{board.rule}'; use genius_tss_ext.search_rules for standard/renju."
            )
        N = board.size
        T = target_size if target_size is not None else N

        # 1. Base 10-channel encoding
        base_features = self.base_encoder.encode(board, target_size=T) # (10, T, T)

        # 2. Query C++ TSS for 11-channel threat origin planes
        if tss_solver is None:
            tss_solver = genius_tss_ext.GeniusPastimeSolver(N)
        tss_solver.set_board(board.board.astype(np.int32), int(board.current_player))
        cand_info = tss_solver.get_parallel_candidates(int(board.current_player), True)

        tss_planes = cand_info["planes"] # (11, N, N)
        candidate_moves = cand_info["moves"]

        # 3. Assemble into (21, T, T)
        full_tensor = np.zeros((self.TOTAL_CHANNELS, T, T), dtype=np.float32)
        full_tensor[:10] = base_features

        offset_r = (T - N) // 2
        offset_c = (T - N) // 2
        full_tensor[2:6, offset_r:offset_r + N, offset_c:offset_c + N] = cand_info["auxiliary_planes"]
        full_tensor[10:21, offset_r:offset_r + N, offset_c:offset_c + N] = tss_planes

        if T != N:
            candidate_moves = [(mv // N + offset_r) * T + (mv % N + offset_c) for mv in candidate_moves]
            if cand_info.get("immediate_win_move", -1) >= 0:
                imm = cand_info["immediate_win_move"]
                cand_info["immediate_win_move"] = (imm // N + offset_r) * T + (imm % N + offset_c)
            if cand_info.get("immediate_loss_move", -1) >= 0:
                imm_loss = cand_info["immediate_loss_move"]
                cand_info["immediate_loss_move"] = (imm_loss // N + offset_r) * T + (imm_loss % N + offset_c)

        return full_tensor, candidate_moves, cand_info
