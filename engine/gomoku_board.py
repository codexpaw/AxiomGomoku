"""
High-Performance Gomoku Bitboard & 2D Board Representation.
Supports board sizes from 5x5 through 25x25, fast 5-in-a-row checking,
Zobrist 64-bit Transposition Hashing, move generation, and 8-fold D4 dihedral spatial symmetry.
"""

from functools import lru_cache
from operator import index
from threading import local
from typing import List, Tuple, Optional, Dict
import numpy as np

# -------------------------------------------------------------
# Zobrist Hashing Constants (Precomputed 64-bit random keys using isolated RNG)
# -------------------------------------------------------------
_zobrist_rng = np.random.default_rng(1337)
_ZOBRIST_BLACK = _zobrist_rng.integers(1, 2**63 - 1, size=(25, 25), dtype=np.uint64)
_ZOBRIST_WHITE = _zobrist_rng.integers(1, 2**63 - 1, size=(25, 25), dtype=np.uint64)
_ZOBRIST_TURN = _zobrist_rng.integers(1, 2**63 - 1, dtype=np.uint64)


def _dihedral_indices(size, r, c):
    rr, cc = size - 1 - r, size - 1 - c
    return np.stack((r, c, rr, cc, r, c, rr, cc)), np.stack((c, rr, cc, r, cc, r, c, rr))


@lru_cache(maxsize=25)
def _canonical_zobrist_tables(size: int) -> np.ndarray:
    """Static keys for all original coordinates, colors and D4 transforms."""
    rows, cols = _dihedral_indices(size, *np.indices((size, size)))
    tables = np.stack((_ZOBRIST_WHITE[rows, cols], _ZOBRIST_BLACK[rows, cols]), axis=-1)
    tables = tables.reshape(8, size * size, 2)
    tables.setflags(write=False)
    return tables

def _validate_board_size(size) -> int:
    if isinstance(size, (bool, np.bool_)):
        raise ValueError("board size must be an integer in [5, 25]")
    try:
        size = index(size)
    except TypeError as exc:
        raise ValueError("board size must be an integer in [5, 25]") from exc
    if not 5 <= size <= 25:
        raise ValueError("board size must be an integer in [5, 25]")
    return size


# Only one workspace per thread, independent of public boards and snapshots.
# judge() temporarily writes trial stones, so never share it across threads.
_renju_workspace = local()


class GomokuBoard:
    """
    Gomoku Board with fast vector/bit-pattern operations and 64-bit Zobrist Hashing.
    Stones: 1 = Black, -1 = White, 0 = Empty.
    """
    BLACK = 1
    WHITE = -1
    EMPTY = 0

    def __init__(self, size: int = 15, rule: str = "freestyle"):
        if rule not in ("freestyle", "standard", "renju"):
            raise ValueError(f"Unsupported board rule: {rule}")
        size = _validate_board_size(size)
        self.size = size
        self.rule = rule
        self.board = np.zeros((size, size), dtype=np.int8)
        self.current_player = self.BLACK
        self.move_history: List[Tuple[int, int]] = []
        self.last_move: Optional[Tuple[int, int]] = None
        self.winner: Optional[int] = None
        self.is_game_over: bool = False
        self.zobrist_hash: int = (size << 56)

    def reset(self, size: Optional[int] = None):
        if size is not None:
            self.size = _validate_board_size(size)
        self.board = np.zeros((self.size, self.size), dtype=np.int8)
        self.current_player = self.BLACK
        self.move_history.clear()
        self.last_move = None
        self.winner = None
        self.is_game_over = False
        self.zobrist_hash = (self.size << 56)

    def copy(self) -> 'GomokuBoard':
        new_board = GomokuBoard(self.size, self.rule)
        new_board.board = self.board.copy()
        new_board.current_player = self.current_player
        new_board.move_history = list(self.move_history)
        new_board.last_move = self.last_move
        new_board.winner = self.winner
        new_board.is_game_over = self.is_game_over
        new_board.zobrist_hash = self.zobrist_hash
        return new_board

    def compute_zobrist_hash(self) -> int:
        """Recomputes the exact 64-bit Zobrist Hash from the current board grid and player turn."""
        N = self.size
        h = (N << 56)
        for r in range(N):
            for c in range(N):
                p = int(self.board[r, c])
                if p == self.BLACK:
                    h ^= int(_ZOBRIST_BLACK[r, c])
                elif p == self.WHITE:
                    h ^= int(_ZOBRIST_WHITE[r, c])
        if self.current_player == self.WHITE:
            h ^= int(_ZOBRIST_TURN)
        self.zobrist_hash = int(h)
        return int(h)

    def get_canonical_hash(self) -> int:
        """Return the legacy D4-symmetric Zobrist hash of the live grid.

        Only immutable coordinate keys are cached. Callers may replace or edit
        the public NumPy grid directly, so no per-position hash is cached.
        """
        n = self.size
        board = np.asarray(self.board)
        # The old code applied Python int() per cell, notably for externally
        # supplied floating-point diagrams. Keep that conversion off the hot path.
        if board.ndim != 2 or board.dtype.kind not in "iub":
            grid = np.fromiter((int(board[r, c]) for r in range(n) for c in range(n)),
                               dtype=object, count=n * n)
        else:
            if min(board.shape) < n:
                raise IndexError("Board array is smaller than its declared size")
            grid = board[:n, :n].reshape(-1)
        stones = np.flatnonzero(grid)
        base = n << 56
        turn = _ZOBRIST_TURN if self.current_player == self.WHITE else np.uint64(0)
        if not stones.size:
            return base | (int(turn) & 0x00FFFFFFFFFFFFFF)
        black = grid[stones] == self.BLACK
        if n <= _ZOBRIST_BLACK.shape[0]:
            keys = _canonical_zobrist_tables(n)[:, stones, black.astype(np.intp)]
        else:
            # Oversized diagnostic diagrams historically only indexed occupied
            # cells, so centered in-range coordinates can still be hashed.
            rows, cols = _dihedral_indices(n, *np.divmod(stones, n))
            keys = np.where(black, _ZOBRIST_BLACK[rows, cols], _ZOBRIST_WHITE[rows, cols])
        hashes = np.bitwise_xor.reduce(keys, axis=1, initial=turn)
        return base | (int(hashes.min()) & 0x00FFFFFFFFFFFFFF)

    def get_legal_moves(self) -> List[Tuple[int, int]]:
        """Returns list of (row, col) coordinates for empty cells."""
        if self.is_game_over:
            return []
        rows, cols = np.where(self.get_legal_mask())
        return list(zip(rows, cols))

    def get_legal_mask(self) -> np.ndarray:
        """Returns a boolean 2D mask of shape (size, size). True for legal moves."""
        if self.is_game_over:
            return np.zeros((self.size, self.size), dtype=bool)
        if self.rule == "renju" and self.current_player == self.BLACK:
            result = np.zeros((self.size, self.size), dtype=bool)
            native, _ = self._renju_rule_workspace()
            workspace = _renju_workspace
            if workspace.legal is None:
                workspace.legal = np.asarray(native.legal(self.BLACK), dtype=np.intp)
            result.flat[workspace.legal] = True
            return result
        return (self.board == self.EMPTY)

    def _renju_rule_workspace(self):
        from engine import genius_tss_ext
        workspace = _renju_workspace
        size = self.size
        if getattr(workspace, "size", None) != size:
            workspace.native = genius_tss_ext.RuleBoard(size, genius_tss_ext.Rule.RENJU)
            workspace.size = size
            workspace.snapshot = None
            workspace.legal = None
        # Public grid edits, array replacements, undo and alternate boards bypass
        # a move counter. Compare the actual int8 snapshot, never just a hash.
        # Match the native load binding's forcecast and shape validation.
        position = np.asarray(self.board, dtype=np.int8)
        if position.shape != (size, size):
            raise ValueError("invalid rule board size")
        snapshot = position.tobytes()
        if snapshot != workspace.snapshot:
            workspace.native.load(np.frombuffer(snapshot, dtype=np.int8).reshape(size, size))
            workspace.snapshot = snapshot
            workspace.legal = None
        return workspace.native, genius_tss_ext.RuleMove.FORBIDDEN

    def native_rule_board(self):
        """Return an independently loaded native snapshot; callers own it."""
        from engine import genius_tss_ext
        rules = {"freestyle": genius_tss_ext.Rule.FREESTYLE, "standard": genius_tss_ext.Rule.STANDARD,
                 "renju": genius_tss_ext.Rule.RENJU}
        native = genius_tss_ext.RuleBoard(self.size, rules[self.rule])
        native.load(self.board)
        return native

    def is_legal_move(self, row: int, col: int) -> bool:
        if row < 0 or row >= self.size or col < 0 or col >= self.size:
            return False
        if self.board[row, col] != self.EMPTY or self.is_game_over:
            return False
        if self.rule == "renju" and self.current_player == self.BLACK:
            native, forbidden = self._renju_rule_workspace()
            return native.judge(row * self.size + col, self.current_player) != forbidden
        return True

    def step(self, row: int, col: int) -> Tuple[bool, Optional[int]]:
        """
        Plays a move at (row, col).
        Maintains O(1) incremental Zobrist hash.
        Returns: (is_game_over, winner)
        """
        if not self.is_legal_move(row, col):
            raise ValueError(f"Illegal move ({row}, {col}) on board size {self.size}")

        player = self.current_player
        self.board[row, col] = player
        self.move_history.append((row, col))
        self.last_move = (row, col)

        # Update Zobrist Hash
        if player == self.BLACK:
            self.zobrist_hash ^= int(_ZOBRIST_BLACK[row, col])
        else:
            self.zobrist_hash ^= int(_ZOBRIST_WHITE[row, col])
        self.zobrist_hash ^= int(_ZOBRIST_TURN)

        # Fast 5-in-a-row check
        if self._check_win_at(row, col, player):
            self.winner = player
            self.is_game_over = True
            return True, player

        # Check for draw
        if not np.any(self.board == self.EMPTY):
            self.winner = 0  # Draw
            self.is_game_over = True
            return True, 0

        # Switch player
        self.current_player = -self.current_player
        return False, None

    def undo_move(self):
        """Reverts the last move and updates Zobrist hash."""
        if not self.move_history:
            return
        row, col = self.move_history.pop()
        player = self.board[row, col]
        self.board[row, col] = self.EMPTY

        # Revert Zobrist
        if player == self.BLACK:
            self.zobrist_hash ^= int(_ZOBRIST_BLACK[row, col])
        else:
            self.zobrist_hash ^= int(_ZOBRIST_WHITE[row, col])
        self.zobrist_hash ^= int(_ZOBRIST_TURN)

        self.current_player = player
        self.winner = None
        self.is_game_over = False
        self.last_move = self.move_history[-1] if self.move_history else None

    def undo(self):
        """Alias for undo_move."""
        return self.undo_move()

    def _check_win_at(self, r: int, c: int, player: int) -> bool:
        """Checks if placing a stone at (r, c) creates >= 5 consecutive stones."""
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]
        size = self.size
        board = self.board

        for dr, dc in directions:
            count = 1
            # Forward search
            nr, nc = r + dr, c + dc
            while 0 <= nr < size and 0 <= nc < size and board[nr, nc] == player:
                count += 1
                nr += dr
                nc += dc

            # Backward search
            nr, nc = r - dr, c - dc
            while 0 <= nr < size and 0 <= nc < size and board[nr, nc] == player:
                count += 1
                nr -= dr
                nc -= dc

            exact = self.rule == "standard" or (self.rule == "renju" and player == self.BLACK)
            if count == 5 or (count > 5 and not exact):
                return True

        return False

    def detect_immediate_threats(self) -> Dict[str, List[Tuple[int, int]]]:
        """
        Cross-Window Tactical Threat & Attack Speed Arbiter:
        Detects:
          - 'winning_moves': Instant 1-move win for current player (5-in-a-row).
          - 'must_defend_moves': Instant 1-move defense needed to block opponent's 5-in-a-row (Rush/Open Four).
        """
        player = self.current_player
        opponent = -player
        winning_moves = []
        must_defend_moves = []

        legal_moves = self.get_legal_moves()
        for r, c in legal_moves:
            # Check if this move wins for current player
            if self._check_win_at(r, c, player):
                winning_moves.append((r, c))
            # Check if this move blocks opponent's immediate win
            if self._check_win_at(r, c, opponent):
                must_defend_moves.append((r, c))

        return {
            "winning_moves": winning_moves,
            "must_defend_moves": must_defend_moves,
        }

    def get_live_stone_density_map(self) -> np.ndarray:
        """
        Detects live/active stones that have viable 5-in-a-row potential line spans (>=5),
        filters out dead suffocated stones, and builds a continuous soft tactical density map:
          - Inside active 5x5 window (d <= 2 of live stones): density = 1.0 (Full 100% Focus)
          - Distance = 3: density = 0.85 (Soft Transition Zone)
          - Distance >= 4: density = 0.65 (Global Context Preserved, ZERO Hard-Pruning!)
        """
        N = self.size
        grid = self.board
        if not np.any(grid != self.EMPTY):
            density = np.full((N, N), 0.70, dtype=np.float32)
            c = N // 2
            density[max(0, c - 2):min(N, c + 3), max(0, c - 2):min(N, c + 3)] = 1.0
            return density

        occupied = np.where(grid != self.EMPTY)
        occupied_coords = list(zip(occupied[0], occupied[1]))
        live_stones = []
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for r, c in occupied_coords:
            p = grid[r, c]
            opp = -p
            is_live = False

            # Check if this stone has potential to make 5 in any of the 4 directions
            for dr, dc in directions:
                span = 1
                nr, nc = r + dr, c + dc
                while 0 <= nr < N and 0 <= nc < N and grid[nr, nc] != opp:
                    span += 1
                    nr += dr
                    nc += dc

                nr, nc = r - dr, c - dc
                while 0 <= nr < N and 0 <= nc < N and grid[nr, nc] != opp:
                    span += 1
                    nr -= dr
                    nc -= dc

                if span >= 5:
                    is_live = True
                    break

            if is_live:
                live_stones.append((r, c))

        if not live_stones:
            live_stones = occupied_coords

        # Fully Vectorized Distance Calculation with SIMD NumPy (0 Python Loops)
        live_arr = np.array(live_stones, dtype=np.int32)
        live_r = live_arr[:, 0, None, None] # (L, 1, 1)
        live_c = live_arr[:, 1, None, None] # (L, 1, 1)
        grid_r = np.arange(N, dtype=np.int32)[None, :, None] # (1, N, 1)
        grid_c = np.arange(N, dtype=np.int32)[None, None, :] # (1, 1, N)

        chebyshev_dist = np.maximum(np.abs(grid_r - live_r), np.abs(grid_c - live_c)).min(axis=0) # (N, N)
        density = np.where(chebyshev_dist <= 2, 1.0, np.where(chebyshev_dist == 3, 0.85, 0.65)).astype(np.float32)
        return density

    def compute_directional_reachability_map(self, target_empty_count: int = 25, friendly_weight: float = 1.5, sharpness_power: float = 1.3) -> np.ndarray:
        """Normalize the product of the four bidirectional accessibility scores.

        Empty cells in the closest requested set count as one; friendly stones
        count as friendly_weight. An opponent ends a ray, with a contact bonus
        for an immediately adjacent opponent. Each product is raised to
        sharpness_power. An all-zero product falls back to the legal mask.
        This diagnostic map is separate from the native search prior.
        """
        if not np.isfinite(sharpness_power) or sharpness_power <= 0:
            raise ValueError("sharpness_power must be finite and positive")
        if not np.isfinite(friendly_weight) or friendly_weight < 0:
            raise ValueError("friendly_weight must be finite and nonnegative")
        # A common positive factor per axis cancels during normalization.
        unit = 1.0 / max(1.0, friendly_weight)
        stone = friendly_weight / max(1.0, friendly_weight)
        N = self.size
        grid = self.board
        log_scores = np.full((N, N), -np.inf, dtype=np.float64)
        player = self.current_player
        opponent = -player
        directions = [(0, 1), (1, 0), (1, 1), (1, -1)]

        for r0 in range(N):
            for c0 in range(N):
                if grid[r0, c0] != self.EMPTY:
                    continue

                # 1. Gather up to target_empty_count (25) empty cells layer-by-layer
                collected_empty = {(r0, c0)}
                for d in range(1, N):
                    if len(collected_empty) >= target_empty_count:
                        break
                    layer_cells = []
                    for dr in range(-d, d + 1):
                        for dc in range(-d, d + 1):
                            if max(abs(dr), abs(dc)) == d:
                                r, c = r0 + dr, c0 + dc
                                if 0 <= r < N and 0 <= c < N and grid[r, c] == self.EMPTY:
                                    layer_cells.append((r, c))
                    layer_cells.sort(key=lambda p: (p[0] - r0) ** 2 + (p[1] - c0) ** 2)
                    for p in layer_cells:
                        collected_empty.add(p)
                        if len(collected_empty) >= target_empty_count:
                            break

                # 2. Count directional lengths along 4 axes
                axis_scores = []
                for dr, dc in directions:
                    span_f = 0.0
                    step = 1
                    while True:
                        r, c = r0 + step * dr, c0 + step * dc
                        if not (0 <= r < N and 0 <= c < N):
                            break
                        if grid[r, c] == opponent:
                            if step == 1:
                                span_f += stone  # Tactical contact bonus
                            break
                        if (r, c) in collected_empty and grid[r, c] == self.EMPTY:
                            span_f += unit
                        elif grid[r, c] == player:
                            span_f += stone
                        else:
                            break
                        step += 1

                    span_b = 0.0
                    step = 1
                    while True:
                        r, c = r0 - step * dr, c0 - step * dc
                        if not (0 <= r < N and 0 <= c < N):
                            break
                        if grid[r, c] == opponent:
                            if step == 1:
                                span_b += stone  # Tactical contact bonus
                            break
                        if (r, c) in collected_empty and grid[r, c] == self.EMPTY:
                            span_b += unit
                        elif grid[r, c] == player:
                            span_b += stone
                        else:
                            break
                        step += 1

                    axis_scores.append(span_f + span_b)

                if min(axis_scores) > 0:
                    log_scores[r0, c0] = np.log(axis_scores).sum()

        peak = log_scores.max()
        if np.isfinite(peak):
            # Shift before scaling to avoid overflow for large exponents.
            with np.errstate(over="ignore", under="ignore"):
                scores = np.exp((log_scores - peak) * sharpness_power)
            return (scores / scores.sum()).astype(np.float32)
        legal_mask = self.get_legal_mask().astype(np.float32)
        mask_sum = float(legal_mask.sum())
        return legal_mask / max(1.0, mask_sum)

    def get_ownership(self) -> np.ndarray:
        """
        Computes stone/territorial ownership matrix of shape (size, size).
        Values in [-1.0, 1.0]: 1.0 = solid black, -1.0 = solid white, 0.0 = neutral/uncontrolled.
        KataGo style dense spatial label for auxiliary training.
        """
        ownership = np.zeros((self.size, self.size), dtype=np.float32)
        if not self.is_game_over or self.winner is None or self.winner == 0:
            return self.board.astype(np.float32)

        winner = self.winner
        ownership = self.board.astype(np.float32)

        # Winner gets a territorial boost on surrounding empty nodes
        for r in range(self.size):
            for c in range(self.size):
                if self.board[r, c] == self.EMPTY:
                    r_min, r_max = max(0, r - 1), min(self.size, r + 2)
                    c_min, c_max = max(0, c - 1), min(self.size, c + 2)
                    neighbors = self.board[r_min:r_max, c_min:c_max]
                    winner_count = np.sum(neighbors == winner)
                    loser_count = np.sum(neighbors == -winner)
                    if winner_count > loser_count:
                        ownership[r, c] = 0.5 * winner
                    elif loser_count > winner_count:
                        ownership[r, c] = -0.5 * winner

        return ownership

    @staticmethod
    def get_symmetries(
        board_tensor: np.ndarray,
        policy_vec: np.ndarray,
        ownership_mat: Optional[np.ndarray] = None
    ) -> List[Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]]:
        """
        Generates all 8 D4 dihedral symmetry transformations (rotations & reflections)
        to augment self-play data by 8x without extra search cost.
        """
        results = []
        H = board_tensor.shape[1]
        W = board_tensor.shape[2]

        pi_mat = policy_vec.reshape(H, W) if policy_vec.ndim == 1 else policy_vec
        has_owner = ownership_mat is not None

        for k in range(4):
            # Rotations (0, 90, 180, 270 degrees)
            rot_board = np.rot90(board_tensor, k=k, axes=(1, 2))
            rot_pi = np.rot90(pi_mat, k=k, axes=(0, 1))
            rot_owner = np.rot90(ownership_mat, k=k, axes=(0, 1)) if has_owner else None
            results.append((np.ascontiguousarray(rot_board), rot_pi.flatten(), rot_owner))

            # Reflections (Horizontal Flip)
            flip_board = np.flip(rot_board, axis=2)
            flip_pi = np.fliplr(rot_pi)
            flip_owner = np.fliplr(rot_owner) if has_owner else None
            results.append((np.ascontiguousarray(flip_board), flip_pi.flatten(), flip_owner))

        return results

    def get_next_shape_loc(self, next_r: int, next_c: int, next_player: int) -> np.ndarray:
        """
        Extracts spatial focus heatmap centered on tactical threat formed by the next move at (next_r, next_c).
        Parallelized and accelerated in C++ FastBoard.
        Returns:
          - next_shape_loc (np.ndarray, shape (size, size): spatial heatmap centered on tactical focus)
        """
        from engine.gomoku_cpp import FastBoard
        fb = FastBoard(self.size)
        fb.set_board(self.board, self.current_player)
        loc_heat = fb.get_next_shape_loc(next_r, next_c, next_player)
        return np.array(loc_heat, dtype=np.float32).reshape(self.size, self.size)
