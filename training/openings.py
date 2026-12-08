"""Neutral opening generation for paired Gomoku evaluations."""

from functools import lru_cache

import numpy as np

from engine import genius_tss_ext
from engine.gomoku_board import GomokuBoard
from engine.gomoku_cpp import SearchCancelled


BALANCED_OPENINGS = 49
BALANCED_PROBE_MS = 300.0
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))
_SHELLS = tuple(
    tuple((dr, dc) for dr in range(-distance, distance + 1)
          for dc in range(-distance, distance + 1) if max(abs(dr), abs(dc)) == distance)
    for distance in (1, 2, 3)
)


@lru_cache(maxsize=21)
def _six_windows(size):
    return np.asarray([
        [(r + k * dr) * size + c + k * dc for k in range(6)]
        for dr, dc in _DIRECTIONS
        for r in range(size) for c in range(size)
        if 0 <= r + 5 * dr < size and 0 <= c + 5 * dc < size
    ], dtype=np.intp).reshape(-1, 6)


def opening_threat_counts(grid, player):
    """Count the same six-point open-two and threat windows as the main Arena."""
    windows = grid.ravel()[_six_windows(len(grid))]
    usable = ~(windows == -player).any(axis=1)
    ends_open = (windows[:, 0] == 0) & (windows[:, 5] == 0)
    inside = np.count_nonzero(windows[:, 1:5] == player, axis=1)
    total = np.count_nonzero(windows == player, axis=1)
    twos = usable & ends_open & (inside == 2)
    threats = usable & np.where(ends_open, inside >= 3, total >= 4)
    return int(twos.sum()), int(threats.sum())


def dihedral_key(grid):
    """Canonical colored occupancy under all eight square symmetries."""
    rotations = (np.rot90(grid, turn) for turn in range(4))
    return min(min(rotated.tobytes(), rotated[:, ::-1].tobytes()) for rotated in rotations)


def _propose_opening(size, length, rng, solver):
    board = GomokuBoard(size)
    center = size // 2
    board.step(center + rng.randint(-1, 1), center + rng.randint(-1, 1))
    for ply in range(2, length + 1):
        tried = set()
        for _ in range(48):
            # Contact the preceding enemy move often, with room for local jumps.
            r, c = board.move_history[-1] if rng.random() < 0.55 else rng.choice(board.move_history)
            shell = rng.choices(_SHELLS, weights=(55, 35, 10))[0]
            dr, dc = rng.choice(shell)
            row, col = r + dr, c + dc
            if ((row, col) in tried or max(abs(row - center), abs(col - center)) > 5
                    or not board.is_legal_move(row, col)):
                continue
            tried.add((row, col))
            board.step(row, col)
            if (board.is_game_over or (ply == length and not _balanced_shape(board.board))
                    or (ply >= 5 and not _quiet(solver, board.board.astype(np.int32)))):
                board.undo_move()
                continue
            break
        else:
            return None
    board.current_player = int(board.current_player)
    return board


def _quiet(solver, grid):
    for color in (GomokuBoard.BLACK, GomokuBoard.WHITE):
        solver.set_board(grid, color)
        threats = solver.get_parallel_candidates(color, False)
        if (threats["is_immediate_win"] or threats["is_immediate_loss"]
                or threats["step3_rush_fours"] or threats["step5_my_multi_threes"]):
            return False
    return True


def _balanced_shape(grid):
    black_twos, black_threats = opening_threat_counts(grid, GomokuBoard.BLACK)
    white_twos, white_threats = opening_threat_counts(grid, GomokuBoard.WHITE)
    return (not black_threats and not white_threats
            and max(black_twos, white_twos) <= 4 and abs(black_twos - white_twos) <= 1)


def _undecided(board, solver):
    """Reject positions with a certified outcome for the actual side to move."""
    side = board.current_player
    solver.set_board(board.board.astype(np.int32), side)
    result = solver.solve(side, BALANCED_PROBE_MS)
    return result.status not in (genius_tss_ext.TSSStatus.TSS_WIN, genius_tss_ext.TSSStatus.TSS_LOSS)


def make_balanced_openings(size, rng, *, exclude=(), count=BALANCED_OPENINGS, stop_event=None):
    """Create a full set of quiet, distinct 6–10 ply openings, or fail explicitly."""
    occupied = {dihedral_key(grid.astype(np.int8, copy=False)) for grid in exclude}
    solver = genius_tss_ext.GeniusPastimeSolver(size)
    even, odd = (6, 8, 10), (7, 9)
    lengths = [even[index % len(even)] for index in range((count + 1) // 2)]
    lengths += [odd[index % len(odd)] for index in range(count // 2)]
    rng.shuffle(lengths)
    boards = []
    for length in lengths:
        for _ in range(512):
            if stop_event is not None and stop_event.is_set():
                raise SearchCancelled("Balanced opening generation cancelled")
            board = _propose_opening(size, length, rng, solver)
            if board is None:
                continue
            key = dihedral_key(board.board)
            if key in occupied or not _undecided(board, solver):
                continue
            if stop_event is not None and stop_event.is_set():
                raise SearchCancelled("Balanced opening generation cancelled")
            boards.append(board)
            occupied.add(key)
            break
        else:
            raise RuntimeError(f"Could not generate balanced {length}-ply opening {len(boards) + 1}/{count}")
    return boards
