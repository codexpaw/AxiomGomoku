import importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

source = Path(__file__).resolve().parents[1] / 'engine' / 'gomoku_board.py'
spec = importlib.util.spec_from_file_location('renju_stage', source)
stage = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stage)
GomokuBoard = stage.GomokuBoard

def parity(board, rng):
    native = board.native_rule_board()
    expected = np.zeros((board.size, board.size), dtype=bool)
    if not board.is_game_over:
        expected.flat[native.legal(board.current_player)] = True
    assert np.array_equal(board.get_legal_mask(), expected)
    for row, col in rng.integers(0, board.size, (12, 2)):
        assert board.is_legal_move(row, col) == expected[row, col]

@pytest.mark.parametrize('size', [0, 4, 26, -1, 15., '15', True, np.bool_(True)])
def test_invalid_size_does_not_mutate_existing_board(size):
    with pytest.raises(ValueError, match='integer in'):
        GomokuBoard(size)
    board = GomokuBoard(np.int64(5))
    board.step(2, 2)
    with pytest.raises(ValueError, match='integer in'):
        board.reset(size)
    assert (board.size, board.last_move, board.board.sum()) == (5, (2, 2), 1)

def test_fixed_cross_and_writable_snapshot_isolation():
    board = GomokuBoard(15, 'renju')
    board.board[[7, 7, 6, 8], [6, 8, 7, 7]] = 1
    assert not board.get_legal_mask()[7, 7]
    copy = board.copy()
    external = board.native_rule_board()
    external.load(np.zeros((15, 15), np.int8))
    assert not board.is_legal_move(7, 7)
    board.board.T[7, 6] = 0
    assert board.is_legal_move(7, 7)
    assert not copy.is_legal_move(7, 7)
    board.get_legal_mask().fill(False)
    assert board.get_legal_mask()[7, 7]
    board.current_player = -1
    assert board.get_legal_mask()[7, 7]
    board.current_player = 1
    board.reset(25)
    assert board.get_legal_mask().all()

@pytest.mark.parametrize('size', [5, 9, 15, 19, 25])
def test_game_edits_undo_copy_swap_and_invalid_grid(size):
    board = GomokuBoard(size, 'renju')
    rng = np.random.default_rng(size)
    for i in range(35):
        parity(board, rng)
        if board.is_game_over:
            board.reset()
        else:
            cells = np.argwhere(board.get_legal_mask())
            if len(cells):
                board.step(*cells[rng.integers(len(cells))])
        if i % 5 == 2:
            board.undo()
            parity(board.copy(), rng)
    baseline = board.board.copy()
    board.is_game_over = False
    board.current_player = 1
    board.board = baseline.T.astype(np.int16)
    parity(board, rng)
    board.board = baseline.astype(np.float64)
    parity(board, rng)
    board.board = np.full((size, size), 2, np.int8)
    with pytest.raises(ValueError): board.get_legal_mask()
    board.board = baseline
    parity(board, rng)

def test_parallel_disjoint_boards():
    def run(seed):
        rng = np.random.default_rng(seed)
        for _ in range(20):
            b = GomokuBoard(9, 'renju')
            b.board[:] = rng.choice([-1, 0, 1], (9, 9), p=(0.14, 0.72, 0.14))
            parity(b, rng)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(run, range(4)))
