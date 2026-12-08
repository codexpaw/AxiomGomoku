"""Independently check certificates and follow the winning line to terminal."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.match_151 import GomocupProcess, five, load_positions
from engine.gomoku_cpp import FastBoard, FastMCGSEngine, genius_tss_ext


@lru_cache(maxsize=8)
def five_windows(size):
    windows = [[] for _ in range(size * size)]
    for y in range(size):
        for x in range(size):
            for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if 0 <= y + 4 * dy < size and 0 <= x + 4 * dx < size:
                    points = [(y + k * dy) * size + x + k * dx for k in range(5)]
                    mask = sum(1 << p for p in points)
                    for p in points:
                        windows[p].append(mask ^ (1 << p))
    return windows


def set_bits(mask):
    while mask:
        bit = mask & -mask
        mask ^= bit
        yield bit.bit_length() - 1, bit


def verify(board, attacker, move, depth, proof):
    size = board.shape[0]
    windows = five_windows(size)
    all_cells = (1 << (size * size)) - 1
    own = sum(1 << i for i, value in enumerate(board.flat) if value == attacker)
    enemy = sum(1 << i for i, value in enumerate(board.flat) if value == -attacker)

    def completes(stones, point):
        return 0 <= point < len(windows) and any((stones & w) == w for w in windows[point])

    @lru_cache(maxsize=65_536)
    def wins(stones, other):
        return sum(bit for point, bit in set_bits(all_cells ^ (stones | other)) if completes(stones, point))

    def short(stones, other, remaining):
        empty = all_cells ^ (stones | other)
        if remaining > 0 and wins(stones, other):
            return True
        if remaining < 3:
            return False
        against = wins(other, stones)
        if against.bit_count() > 1:
            return False
        return any(wins(stones | bit, other).bit_count() > 1
                   for _, bit in set_bits(against or empty))

    checked = set()

    def visit(stones, other, action, remaining, node):
        if remaining <= 0 or not 0 <= action < len(windows) or (stones | other) & (1 << action):
            return False
        key = stones, other, action, remaining
        if key in checked:
            return True
        if completes(stones, action):
            return True
        if remaining < 3:
            return False
        stones |= 1 << action
        if wins(other, stones):
            return False
        threats = wins(stones, other)
        if threats.bit_count() > 1:
            return True
        empty = all_cells ^ (stones | other)
        if not empty:
            return False
        branches = node.get("responses", {})
        for response, bit in set_bits(threats or empty):
            child = branches.get(response)
            if child and visit(stones, other | bit, child["my_move"], remaining - 2, child):
                continue
            if not short(stones, other | bit, min(3, remaining - 2)):
                return False
        checked.add(key)
        return True

    return visit(own, enemy, move, depth, proof)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fixtures", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rapfi", type=Path, required=True)
    p.add_argument("--focus", type=int, nargs="*")
    p.add_argument("--budget", type=float, default=100)
    args = p.parse_args()
    cases = load_positions(args.fixtures)
    if args.focus:
        cases = [case for case in cases if case.id in args.focus]
    rapfi = GomocupProcess(args.rapfi.resolve(), False, 55)
    try:
        with args.output.open("w", encoding="utf-8") as out:
            for case in cases:
                print(f"Checking #{case.id}", flush=True)
                history, cells = case.history[:], case.board[:]
                board = np.array(cells, dtype=np.int32).reshape(15, 15)
                solver = genius_tss_ext.GeniusPastimeSolver(15)
                solver.node_budget = 1_500_000
                solver.set_board(board, 1)
                result = solver.solve(1, args.budget)
                entry = {"id": case.id, "status": result.status.name, "move": result.best_move,
                         "depth": result.depth, "verified": False, "terminal": None}
                if result.status == genius_tss_ext.TSS_WIN:
                    certificate = result.get_proof_dict(15)
                    print(f"Checking #{case.id} certificate depth {result.depth}", flush=True)
                    entry["verified"] = verify(board, 1, result.best_move, result.depth, certificate)
                    assert entry["verified"], entry
                    proof = genius_tss_ext.WinningContinuation()
                    proof.remember(board, 1, result)
                    native = FastMCGSEngine(root_proof_ms=args.budget)
                    fast = FastBoard(15)
                    fast.set_board(board, 1)
                    # A certified root or continuation cannot request a network evaluation.
                    def unused(*_):
                        raise AssertionError("certified line unexpectedly requested a network")
                    entry["native_root"], entry["native_carries"] = False, 0
                    try:
                        _, _, move, *_ = native.search(fast, 1400, 0, False, 0.3, 0, 15, unused, -1, 0.75, 16)
                        entry["native_root"] = move >= 0 and native.stats()["proof_available"]
                    except AssertionError:
                        move = -1
                    rapfi.reset()
                    use_graph = entry["native_root"]
                    move = move if use_graph else result.best_move
                    while True:
                        assert 0 <= move < len(cells) and cells[move] == 0, (entry, history, move)
                        cells[move] = 1
                        history.append((1, move))
                        if five(cells, move, 1):
                            entry["terminal"] = 1
                            break
                        reply, *_ = rapfi.move(history, -1)
                        assert cells[reply] == 0
                        cells[reply] = -1
                        history.append((-1, reply))
                        assert not five(cells, reply, -1), (entry, history)
                        board = np.array(cells, dtype=np.int32).reshape(15, 15)
                        if use_graph:
                            # Simulate model hot reload and explicit DAG eviction between turns.
                            native.reset(keep_proofs=True)
                            fast.set_board(board, 1)
                            _, _, move, *_ = native.search(fast, 1400, 0, False, 0.3, 0, 15, unused, -1, 0.75, 16)
                            assert native.stats()["proof_carried"], (entry, history)
                            entry["native_carries"] += 1
                        else:
                            response = proof.resume(board, 1)
                            assert response.status == genius_tss_ext.TSS_WIN, (entry, history)
                            move = response.best_move
                    entry["played_plies"] = len(history) - len(case.history)
                out.write(json.dumps(entry) + "\n")
                out.flush()
    finally:
        rapfi.close()


if __name__ == "__main__":
    main()
