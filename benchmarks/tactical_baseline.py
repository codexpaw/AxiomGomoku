"""Measure Freestyle tactical coverage on the PCN Gomoku SGFs."""
import argparse
from collections import Counter
import importlib
from pathlib import Path
import statistics
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


sys.path.insert(0, str(ROOT))
from engine.gomoku_board import GomokuBoard
from engine.position_records import sgf_positions as positions


def check_pv(initial, player, result):
    if result.status.name != "TSS_WIN":
        return
    board = GomokuBoard(len(initial))
    board.board[:] = initial
    board.current_player = player
    for move in result.path:
        row, col = divmod(move, board.size)
        if not board.is_legal_move(row, col):
            raise AssertionError(f"Illegal move in reported PV: {(row, col)}")
        board.step(row, col)
    if not board.is_game_over or board.winner != player or len(result.path) > result.depth:
        raise AssertionError(f"PV does not realize the reported mate: {result.path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sgf_dir", type=Path)
    parser.add_argument("--module-dir", type=Path, default=ROOT / "engine")
    parser.add_argument("--budget-ms", type=float, default=25)
    parser.add_argument("--nodes", type=int, default=200_000)
    parser.add_argument("--max-plies", type=int, help="Benchmark bounded all-move search")
    parser.add_argument("--check-pv", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, str(args.module_dir))
    ext = importlib.import_module("genius_tss_ext")
    counts = Counter()
    durations = []
    solvers = {}
    total_nodes = 0
    prunes = Counter()
    for name, board, player in positions(args.sgf_dir):
        if len(board) not in solvers:
            solvers[len(board)] = ext.GeniusPastimeSolver(len(board))
            solvers[len(board)].node_budget = args.nodes
        solver = solvers[len(board)]
        start = time.perf_counter()
        solver.set_board(board, player)
        result = (solver.solve(player, args.budget_ms) if args.max_plies is None else
                  solver.solve_bounded(player, args.max_plies, args.budget_ms))
        total_nodes += solver.telemetry.total_nodes
        for name_ in ("window_cut_prunes", "horizon_prunes", "quiet_orbit_prunes", "potential_prunes",
                      "component_prunes", "pairing_prunes", "exact_pairing_prunes", "semantic_cache_hits",
                      "weighted_defense_prunes", "incidence_cache_hits", "rank_three_prunes", "rank_three_gains_pruned",
                      "dominated_defenses", "short_proof_defenses", "rank_four_gains_pruned", "three_goal_cache_hits", "rank_five_gains_pruned",
                      "goal_search_nodes", "four_goal_cache_hits", "goal_search_holds", "goal_component_splits", "goal_support_skips"):
            prunes[name_] += getattr(solver.telemetry, name_, 0)
        elapsed = (time.perf_counter() - start) * 1000
        if args.check_pv:
            check_pv(board, player, result)
        durations.append(elapsed)
        counts[result.status.name] += 1
        print(name.stem, result.status.name, result.depth, result.best_move, f"{elapsed:.3f}ms")
    if not durations:
        parser.error("no SGF files")
    p95 = sorted(durations)[int(0.95 * (len(durations) - 1))]
    print(f"{dict(counts)}  median={statistics.median(durations):.3f}ms p95={p95:.3f}ms "
          f"total={sum(durations):.3f}ms nodes={total_nodes:,} prunes={dict(prunes)}")


if __name__ == "__main__":
    main()
