"""Classify audited choices against independent bounded win certificates."""

import argparse
from collections import Counter
import csv
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.audit_proofs import verify
from benchmarks.match_151 import load_positions
from engine.gomoku_cpp import genius_tss_ext as tss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("moves", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit-ms", type=float, default=100)
    args = parser.parse_args()
    boards = {case.id: case for case in load_positions(args.fixtures)}
    with args.moves.open() as stream:
        rows = list(csv.DictReader(stream))
    if {int(row["id"]) for row in rows} != boards.keys() or len(rows) != len(boards):
        parser.error("move audit must contain exactly one row per fixture")
    solved, count = tss.GeniusPastimeSolver(15), Counter()
    solved.node_budget = 100_000
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        output = csv.writer(stream)
        output.writerow(("id", "move", "comparison", "proof_upper_ply", "shorter_horizon_checked"))
        for row in rows:
            identifier, move = int(row["id"]), int(row["move"])
            board = np.array(boards[identifier].board, dtype=np.int32).reshape(15, 15)
            evidence = row["selected_result"]
            verdict, upper, shorter = "unresolved", None, None
            if evidence in ("opponent_certified_win", "opponent_wins_now"):
                verdict = "opponent_refutation"
            elif evidence == "wins_now":
                verdict, upper, shorter = "verified_shortest_win", 1, 0
            elif evidence in ("reference_move", "verified_opponent_loss", "verified_all_replies", "verified_double_five"):
                verdict = "verified_win_length_unknown"
                # Establish a lower bound only after binding a checked proof
                # to the move actually output by the graph.
                proposed = int(row["reference_depth"])
                horizon = 3 if evidence == "verified_double_five" else proposed
                if horizon > 0:
                    solved.set_board(board, 1)
                    result = solved.solve_bounded(1, horizon, args.limit_ms)
                    if result.status == tss.TSS_WIN and result.best_move == move:
                        if verify(board, 1, move, result.depth, result.get_proof_dict(15)):
                            upper = result.depth
                            shorter = upper - 2 if upper > 1 else 0
                            if shorter == 0:
                                verdict = "verified_shortest_win"
                            else:
                                solved.set_board(board, 1)
                                earlier = solved.solve_bounded(1, shorter, args.limit_ms)
                                if earlier.status == tss.TSS_NONE and solved.telemetry.exhaustive_plies >= shorter:
                                    verdict = "verified_shortest_win"
                                elif earlier.status == tss.TSS_WIN:
                                    verdict = "verified_win_faster_proof_exists"
                                else:
                                    shorter = None
            output.writerow((identifier, move, verdict, upper, shorter))
            count[verdict] += 1
    print(dict(count))


if __name__ == "__main__":
    main()
