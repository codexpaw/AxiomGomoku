import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
import sys
import time

import numpy as np
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from benchmarks.match_151 import five, load_positions
from engine.gomoku_cpp import FastBoard, FastMCGSEngine, genius_tss_ext
from engine.gomoku_board import GomokuBoard

N = 15
CELLS = N * N
GAMMA = 1.0
WIN, DRAW, LOSS, UNKNOWN = 1, 0, -1, 2


def fast_board(grid, player, history=()):
    board = FastBoard(N)
    board.set_board(grid, player, list(history))
    return board


def wins_in_one(grid, player):
    cells = grid.ravel().tolist()
    return {int(m) for m in np.flatnonzero(grid.ravel() == 0) if five(cells, int(m), player)}


def variants(grid):
    for k in range(4):
        rotated = np.rot90(grid, k)
        yield np.ascontiguousarray(rotated)
        yield np.ascontiguousarray(np.fliplr(rotated))


class FixedEvaluator:
    axis = torch.arange(N, dtype=torch.float32) - (N - 1) / 2
    field = torch.exp(-0.035 * (axis[:, None].square() + axis[None, :].square()))
    probe = (torch.arange(CELLS, dtype=torch.float32).reshape(N, N) % 13) / 13

    def __init__(self, tactical=False):
        self.channels = 21 if tactical else 10
        self.calls = 0
        self.max_batch = 0
        self.validation_errors = set()

    def __call__(self, features, mask):
        count = len(features)
        self.calls += 1
        self.max_batch = max(self.max_batch, count)
        if features.shape != (count, self.channels, N, N) or tuple(mask.shape) != (count, CELLS):
            self.validation_errors.add("callback_shape")
        legal = (features[:, 7] > 0.5).flatten(1)
        if bool((mask & ~legal).any()):
            self.validation_errors.add("callback_illegal_mask")
        if self.channels == 21 and not torch.equal(mask, legal):
            self.validation_errors.add("tactical_callback_mask_restricted")
        vals = ((features[:, 0] - features[:, 1]) * self.probe).sum((1, 2)) * 0.021
        vals += (features[:, 6, 0, 0] * 2 - 1) * 0.13
        policy = self.field.flatten().expand(count, -1).contiguous()
        return policy, vals.clamp(-0.8, 0.8).contiguous()


def run_search(mode, board, grid, deep, fast):
    engine = FastMCGSEngine(discount_gamma=GAMMA)
    evaluator = FixedEvaluator(mode == "killer_native")
    if mode == "main_puct":
        output = engine.search(board, deep, 1.0, False, 0.3, 0.25, N, evaluator, -1, 0.05, 16)
    elif mode == "main_gumbel":
        output = engine.search_gumbel(board, fast, min(16, max(2, fast // 3)), N, evaluator, 50.0, 0.1, 0.05, 16)
    else:
        legal = (grid.ravel() == 0).astype(np.uint8)
        prior = FixedEvaluator.field.numpy().ravel().copy()
        output = engine.search_subspace(board, deep, 1.0, legal, prior, 16, evaluator, 0.27)
    return engine, evaluator, output


def check_result(grid, output, engine, evaluator, own, opp, tss):
    probs, value, move = output[:3]
    probs = np.asarray(probs)
    stats = engine.stats()
    proof = engine.root_proof()
    errors = set(evaluator.validation_errors)
    if probs.shape != (CELLS,) or not np.isfinite(probs).all() or min(probs) < -1e-7:
        errors.add("invalid_distribution")
    if not (0 <= move < CELLS) or grid.ravel()[move] != 0:
        errors.add("illegal_move")
    elif probs[move] <= 0:
        errors.add("chosen_move_has_no_policy")
    if not math.isclose(float(probs.sum()), 1, abs_tol=2e-5):
        errors.add("distribution_not_normalized")
    if bool((probs[grid.ravel() != 0] > 1e-7).any()):
        errors.add("positive_policy_at_occupied")
    if not math.isfinite(value) or abs(value) > 1.00001 or abs(value - stats["root_value"]) > 2e-5:
        errors.add("invalid_or_inconsistent_value")
    if stats["in_flight"] != 0 or evaluator.max_batch > 16:
        errors.add("batch_accounting")
    visits = stats["edge_visits"]
    if sum(visits) + 1 != stats["root_visits"] or len(set(stats["moves"])) != len(visits):
        errors.add("root_visit_accounting")
    if any(grid.ravel()[m] != 0 for m in stats["moves"]):
        errors.add("illegal_root_edge")
    if stats["priors"] and not math.isclose(sum(stats["priors"]), 1, abs_tol=2e-5):
        errors.add("invalid_priors")
    predicted = (stats["root_evaluation"] + sum(n * q * GAMMA for n, q in zip(visits, stats["values"]))) / max(1, stats["root_visits"])
    if proof == UNKNOWN and not math.isclose(value, predicted, abs_tol=3e-5):
        errors.add("invalid_dag_backup")
    if proof != UNKNOWN and value != proof:
        errors.add("proof_value_mismatch")
    if own and (move not in own or proof != WIN):
        errors.add("missed_immediate_win")
    if not own and len(opp) == 1 and move not in opp:
        errors.add("missed_forced_block")
    if not own and len(opp) >= 2 and (proof != LOSS or stats["end_in_ply"] != 2):
        errors.add("missed_double_immediate_loss")
    if (tss == "TSS_WIN" and proof in (LOSS, DRAW)) or (tss == "TSS_LOSS" and proof in (WIN, DRAW)):
        errors.add("conflicts_with_full_tss")
    player = 1
    replay = grid.ravel().tolist()
    for index, point in enumerate(stats["pv"]):
        if point < 0 or point >= CELLS or replay[point]:
            errors.add("illegal_pv")
            break
        replay[point] = player
        if five(replay, point, player):
            if index != len(stats["pv"]) - 1 or (proof == WIN and player != 1) or (proof == LOSS and player != -1):
                errors.add("pv_continues_after_terminal_or_bad_result")
            break
        player = -player
    return stats, proof, errors


def inspect_reuse(engine, output, grid, history, deep):
    action, child_id = output[2:4]
    after = grid.copy()
    after.flat[action] = 1
    if five(after.ravel().tolist(), action, 1):
        return "terminal"
    board = fast_board(after, -1, [*history, action])
    evaluator = FixedEvaluator()
    result = engine.search(board, min(64, deep), 1.0, False, 0.3, 0.25, N, evaluator, child_id, .05, 16)
    stats = engine.stats()
    if result[2] < 0 or after.ravel()[result[2]] != 0 or stats["in_flight"] != 0:
        return "failed"
    if not math.isclose(float(np.asarray(result[0]).sum()), 1.0, abs_tol=2e-5):
        return "failed"
    return "tested_with_child" if child_id >= 0 else "tested_without_child"


def main():
    p = argparse.ArgumentParser(description="Audit the three native MCGS paths on 151 positions.")
    p.add_argument("fixtures", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--deep", type=int, default=1400)
    p.add_argument("--fast", type=int, default=20)
    p.add_argument("--case", type=int)
    args = p.parse_args()

    torch.set_num_threads(1)
    cases = load_positions(args.fixtures)
    if args.case:
        cases = (cases[args.case - 1],)
    ref = genius_tss_ext.GeniusPastimeSolver(N)
    ref.node_budget = 200_000
    fields = ("case", "mode", "move", "value", "proof", "depth", "own_fives", "opponent_fives", "tss", "tss_move", "visits", "transpositions", "eval_calls", "seconds", "reuse", "errors")
    summary = Counter()
    failed_cases = 0
    started = time.monotonic()
    with args.output.open("w", encoding="utf-8", newline="") as result_file:
        writer = csv.DictWriter(result_file, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            grid = np.asarray(case.board, dtype=np.int8).reshape(N, N)
            history = [point for _, point in case.history]
            board = fast_board(grid, 1, history)
            own, opp = wins_in_one(grid, 1), wins_in_one(grid, -1)
            hashes = {fast_board(item, 1).canonical_hash() for item in variants(grid)}
            root_hash_error = len(hashes) != 1 or board.canonical_hash() not in hashes
            ref.set_board(grid.astype(np.int32), 1)
            exact = ref.solve(1, 100.0)
            tss = exact.status.name
            for mode in ("main_puct", "main_gumbel", "killer_native"):
                then = time.monotonic()
                engine, evaluator, outcome = run_search(mode, board, grid, args.deep, args.fast)
                stats, proof, errors = check_result(grid, outcome, engine, evaluator, own, opp, tss)
                if root_hash_error:
                    errors.add("d4_hash_or_history")
                reuse = ""
                if mode == "main_puct" and not errors:
                    rotated = np.ascontiguousarray(np.rot90(grid))
                    _, _, transformed = run_search(mode, fast_board(rotated, 1), rotated, args.deep, args.fast)
                    if abs(outcome[1] - transformed[1]) > 2e-5:
                        errors.add("rotation_value_mismatch")
                    if sum(np.array_equal(grid, g) for g in variants(grid)) == 1:
                        expected = np.rot90(np.asarray(outcome[0]).reshape(N, N))
                        if not np.allclose(expected, np.asarray(transformed[0]).reshape(N, N), atol=2e-5, rtol=0):
                            errors.add("rotation_policy_mismatch")
                    reuse = inspect_reuse(engine, outcome, grid, history, args.deep)
                    if reuse == "failed":
                        errors.add("advance_root_failure")
                pairs = dict(case=case.id, mode=mode, move=outcome[2], value=round(outcome[1], 7), proof=proof,
                             depth=stats["end_in_ply"], own_fives=len(own), opponent_fives=len(opp), tss=tss,
                             tss_move=exact.best_move, visits=stats["root_visits"], transpositions=stats["transpositions"],
                             eval_calls=evaluator.calls, seconds=round(time.monotonic()-then, 4), reuse=reuse,
                             errors=";".join(sorted(errors)))
                writer.writerow(pairs)
                summary[f"{mode}.cases"] += 1
                summary[f"{mode}.proof{proof}"] += 1
                summary[f"{mode}.tt_hits"] += stats["transpositions"]
                for error in errors:
                    summary[f"{mode}.{error}"] += 1
                if errors:
                    failed_cases += 1
                    print(case.id, mode, sorted(errors), flush=True)
            result_file.flush()
            if case.id % 15 == 0:
                print(f"{case.id}/151 in {time.monotonic()-started:.1f}s", flush=True)
    print(json.dumps(summary, sort_keys=True), flush=True)
    return int(failed_cases > 0)


if __name__ == "__main__":
    raise SystemExit(main())
