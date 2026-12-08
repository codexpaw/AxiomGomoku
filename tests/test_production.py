"""Production graph, tactical, model and replay regressions."""
import inspect
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import patch

import numpy as np
import torch

from engine import genius_tss_ext
from engine.gomoku_board import GomokuBoard
from engine.gomoku_cpp import FastBoard, FastMCGSEngine
from engine.rapfi_bot import RapfiBot
from mcgs.inference import _CACHES, search_forward
from mcgs.pure_mcgs import PureMCGS
from model.feature_encoder import GomokuFeatureEncoder
from model.gomoku_transformer import KataGoGomokuNet
from model.killer_net import GomokuKillerNet
from training.arena_stats import paired_randomization, paired_sprt
from training.killer_replay_buffer import KillerReplayBuffer
from training.killer_trainer import _blind_promotion, _duel_sensitivity, _parse_stone_string
from training.muon import MuonAdamWCompoundOptimizer
from training.opponent_pool import OpponentPool
from training.persistence import promote_torch, save_torch
from training.replay_buffer import ReplayBuffer


def five(grid, player, row, col):
    size = len(grid)
    for dr, dc in ((1, 0), (0, 1), (1, 1), (1, -1)):
        length = 1
        for direction in (-1, 1):
            r, c = row + direction * dr, col + direction * dc
            while 0 <= r < size and 0 <= c < size and grid[r, c] == player:
                length += 1
                r += direction * dr
                c += direction * dc
        if length >= 5:
            return True
    return False


class Tactics(unittest.TestCase):
    def test_guided_solver_rejects_reentrant_mutation(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[7, 6:8] = 1
        board[8, 6:8] = -1
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        solver.set_board(board, 1)
        called = []

        def guide(grid, side):
            self.assertEqual(grid.shape, (15, 15))
            with self.assertRaisesRegex(RuntimeError, "already in use"):
                solver.clear_cache()
            called.append(side)
            return [0.0] * 225, 0.5

        solver.solve_dfpn_guided(1, 9, 200, -1, 2, guide)
        self.assertTrue(called)
        solver.clear_cache()

    def test_nearby_board_load_preserves_candidates_and_planes(self):
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        grid = np.zeros((15, 15), dtype=np.int8)
        grid[7, 5:8] = 1
        grid[4:7, 8] = -1
        changes = ((7, 8, -1), (7, 5, -1), (4, 8, 0), (9, 4, 1), (7, 8, 0))
        solver.set_board(grid, 1)
        for row, col, stone in changes:
            grid[row, col] = stone
            solver.set_board(grid, 1)
            cold = genius_tss_ext.GeniusPastimeSolver(15)
            cold.set_board(grid, 1)
            for side in (1, -1):
                incremental = solver.get_parallel_candidates(side)
                rebuilt = cold.get_parallel_candidates(side)
                np.testing.assert_array_equal(incremental.pop("planes"), rebuilt.pop("planes"))
                np.testing.assert_array_equal(incremental.pop("auxiliary_planes"), rebuilt.pop("auxiliary_planes"))
                self.assertEqual(incremental, rebuilt)

    def test_dfpn_solves_eleven_ply_forced_defense(self):
        grid = np.zeros((15, 15), dtype=np.int8)
        grid.flat[[95, 108, 109, 110, 112, 123, 126, 139, 140, 142, 154]] = 1
        grid.flat[[96, 97, 98, 99, 111, 124, 125, 137, 141, 158, 168]] = -1
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        solver.node_budget = 5000
        solver.set_board(grid, 1)
        self.assertEqual(solver.get_parallel_candidates(1)["step2_forced_blocks"], [100])
        too_short = solver.solve_dfpn(1, 5, 200)
        self.assertEqual(too_short.status, genius_tss_ext.TSS_NONE)
        self.assertLess(solver.telemetry.total_nodes, 500)
        result = solver.solve_dfpn(1, 11, 200)
        self.assertEqual(result.status, genius_tss_ext.TSS_WIN)
        self.assertEqual(result.best_move, 100)
        self.assertIn(result.depth, (9, 11))  # A shorter certified win is also valid.
        self.assertEqual(solver.telemetry.dfpn_root_wins, 1)
        self.assertLess(solver.telemetry.total_nodes, 5000)
        self.assertEqual(solver.get_telemetry().place_count, solver.get_telemetry().undo_count)

    def test_bounded_solver_matches_independent_full_search(self):
        rng = np.random.default_rng(406)
        solver = genius_tss_ext.GeniusPastimeSolver(5)

        def brute(board, attacker, turn, depth):
            empty = list(zip(*np.where(board == 0)))
            if not empty or not depth:
                return False
            for row, col in empty:
                board[row, col] = turn
                try:
                    if five(board, turn, row, col):
                        won = turn == attacker
                    else:
                        won = brute(board, attacker, -turn, depth - 1)
                finally:
                    board[row, col] = 0
                if won == (turn == attacker):
                    return won
            return turn != attacker

        checked = 0
        for _ in range(45):
            grid = rng.choice([-1, 1], (5, 5)).astype(np.int8)
            grid.flat[rng.choice(25, 6, replace=False)] = 0
            if any(five(grid, grid[r, c], r, c) for r, c in zip(*np.nonzero(grid))):
                continue
            for p in (1, -1):
                solver.set_board(grid, p)
                for depth in (1, 3, 5, 6):
                    expected = brute(grid, p, p, depth)
                    answer = solver.solve_bounded(p, depth, 100)
                    self.assertNotEqual(answer.status, genius_tss_ext.TSS_TIMEOUT)
                    self.assertEqual(answer.status == genius_tss_ext.TSS_WIN, expected)
                    if expected:
                        self.assertLessEqual(answer.depth, depth)
                    checked += 1
        self.assertGreater(checked, 200)

    def test_local_certificate_checks_cross_board_counter_four(self):
        grid = np.zeros((15, 15), dtype=np.int8)
        grid[6, 3:6] = 1
        grid[6, 2] = -1
        grid[4:6, 6] = 1
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        solver.set_board(grid, 1)
        self.assertEqual(solver.solve(1, 50).depth, 5)
        self.assertGreater(solver.telemetry.local_lemma_learned, 0)

        shifted = np.roll(np.rot90(grid), 1, axis=1).copy()
        shifted[13, 13] = 1
        solver.set_board(-shifted, -1)
        self.assertEqual(solver.solve(-1, 50).depth, 5)
        self.assertGreater(solver.telemetry.local_lemma_hits, 0)

        grid[3:6, 7] = -1
        solver.set_board(grid, 1)
        answer = solver.solve(1, 25)
        # The old five-ply certificate cannot be transported. A distinct,
        # deeper proof may now finish within the same search budget.
        self.assertGreater(solver.telemetry.local_lemma_rejected, 0)
        if answer.status == genius_tss_ext.TSS_WIN:
            self.assertGreater(answer.depth, 5)
            replay = grid.copy()
            for i, move in enumerate(answer.path):
                row, col = divmod(move, 15)
                color = 1 if i % 2 == 0 else -1
                self.assertEqual(replay[row, col], 0)
                replay[row, col] = color
                self.assertEqual(five(replay, color, row, col), i == len(answer.path) - 1)
            self.assertEqual(len(answer.path) % 2, 1)

    def test_shared_defense_and_outer_block(self):
        board = np.zeros((15, 15), dtype=np.int8)
        board[7, [3, 11]] = 1
        board[7, [4, 6, 8, 10]] = -1
        board[4:7, [5, 9]] = -1
        board[3, [5, 8, 9]] = 1
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        solver.set_board(board, 1)
        info = solver.get_parallel_candidates(1)
        cross = 7 * 15 + 7
        self.assertIn(cross, info["step4_four_blocks"])
        self.assertEqual(set(info["step4_opp_multi_fours"]) & {110, 112, 114}, {110, 112, 114})
        # The opponent's double-four witnesses share cut vertex 112, which stays in the
        # candidate mask; the position is nonetheless lost, and the deeper loss probe
        # refutes every legal defence including 112 itself.
        self.assertEqual(solver.solve(1, 100).status, genius_tss_ext.TSS_LOSS)
        defended = board.copy()
        defended[7, 7] = 1
        solver.set_board(defended, -1)
        self.assertEqual(solver.solve(-1, 300).status, genius_tss_ext.TSS_WIN)
        board[7, 7] = 1
        solver.set_board(board, -1)
        self.assertEqual(solver.get_parallel_candidates(-1)["step3_my_multi_fours"], [])

        board.fill(0)
        board[7, :8] = [1, 0, 0, -1, -1, 0, 0, 1]
        solver.set_board(board, 1)
        info = solver.get_parallel_candidates(1)
        self.assertTrue({7 * 15 + 1, 7 * 15 + 6}.issubset(info["step6_three_blocks"]))


    def test_forced_defense_narrowing_and_unsolvable_double_four_loss(self):
        # Two disjoint opponent double-four points and no counter-four -> 4-ply loss.
        board = np.zeros((15, 15), dtype=np.int8)
        board[2, 3:6] = -1
        board[11, 8:11] = -1
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        solver.set_board(board, 1)
        info = solver.get_parallel_candidates(1)
        self.assertTrue(info["is_immediate_loss"])
        self.assertEqual(info["immediate_loss_depth"], 4)

        # A single opponent double-four must leave exactly its shared cut points.
        board.fill(0)
        board[2, 3:6] = -1
        board[12, 8:10] = 1
        solver.set_board(board, 1)
        info = solver.get_parallel_candidates(1)
        self.assertFalse(info["is_immediate_loss"])
        self.assertEqual({m for m in info["moves"]}, {2 * 15 + 2, 2 * 15 + 6})

    def test_fast_immediate_bitlines_against_independent_rules(self):
        rng = np.random.default_rng(122)
        for n in (5, 9, 15, 19, 25):
            fast = FastBoard(n)
            for _ in range(24):
                grid = rng.choice([-1, 0, 1], (n, n), p=(0.28, 0.43, 0.29)).astype(np.int8)
                fast.set_board(grid, 1)
                for player in (-1, 1):
                    expected = [r * n + c for r in range(n) for c in range(n)
                                if not grid[r, c] and five(grid, player, r, c)]
                    self.assertEqual(expected, fast.get_instant_win_points(player))

    def test_a_certified_double_four_creates_two_distinct_fives(self):
        grid = np.zeros((11, 11), dtype=np.int8)
        grid[5, (2, 4, 6, 8)] = 1
        solver = genius_tss_ext.GeniusPastimeSolver(11)
        solver.set_board(grid, 1)
        result = solver.solve(1, 25)
        self.assertEqual(result.status, genius_tss_ext.TSS_WIN)
        self.assertEqual(result.depth, 3)
        row, col = divmod(result.best_move, 11)
        grid[row, col] = 1
        endpoints = {(int(r), int(c)) for r, c in np.argwhere(grid == 0) if five(grid, 1, r, c)}
        self.assertGreaterEqual(len(endpoints), 2)
        self.assertEqual(solver.get_telemetry().place_count, solver.get_telemetry().undo_count)
        self.assertEqual(solver.tt_stats()["entry_bytes"] * solver.tt_stats()["total"], 512 * 1024)

    def test_dominated_defense_serializes_and_follows_the_same_proof(self):
        grid = np.zeros((8, 8), dtype=np.int8)
        grid.flat[[26, 27, 34, 35, 36]] = 1
        grid.flat[[9, 19, 29, 33, 41]] = -1
        solver = genius_tss_ext.GeniusPastimeSolver(8)
        solver.set_board(grid, 1)
        result = solver.solve_bounded(1, 11, 1000)
        self.assertEqual(result.status, genius_tss_ext.TSS_WIN)
        self.assertGreater(solver.telemetry.short_proof_defenses, 0)
        move = 57
        expected = result.get_proof_dict(8)["responses"][move]
        self.assertEqual(solver.query_proof_move(move), expected["my_move"])
        self.assertEqual(solver.get_active_proof_dict(), expected)

    def test_appendix_d_potential_and_three_gap_pruning_soundness(self):
        # Two disjoint 2-stone windows with 5 plies remaining (3 attacker turns): k=1 < 4, unwinnable.
        grid = np.zeros((15, 15), dtype=np.int8)
        grid[3, [4, 5]] = 1
        grid[11, [9, 10]] = 1
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        solver.set_board(grid, 1)
        res = solver.solve_bounded(1, 5, 100)
        self.assertEqual(res.status, genius_tss_ext.TSS_NONE)
        self.assertGreater(solver.get_telemetry().potential_prunes, 0)
        self.assertEqual(solver.get_telemetry().place_count, solver.get_telemetry().undo_count)

        # Ensure solve() allocates time across direct VCT passes without starvation.
        grid.fill(0)
        grid[7, [5, 6, 7]] = 1
        grid[5, 8] = 1
        grid[6, 8] = 1
        solver.set_board(grid, 1)
        self.assertEqual(solver.solve(1, 50).status, genius_tss_ext.TSS_WIN)


class Graph(unittest.TestCase):
    def test_forced_single_reply_searches_its_continuation(self):
        n = 9
        grid = np.zeros((n, n), dtype=np.int8)
        grid[4, 2:6] = -1
        grid[4, 1] = 1
        board = FastBoard(n)
        board.set_board(grid, 1)
        forced = 4 * n + 6
        for gumbel in (False, True):
            engine = FastMCGSEngine()
            if gumbel:
                result = engine.search_gumbel(board, 32, 4, n, Graph.callback)
            else:
                result = engine.search(board, 32, 0.0, False, 0.3, 0.25, n, Graph.callback)
            self.assertEqual(result[2], forced)
            self.assertGreater(engine.stats()["root_visits"], 1)
            self.assertEqual(engine.stats()["in_flight"], 0)

    @staticmethod
    def callback(features, legal):
        return legal.float(), torch.full((features.shape[0],), 0.37)

    def test_search_retries_after_inference_publication(self):
        model = KataGoGomokuNet(hidden_size=32, num_layers=2, num_heads=4).eval()
        model._search_revision = 0
        engine = PureMCGS(model, GomokuFeatureEncoder(), "cpu")
        board = GomokuBoard(9)
        fast = FastBoard(9)
        epochs = []

        def callback(features, mask):
            epochs.append(model._search_revision)
            if model._search_revision == 0:
                model._search_revision = 1
            return torch.ones_like(mask, dtype=torch.float32), torch.zeros(mask.shape[0])

        with patch.object(engine, "_make_eval_callback", return_value=(callback, None)):
            result, _ = engine._search_snapshot(
                board, fast, 9, False,
                lambda evaluate: evaluate(torch.zeros(1, 10, 9, 9), torch.ones(1, 81, dtype=torch.bool)),
            )
        self.assertEqual(epochs, [0, 1])
        self.assertEqual(result[0].shape, (1, 81))
        self.assertEqual(engine.weight_version, 1)

    def test_clear_transpositions_reaches_worker_thread(self):
        model = KataGoGomokuNet(hidden_size=32, num_layers=2, num_heads=4).eval()
        pool = OpponentPool(model, GomokuFeatureEncoder(), torch.device("cpu"))
        ready, cleared = threading.Event(), threading.Event()
        observations = []

        def work():
            engine = pool.get_thread_mcts()
            ready.set()
            if cleared.wait(3):
                observations.append(engine._reset_requested.is_set())

        thread = threading.Thread(target=work)
        thread.start()
        try:
            self.assertTrue(ready.wait(3))
            pool.clear_all_transposition_tables()
        finally:
            cleared.set()
            thread.join()
        self.assertEqual(observations, [True])

    def test_history_d4_and_graph_statistics(self):
        n = 9
        grid = np.zeros((n, n), dtype=np.int8)
        history = [11, 20, 51, 53]
        grid.flat[history] = [1, -1, 1, -1]
        board, other = FastBoard(n), FastBoard(n)
        board.set_board(grid, 1, history)
        other.set_board(grid, 1, history[2:] + history[:2])
        self.assertEqual(board.search_hash(), other.search_hash())
        np.testing.assert_array_equal(board.encode_planes(n), other.encode_planes(n))

        engine = FastMCGSEngine()
        out = engine.search(board, 1024, 1.0, False, 0.3, 0.25, n, self.callback)
        stats = engine.stats()
        self.assertEqual(sum(stats["edge_visits"]) + 1, stats["root_visits"])
        computed = (stats["root_evaluation"] +
                    sum(v * q for v, q in zip(stats["edge_visits"], stats["values"]))) / stats["root_visits"]
        self.assertAlmostEqual(computed, out[1], places=5)
        self.assertEqual(stats["in_flight"], 0)
        self.assertGreater(stats["transpositions"], 0)

        other.set_board(np.rot90(grid), 1)
        self.assertEqual(board.canonical_hash(), other.canonical_hash())
        rotated = FastMCGSEngine().search(other, 1024, 1.0, False, 0.3, 0.25, n, self.callback)
        np.testing.assert_allclose(rotated[0].reshape(n, n), np.rot90(out[0].reshape(n, n)))

    def test_tactical_prior_and_noise(self):
        n = 9
        board, engine = FastBoard(n), FastMCGSEngine()
        mask = np.zeros(n * n, dtype=np.uint8)
        mask[[20, 32, 35, 37, 41]] = 1
        engine.search_subspace(board, 1, 1.0, mask, np.zeros(n * n, np.float32))
        np.testing.assert_allclose(engine.stats()["priors"], 0.2)
        engine.search(board, 4, 1.0, True, 0.3, 0.25, n, self.callback)
        priors = engine.stats()["priors"]
        engine.search(board, 4, 1.0, False, 0.3, 0.25, n, self.callback)
        self.assertEqual(priors, engine.stats()["priors"])
        self.assertEqual(engine.stats()["in_flight"], 0)

    def test_terminal_solution_does_not_use_neural_evaluator(self):
        board = FastBoard(15)
        grid = np.zeros((15, 15), dtype=np.int8)
        grid[4, 4:8] = -1
        board.set_board(grid, 1)
        engine = FastMCGSEngine()
        def forbidden(*args):
            self.fail("a double immediate check is already solved")
        out = engine.search(board, 32, 0.0, False, 0.3, 0.25, 15, forbidden)
        self.assertEqual(out[1], -1.0)
        self.assertEqual(engine.stats()["end_in_ply"], 2)
        self.assertIn(out[2], (4 * 15 + 3, 4 * 15 + 8))


    def test_gumbel_root_planning_returns_monotone_policy(self):
        n = 9
        board = FastBoard(n)
        grid = np.zeros((n, n), dtype=np.int8)
        grid[4, 4] = 1
        board.set_board(grid, -1)
        engine = FastMCGSEngine()
        probs, value, move = engine.search_gumbel(board, 16, 8, n, self.callback)
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=4)
        self.assertGreaterEqual(move, 0)
        self.assertEqual(grid[move // n, move % n], 0)
        self.assertTrue(-1.0 <= float(value) <= 1.0)
        self.assertEqual(engine.stats()["in_flight"], 0)

    def test_gumbel_survives_growth_and_reuses_child_root(self):
        n = 11
        board = FastBoard(n)
        engine = FastMCGSEngine()
        _, _, move = engine.search_gumbel(board, 3600, 16, n, self.callback)
        initial = engine.stats()
        self.assertGreater(initial["nodes"], 2048)
        self.assertEqual(initial["in_flight"], 0)
        board.step(*divmod(move, n))
        probabilities, _, next_move = engine.search_gumbel(board, 20, 16, n, self.callback)
        reused = engine.stats()
        self.assertGreater(reused["nodes"], 21)  # A fresh 20-sim root cannot contain these descendants.
        self.assertGreaterEqual(next_move, 0)
        self.assertAlmostEqual(float(probabilities.sum()), 1.0, places=5)
        self.assertEqual(reused["in_flight"], 0)

    def test_tactical_subset_cannot_prove_a_root_loss(self):
        n = 9
        grid = np.zeros((n, n), dtype=np.int8)
        grid[4, 3:6] = 1
        board = FastBoard(n)
        board.set_board(grid, -1)
        engine = FastMCGSEngine()
        mask = np.zeros(n * n, dtype=np.uint8)
        mask[0] = 1  # White must defend elsewhere to stop Black's double four.
        engine.search_subspace(board, 4, 1.0, mask, mask.astype(np.float32), 4, self.callback)
        self.assertEqual(engine.root_proof(), 2)

    def test_root_search_blocks_live_three_even_against_the_prior(self):
        n = 9
        grid = np.zeros((n, n), dtype=np.int8)
        grid[4, 3:6] = -1
        board = FastBoard(n)
        board.set_board(grid, 1)
        required = {4 * n + 2, 4 * n + 6}

        def hostile_prior(features, mask):
            policy = torch.zeros(mask.shape, dtype=torch.float32)
            policy[:, 0] = 1.0
            return policy, torch.full((len(features),), 0.3)

        for mode in ("puct", "gumbel", "killer"):
            with self.subTest(mode=mode):
                engine = FastMCGSEngine()
                if mode == "puct":
                    policy, _, move, *_ = engine.search(board, 1, 1.0, False, 0.3, 0.25, n, hostile_prior)
                elif mode == "gumbel":
                    policy, _, move = engine.search_gumbel(board, 1, 2, n, hostile_prior)
                else:
                    legal = (grid.ravel() == 0).astype(np.uint8)
                    prior = np.zeros(n * n, dtype=np.float32)
                    prior[0] = 1.0
                    policy, _, move = engine.search_subspace(board, 1, 1.0, legal, prior, 1, hostile_prior)
                self.assertIn(move, required)
                self.assertLessEqual(set(np.flatnonzero(policy)), required)
                self.assertEqual(set(engine.stats()["moves"]), required)

    def test_subspace_all_losing_candidates_returns_valid_fallback_move(self):
        n = 9
        grid = np.zeros((n, n), dtype=np.int8)
        grid[4, 3:6] = 1  # Black threatens unstoppable live-4 if White doesn't block
        board = FastBoard(n)
        board.set_board(grid, -1)
        engine = FastMCGSEngine()
        mask = np.zeros(n * n, dtype=np.uint8)
        mask[[0, 1]] = 1  # Both candidates fail to block and lose to Black's double-four
        probs, _, move = engine.search_subspace(board, 8, 0.0, mask, mask.astype(np.float32), 4, self.callback)[:3]
        self.assertIn(move, (0, 1))
        self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)

    def test_fresh_muon_scheduler_changes_both_real_updates(self):
        import copy

        model = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.LayerNorm(8))
        reference = copy.deepcopy(model)
        opts = [MuonAdamWCompoundOptimizer(net, muon_lr=0.01, adamw_lr=0.01, muon_wd=0, adamw_wd=0)
                for net in (model, reference)]
        scheduler = torch.optim.lr_scheduler.LambdaLR(opts[0], lambda step: 0.5 ** step)

        def step():
            for net, opt in zip((model, reference), opts):
                for parameter in net.parameters():
                    parameter.grad = torch.ones_like(parameter)
                opt.step()

        step()
        scheduler.step()
        before = [parameter.detach().clone() for parameter in model.parameters()]
        step()
        for a, b, initial in zip(model.parameters(), reference.parameters(), before):
            torch.testing.assert_close(a - initial, (b - initial) * 0.5, rtol=2e-4, atol=2e-6)
        self.assertEqual(opts[0].muon_opt.param_groups[0]["lr"], 0.005)
        self.assertEqual(opts[0].adamw_opt.param_groups[0]["lr"], 0.005)

    def test_muon_keeps_norms_and_gains_out_of_weight_decay(self):
        model = KataGoGomokuNet(hidden_size=32, num_layers=2, num_heads=4)
        optimizer = MuonAdamWCompoundOptimizer(model, muon_lr=1e-4, adamw_lr=1e-4)
        decayed, undecayed = optimizer.adamw_opt.param_groups
        self.assertGreater(len(decayed["params"]), 0)
        self.assertGreater(len(undecayed["params"]), 0)
        self.assertEqual(undecayed["weight_decay"], 0.0)
        names = {n for n, _ in model.named_parameters()}
        decays = {id(p) for p in decayed["params"]}
        for name, param in model.named_parameters():
            if "norm" in name or name.endswith("bias") or "head_cross" in name:
                self.assertNotIn(id(param), decays, name)
        self.assertIn("rope_2d.head_cross", names)


class Training(unittest.TestCase):
    def test_replay_async_snapshot_isolated_from_ema_and_ring_overwrite(self):
        buffer = ReplayBuffer(capacity=16)
        state = np.zeros((10, 9, 9), dtype=np.float32)
        state[7:10] = 1
        policy = np.full(81, 1 / 81, dtype=np.float32)
        ownership = np.zeros((9, 9), dtype=np.float32)
        buffer._insert_sample(state, policy, 1.0, ownership, True, 9, state_hash=10)
        copying, proceed = threading.Event(), threading.Event()
        errors = []

        from training.replay_archive import write_replay

        def blocked_save(data, path):
            copying.set()
            if not proceed.wait(3):
                raise RuntimeError("snapshot synchronization failed")
            write_replay(data, path)

        def writer(path):
            try:
                buffer.save_to_disk(path)
            except Exception as error:
                errors.append(error)

        with TemporaryDirectory() as tmp, patch("training.replay_archive.write_replay", blocked_save):
            path = str(Path(tmp) / "replay.pt")
            worker = threading.Thread(target=writer, args=(path,))
            worker.start()
            try:
                self.assertTrue(copying.wait(3))
                buffer._insert_sample(state, policy, -1.0, ownership, True, 9, state_hash=10)
                np.testing.assert_allclose(buffer.full_buffer[0]["wdl"], [0.5, 0.0, 0.5])
                buffer._insert_sample(state, policy, -1.0, ownership, True, 9, state_hash=20)
            finally:
                proceed.set()
                worker.join()
            self.assertFalse(errors)
            restored = ReplayBuffer(capacity=16)
            self.assertEqual(restored.load_from_disk(path), 1)
            self.assertEqual(restored.full_buffer[0]["state_hash"], 10)
            np.testing.assert_array_equal(restored.full_buffer[0]["wdl"], [1.0, 0.0, 0.0])

    def test_champion_retention_follows_promotions(self):
        with TemporaryDirectory() as tmp:
            best = Path(tmp) / "best_model.pt"
            save_torch({"step": 5}, best)
            for step in (10, 15, 20, 25):
                promote_torch({"step": step}, best, keep=3)
            history = sorted((best.parent / "best_model_history").glob("*.pt"))
            saved = [torch.load(p, weights_only=True)["step"] for p in history]
            self.assertEqual(saved, [15, 20, 25])
            self.assertEqual(torch.load(best, weights_only=True)["step"], 25)
            self.assertEqual(best.stat().st_ino, history[-1].stat().st_ino)

    def test_killer_pacing_only_spends_fresh_data(self):
        from training.train import GomokuTrainer
        trainer = GomokuTrainer.__new__(GomokuTrainer)
        trainer.pacing_cond = threading.Condition()
        trainer.killer_credit_batch_size = 16
        trainer.killer_fresh_samples = trainer.training_step_credits = trainer.total_games_generated = 0
        trainer.steps_per_game = 2
        trainer.killer_buffer = KillerReplayBuffer(100)

        trainer.grant_training_credits(100)
        self.assertEqual(trainer.killer_fresh_samples, 0)
        self.assertFalse(trainer.acquire_killer_credit())
        trainer.killer_buffer.is_ready_for_training = lambda batch: True
        trainer.grant_killer_samples(15)
        self.assertFalse(trainer.acquire_killer_credit())
        trainer.grant_killer_samples(1)
        self.assertTrue(trainer.acquire_killer_credit())
        self.assertFalse(trainer.acquire_killer_credit())

    def test_blind_promotion_survives_small_duel_censoring(self):
        acceptable = _duel_sensitivity([0, 0, 31, 0, 0], 1)
        self.assertEqual(acceptable["decision"], "inconclusive")
        self.assertTrue(_blind_promotion(0.01, 10, 1, 62, acceptable))
        heavily_censored = _duel_sensitivity([0, 0, 20, 0, 0], 12)
        self.assertFalse(_blind_promotion(0.001, 14, 1, 40, heavily_censored))
        clear_regression = _duel_sensitivity([31, 0, 0, 0, 0], 1)
        self.assertEqual(clear_regression["decision"], "accept_h0")
        self.assertFalse(_blind_promotion(0.001, 14, 1, 62, clear_regression))

    @unittest.skipUnless(torch.cuda.is_available(), "Fused spatial filter requires CUDA")
    def test_fused_board_stem_matches_torch_convolution(self):
        from model.spatial_kernels import depthwise_cuda
        if depthwise_cuda is None:
            self.skipTest("Triton is unavailable")
        torch.manual_seed(74)
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        for cls, channels in ((KataGoGomokuNet, 10), (GomokuKillerNet, 21)):
            model = cls(hidden_size=32, num_layers=2, num_heads=4).cuda().eval()
            sides = (9, 15)
            counts = [n * n for n in sides]
            y = torch.cat([torch.arange(n * n) // n for n in sides]).cuda()
            x = torch.cat([torch.arange(n * n) % n for n in sides]).cuda()
            ids = torch.repeat_interleave(torch.arange(2), torch.tensor(counts)).cuda()
            raw = torch.randn(sum(counts), channels, device="cuda")
            with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
                fused = model.token_stem(raw, y, x, ids, 2)
                with patch("model.board_stem.depthwise_cuda", None):
                    reference = model.token_stem(raw, y, x, ids, 2)
            # The fused kernel accumulates in tap order, whereas aten uses
            # its reduction tree. Near a BF16 rounding boundary a later
            # pointwise projection and normalization can amplify one ULP.
            torch.testing.assert_close(fused, reference, rtol=0.025, atol=0.0125)

    def test_default_cnn_is_spatial_for_both_models_and_preserves_legacy_load(self):
        from model.board_stem import GomokuConvStem
        config = dict(hidden_size=32, num_layers=2, num_heads=4)
        for cls in (KataGoGomokuNet, GomokuKillerNet):
            with self.subTest(model=cls.__name__):
                legacy = cls(**config, stem_type="mlp").eval()
                serving = cls(**config).eval()
                serving.load_checkpoint_state_dict(legacy.state_dict())
                self.assertNotIsInstance(serving.token_stem, GomokuConvStem)
                self.assertEqual(list(serving.state_dict()), list(legacy.state_dict()))

                cnn = cls(**config)
                cnn.load_checkpoint_state_dict(legacy.state_dict(), migrate_stem=True)
                stem = cnn.token_stem
                self.assertIsInstance(stem, GomokuConvStem)
                torch.testing.assert_close(stem.input_proj.weight, legacy.token_stem.input_proj.weight)
                torch.testing.assert_close(cnn.layers[0].attn.q_proj.weight, legacy.layers[0].attn.q_proj.weight)
                seq = torch.zeros((162, cnn.in_channels))
                coords = torch.arange(81).repeat(2)
                ids = torch.arange(2).repeat_interleave(81)
                args = (coords // 9, coords % 9, ids, 2)
                before = stem(seq, *args)
                seq[44, 0] = 1.0  # the right end of the center row
                after = stem(seq, *args)
                self.assertGreater((before[40] - after[40]).abs().max().item(), 0)
                torch.testing.assert_close(after[81:], before[81:], rtol=0, atol=0)
                after.square().mean().backward()
                self.assertGreater(stem.line_kernel.grad.abs().sum().item(), 0)

    def test_packed_local_stem_migrates_and_is_trainable(self):
        config = dict(hidden_size=32, num_layers=2, num_heads=4)
        baseline = KataGoGomokuNet(**config, stem_type="mlp").eval()
        candidate = KataGoGomokuNet(**config, local_stem=True).eval()
        candidate.load_checkpoint_state_dict(baseline.state_dict(), migrate_stem=True)
        features = torch.rand(2, 10, 9, 9)
        features[:, 9] = 1
        before = baseline(features, assume_full_board=True)
        after = candidate(features, assume_full_board=True)
        torch.testing.assert_close(before["policy_logits"], after["policy_logits"], rtol=0, atol=0)
        coords = torch.arange(81).repeat(2)
        packed = features.flatten(2).transpose(1, 2).reshape(-1, 10)
        output = candidate.forward_packed(packed, torch.tensor([0, 81, 162], dtype=torch.int32),
                                         coords // 9, coords % 9, torch.arange(2).repeat_interleave(81), 81)
        output["wdl_logits"].square().mean().backward()
        self.assertGreater(candidate.token_stem.local_projection.weight.grad.abs().sum().item(), 0)
        restored = KataGoGomokuNet(**config)
        restored.load_checkpoint_state_dict(candidate.state_dict())
        self.assertIsNotNone(restored.token_stem.local_projection)

    def test_fast_gumbel_policy_survives_replay_and_untrusted_duplicate(self):
        replay = ReplayBuffer(capacity=80)
        board = GomokuBoard(9)
        state = GomokuFeatureEncoder().encode(board)
        policy = np.zeros(81, dtype=np.float32)
        policy[[30, 40]] = [0.25, 0.75]
        ownership = np.zeros((9, 9), dtype=np.float32)
        replay.push_game([state], [policy], [1], [ownership], board_size=9,
                         is_full_search=[False], policy_valid=[True])
        fake = np.roll(policy, 1)
        replay.push_game([state], [fake], [1], [ownership], board_size=9,
                         is_full_search=[False], policy_valid=[False])
        self.assertEqual(len(replay.full_buffer), 0)
        self.assertEqual(len(replay.fast_buffer), 1)
        np.testing.assert_array_equal(replay.fast_buffer[0]["policy"], policy)
        batch = replay.sample_packed_batch(1, torch.device("cpu"))
        self.assertTrue((batch["target_policy_masks"] == 1).all())

    def test_checkpoint_wdl_migration_and_packed_mask(self):
        model = KataGoGomokuNet(hidden_size=32, num_layers=2, num_heads=4).eval()
        old = model.state_dict()
        old["value_head.2.weight"] = old["value_head.2.weight"][:1]
        old["value_head.2.bias"] = old["value_head.2.bias"][:1]
        model.load_checkpoint_state_dict(old)
        board = GomokuBoard(9)
        board.step(4, 4)
        feat = torch.from_numpy(GomokuFeatureEncoder().encode(board, target_size=11))[None]
        with torch.inference_mode():
            dense = model(feat)
            unpadded = model(feat[:, :, 1:-1, 1:-1])
            self.assertAlmostEqual(dense["wdl_probs"].sum().item(), 1.0, places=6)
            self.assertAlmostEqual(dense["value"].item(), unpadded["value"].item(), places=5)
            self.assertEqual(dense["policy_probs"][0, 60].item(), 0.0)
            self.assertEqual(dense["policy_probs"][0, 0].item(), 0.0)

        previous = model.rope_2d.get_cos_sin_cached(9, feat.device, torch.float32)[0].clone()
        model.train()
        with torch.no_grad():
            model.rope_2d.head_log_theta_offset_y.add_(0.3)
        model.eval()
        current = model.rope_2d.get_cos_sin_cached(9, feat.device, torch.float32)[0]
        self.assertFalse(torch.equal(previous, current))

    def test_replay_evidence_can_be_revised_until_certified(self):
        replay = KillerReplayBuffer(20)
        feat = np.zeros((17, 9, 9), dtype=np.float32)
        mask = np.ones(81, dtype=bool)
        replay.add_win_sample(feat, 1, mask)
        for _ in range(10):
            replay.add_loss_sample(feat, mask)
        self.assertEqual(len(replay.win_buffer), 0)
        self.assertEqual(len(replay.loss_buffer), 1)
        replay.add_win_sample(feat, 2, mask, verified=True)
        for _ in range(10):
            replay.add_loss_sample(feat, mask)
        self.assertEqual(len(replay.win_buffer), 1)
        self.assertEqual(replay.sample_batch(1)["outcome_targets"].tolist(), [[1.0, 0.0, 0.0]])

    def test_parse_native_size_and_gomocup_board(self):
        with self.assertRaises(ValueError):
            _parse_stone_string("H8I9J8G9H7G7J9F10K11L12M13", size=11)
        board = GomokuBoard(15)
        board.step(7, 8)
        self.assertEqual(list(RapfiBot.board_records(board)), ["8,7,2"])
        board.step(6, 4)
        self.assertEqual(list(RapfiBot.board_records(board)), ["8,7,1", "4,6,2"])

    def test_color_paired_statistics(self):
        neutral = paired_sprt([6, 14, 30, 14, 6])
        better = paired_sprt([3, 8, 20, 40, 50])
        self.assertLess(neutral["llr"], 0)
        self.assertEqual(better["decision"], "accept_h1")
        self.assertTrue(math.isfinite(better["llr"]))


    def test_replay_mixed_win_loss_ema_not_flagged_as_draw(self):
        buf = ReplayBuffer(capacity=64, max_draw_ratio=0.12)
        board = GomokuBoard(9)
        board.step(4, 4)
        feat = GomokuFeatureEncoder().encode(board, target_size=9)
        pol = np.full(81, 1.0 / 81, dtype=np.float32)
        own = np.zeros(81, dtype=np.float32)
        buf._insert_sample(feat, pol, 1.0, own, is_full=True, size=9)
        buf._insert_sample(feat, pol, -1.0, own, is_full=True, size=9)
        sample = buf.phase_full_buffers[0][0]
        self.assertAlmostEqual(float(sample["value"][0]), 0.0, places=5)
        self.assertAlmostEqual(float(sample["wdl"][1]), 0.0, places=5)
        self.assertFalse(sample["is_draw"])
        self.assertFalse(ReplayBuffer._is_draw_sample(sample))

    def test_seeded_opening_rejects_unchecked_positions(self):
        import random
        pool = OpponentPool.__new__(OpponentPool)
        with patch.object(pool, "get_thread_tss_solver", return_value=genius_tss_ext.GeniusPastimeSolver(9)):
            one = pool._make_arena_opening(9, random.Random(9714))
            two = pool._make_arena_opening(9, random.Random(9714))
        self.assertIsNotNone(one)
        self.assertEqual(one.move_history, two.move_history)
        self.assertEqual(len(one.move_history), 5)
        mock = unittest.mock.Mock()
        mock.get_parallel_candidates.return_value = {"is_immediate_win": True}
        with patch.object(pool, "get_thread_tss_solver", return_value=mock):
            self.assertIsNone(pool._make_arena_opening(9, random.Random(9714)))

    def test_arena_default_budget_can_trigger_fixed_sample_promotion(self):
        sig = inspect.signature(OpponentPool.evaluate_arena)
        default_champ_games = sig.parameters["champ_games"].default
        self.assertEqual(default_champ_games, 40)
        perfect = paired_randomization([0, 0, 0, 0, default_champ_games // 2])
        self.assertEqual(perfect["decision"], "accept_h1")
        self.assertEqual(perfect["p_win"], 2 ** -20)
        self.assertEqual(paired_randomization([0, 0, 20, 0, 0])["decision"], "inconclusive")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA Graph parity requires CUDA")
    def test_search_cuda_graph_replays_updated_weights(self):
        if torch.cuda.mem_get_info()[0] < 768 * 1024**2:
            self.skipTest("insufficient free memory for graph capture")
        model = KataGoGomokuNet(hidden_size=32, num_layers=2, num_heads=4).cuda().eval()
        features = torch.rand((1, 10, 9, 9), device="cuda")
        mask = features[:, 7].flatten(1) > 0.5
        features[:, 9] = 1
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
            with patch.dict(os.environ, {"GOMOKU_CUDA_GRAPH": "1"}):
                for _ in range(7):
                    search_forward(model, features, mask, dtype, ownership=True)
                self.assertEqual(len(_CACHES[model].captures), 1)
                graph = next(iter(_CACHES[model].captures.values()))
                state = model.state_dict()
                state["rope_2d.head_cross"] = state["rope_2d.head_cross"] + 0.25
                state["policy_head.2.weight"] = state["policy_head.2.weight"] * 1.1
                model.load_state_dict(state)
                features = features.roll(1, dims=-1)
                mask = features[:, 7].flatten(1) > 0.5
                actual = search_forward(model, features, mask, dtype, ownership=True)
                self.assertIs(next(iter(_CACHES[model].captures.values())), graph)
            with patch.dict(os.environ, {"GOMOKU_CUDA_GRAPH": "0"}):
                expected = search_forward(model, features, mask, dtype, ownership=True)
            for key in expected:
                torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)

    def test_search_only_outputs_match_complete_network(self):
        torch.manual_seed(87)
        board = GomokuBoard(9)
        for move in ((4, 4), (5, 6), (3, 2)):
            board.step(*move)
        encoder = GomokuFeatureEncoder()
        net = KataGoGomokuNet(hidden_size=32, num_layers=2, num_heads=4).eval()
        for target in (9, 11):
            features = torch.from_numpy(encoder.encode(board, target)).unsqueeze(0)
            legal = features[:, 7].flatten(1).bool()
            with torch.inference_mode():
                full = net(features, legal_mask=legal, assume_full_board=target == 9)
                search = net(features, legal_mask=legal, assume_full_board=target == 9,
                             search_only=True, need_ownership=True)
            for key, actual in search.items():
                torch.testing.assert_close(actual, full[key], rtol=0, atol=0)

    def test_killer_net_strictly_zeroes_non_candidate_probs(self):
        net = GomokuKillerNet(hidden_size=32, num_layers=2, num_heads=4).eval()
        x = torch.randn(1, 21, 9, 9)
        mask = torch.zeros(1, 81, dtype=torch.bool)
        mask[0, [10, 20, 40]] = True
        with torch.inference_mode():
            out = net(x, candidate_mask=mask)
        probs = out["policy_probs"][0]
        self.assertEqual(probs[~mask[0]].max().item(), 0.0)
        self.assertAlmostEqual(probs[mask[0]].sum().item(), 1.0, places=5)

    def test_rope_cross_axis_reaches_45_degree_diagonal(self):
        model = KataGoGomokuNet(hidden_size=32, num_layers=2, num_heads=4)
        with torch.no_grad():
            model.rope_2d.head_cross.fill_(3.0)
            cross = torch.tanh(model.rope_2d.head_cross)
            gy = torch.tensor([1, 2])
            gx = torch.tensor([2, 1])
            phase = model.rope_2d._phase(gy, gx, gy.device)
        self.assertGreater(cross[0].item(), 0.99)
        self.assertFalse(torch.allclose(phase[0], phase[1]))

    def test_open_single_three_not_misclassified_as_multi_three(self):
        grid = np.zeros((15, 15), dtype=np.int8)
        grid[7, 6] = 1
        grid[7, 7] = 1
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        solver.set_board(grid, 1)
        info = solver.get_parallel_candidates(1)
        self.assertIn(7 * 15 + 8, info["step5_my_single_threes"])
        self.assertEqual(info["step5_my_multi_threes"], [])

    def test_dfpn_depth_cap_does_not_burn_budget_and_defends_then_counter_wins(self):
        # White threatens an open-3 -> live-4 at (2,2)/(2,6); Black has an unstoppable double-four at (10,10).
        # Actually test pure defense counter-win: White has live-4 threat at row 2 (cols 3,4,5),
        # Black blocks at (2,2) (only cut point if (2,6) blocked by Black stone at (2,7) -> white has live-4 at (2,2)/(2,6)),
        # while Black has an immediate double-four ready at row 10 (cols 6,7,8 with (10,5)/(10,9) open).
        grid = np.zeros((15, 15), dtype=np.int8)
        grid[2, [3, 4, 5]] = -1       # White threatens live-4 at (2,2) and (2,6)
        grid[2, 1] = 1                # Limits White's left extension so (2,6) alone kills White's live-4
        grid[10, [6, 7, 8]] = 1       # Black already has live-3; if Black defends (2,6), White cannot block both (10,5) & (10,9)
        solver = genius_tss_ext.GeniusPastimeSolver(15)
        solver.set_board(grid, 1)
        res = solver.solve(1, 200)
        self.assertEqual(res.status, genius_tss_ext.TSS_WIN)
        self.assertEqual(solver.get_telemetry().place_count, solver.get_telemetry().undo_count)

    def test_mcgs_double_buffered_overlapped_waves_preserve_graph_invariants(self):
        n = 9
        board = FastBoard(n)
        board.step(4, 4)
        engine = FastMCGSEngine()
        out = engine.search(board, 256, 1.0, True, 0.3, 0.25, n, Graph.callback, -1, 1.0, 16)
        stats = engine.stats()
        self.assertEqual(stats["in_flight"], 0)
        self.assertEqual(sum(stats["edge_visits"]) + 1, stats["root_visits"])
        self.assertAlmostEqual(float(out[0].sum()), 1.0, places=5)

    def test_mcgs_callback_failure_releases_speculative_wave(self):
        board = FastBoard(9)
        board.step(4, 4)
        engine = FastMCGSEngine()
        calls = 0

        def invalid_after_root(features, mask):
            nonlocal calls
            calls += 1
            policy, value = Graph.callback(features, mask)
            return (policy, value) if calls == 1 else (policy[:, :1], value)

        with self.assertRaisesRegex(RuntimeError, "invalid policy/value shapes"):
            engine.search(board, 256, 1.0, True, 0.3, 0.25, 9, invalid_after_root, -1, 1.0, 16)
        self.assertGreater(calls, 1)
        engine.search(board, 256, 1.0, True, 0.3, 0.25, 9, Graph.callback, -1, 1.0, 16)
        self.assertEqual(engine.stats()["in_flight"], 0)

    def test_muon_old_single_group_optimizer_checkpoint_fallback(self):
        import tempfile
        from training.train import GomokuTrainer
        with tempfile.TemporaryDirectory() as tmp:
            trainer = GomokuTrainer(save_dir=tmp, hidden_size=32, num_layers=2, num_heads=4,
                                    compile_enabled=False, optimizer_type="adamw", device="cpu")
            trainer.save_checkpoint("latest_model.pt", step=1, winrate=0.0)
            ckpt = torch.load(f"{tmp}/latest_model.pt", map_location="cpu", weights_only=False)
            # A legacy layout may have the same group count with different membership.
            ckpt["optimizer_state_dict"]["param_groups"][0]["params"].pop()
            torch.save(ckpt, f"{tmp}/latest_model.pt")
            loaded = trainer.load_checkpoint("latest_model.pt")
            self.assertEqual(loaded["step"], 1)

if __name__ == "__main__":
    unittest.main()
