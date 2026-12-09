"""
Production-Grade High-Throughput Training Loop for Specialized Killer AI.
Adheres strictly to the GomokuTrainer / KataGo Production Paradigm:
- Asynchronous Multi-Threaded Self-Play Generator Workers (KillerOpponentPool)
- Certified TSS Proof Supervision + Soft-Belief Rollout Aggregation
- High-Throughput FP16 Mixed Precision GPU Training (torch.amp + GradScaler)
- D8 Permutation LUT Data Augmentation & Thread-Safe Balanced Replay Buffer (40% WIN / 30% LOSS / 30% NONE)
- Periodic 1400-Sim Double-Handed Tactical Arena Tournament against historical champion
- Graceful Signal Handling & Checkpointing
"""

import time
import random
import threading
from functools import lru_cache
from math import isqrt
from typing import Optional, Any
import numpy as np
import torch

from engine.gomoku_board import GomokuBoard
from model.killer_feature_encoder import KillerFeatureEncoder
from model.killer_net import GomokuKillerNet
from mcgs.killer_mcgs import KillerMCGS
from training.killer_replay_buffer import KillerReplayBuffer
from training.opponent_pool import tactical_seed_kind

from engine import genius_tss_ext
from engine.gomoku_cpp import SearchCancelled
import queue


_MAX_ROLLOUT_PLIES = 36
_FULL_SEARCHES_PER_ROLLOUT = 12
_ROLLOUT_SECONDS = 15.0
_NATURAL_ROWS_PER_DRAW = 48
_SIM_FRACTIONS = {"forcing": 12, "sleeping_three": 9, "construct_two": 6, "quiet": 4}


class _RolloutDeadline:
    def __init__(self, external, end):
        self.external = external
        self.end = end

    def is_set(self):
        return ((self.external is not None and self.external.is_set())
                or time.perf_counter() >= self.end)


@lru_cache(maxsize=21)
def _five_windows(n):
    windows = [
        [((r + i * dr) * n + c + i * dc) for i in range(5)]
        for r in range(n) for c in range(n)
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1))
        if 0 <= r + 4 * dr < n and 0 <= c + 4 * dc < n
    ]
    indices = np.asarray(windows, dtype=np.intp).reshape(-1, 5)
    indices.setflags(write=False)
    return indices


def _certified_no_five(board, remaining):
    """Both colors are blocked in every possible five-window; no future five exists."""
    n = board.size
    # This many stones are necessary even just for disjoint horizontal windows.
    if n * n - remaining < 2 * n * (n // 5):
        return False
    windows = board.board.reshape(-1)[_five_windows(n)]
    return bool((np.any(windows == 1, axis=1) & np.any(windows == -1, axis=1)).all())


def _sample_dead_draw(n, rng):
    """Construct a reachable, nonterminal draw certificate; return None on failure."""
    if n < 5:
        return None
    y, x = np.indices((n, n))
    # All four line increments are nonzero mod 4. In a period of four,
    # each direction contains both colors. Change the slope/orientation,
    # phase, colors, and locally vary the otherwise regular template.
    ar, ac = rng.choice(((1, 2), (3, 2), (2, 1), (2, 3)))
    shift = rng.randrange(4)
    colors = np.where(((ar * y + ac * x + shift) & 3) < 2, 1, -1).astype(np.int8).reshape(-1)
    windows = _five_windows(n)

    def still_dead():
        cells = colors[windows]
        return bool((np.any(cells == 1, axis=1) & np.any(cells == -1, axis=1)).all())

    for _ in range(16):
        a, b = rng.sample(range(n * n), 2)
        if colors[a] == colors[b]:
            continue
        colors[a], colors[b] = colors[b], colors[a]
        if not still_dead():
            colors[a], colors[b] = colors[b], colors[a]

    empties = rng.randint(2, min(16, n * n // 6))
    balance = int(colors.sum())
    for _ in range(empties):
        # At each accepted removal, prefer the color that keeps the remaining
        # counts valid for alternating moves beginning with black.
        color = 1 if balance > 0 else -1
        squares = np.flatnonzero(colors == color).tolist()
        for q in rng.sample(squares, min(20, len(squares))):
            colors[q] = 0
            if still_dead():
                balance -= color
                break
            colors[q] = color
        else:
            break

    if not (colors == 0).any() or balance not in (0, 1) or not still_dead():
        return None
    black = np.flatnonzero(colors == 1).tolist()
    white = np.flatnonzero(colors == -1).tolist()
    rng.shuffle(black)
    rng.shuffle(white)
    board = GomokuBoard(n)
    # A prefix cannot have a five unless the final board also has that five.
    # Reconstruct through official moves so color, history and hash all agree.
    for black_move, white_move in zip(black, white):
        board.step(*divmod(black_move, n))
        board.step(*divmod(white_move, n))
    if len(black) > len(white):
        board.step(*divmod(black[-1], n))
    return board


def _sample_cutoff_policies(trajectory, plies):
    """Bound each rollout's influence; cover strata and early/middle/late decisions."""
    eligible = {
        i: row for i, row in enumerate(trajectory)
        if row["proof_label"] is None and row["best_move"] >= 0
    }
    quota = min(len(eligible), 12, 1 + 2 * isqrt(len(eligible)))
    chosen, strata, stratum_phases = set(), set(), set()
    for _ in range(quota):
        def priority(item):
            i, row = item
            kind, ply = row["kind"], row["ply"]
            phase = min(2, (3 * ply) // max(1, plies))
            spacing = min((abs(ply - trajectory[j]["ply"]) for j in chosen), default=0)
            return kind not in strata, (kind, phase) not in stratum_phases, spacing, -ply
        i, row = max(eligible.items(), key=priority)
        del eligible[i]
        chosen.add(i)
        strata.add(row["kind"])
        stratum_phases.add((row["kind"], min(2, (3 * row["ply"]) // max(1, plies))))
    return chosen


class KillerOpponentPool:
    """
    Asynchronous Tactical Game Generator Pool for Killer AI.
    Pulls tactical seed positions from main model self-play (or dynamic openings),
    rolls them out with stratified, bounded KillerMCGS, and generates multi-task samples.
    """
    def __init__(
        self,
        model: GomokuKillerNet,
        encoder: KillerFeatureEncoder,
        buffer: KillerReplayBuffer,
        device: torch.device,
        num_simulations: int = 1400,
        seed_queue: Optional[queue.Queue] = None,
        curriculum: Any = None,
        board_size: int = 15,
        batch_infer=None,
    ):
        self.model = model
        self.encoder = encoder
        self.buffer = buffer
        self.device = device
        self.num_simulations = num_simulations
        self.seed_queue = seed_queue
        self.curriculum = curriculum
        self.board_size = board_size
        self.batch_infer = batch_infer
        self.model_lock = threading.Lock()
        self._local = threading.local()

    def get_thread_mcgs(self) -> KillerMCGS:
        if not hasattr(self._local, 'mcgs'):
            self._local.mcgs = KillerMCGS(self.model, device=self.device, model_lock=self.model_lock, batch_infer=self.batch_infer)
        return self._local.mcgs

    def get_thread_solver(self, size: int) -> genius_tss_ext.GeniusPastimeSolver:
        if not hasattr(self._local, 'solvers'):
            self._local.solvers = {}
        if size not in self._local.solvers:
            self._local.solvers[size] = genius_tss_ext.GeniusPastimeSolver(size)
        return self._local.solvers[size]

    def _admit_supplemental_draw(self, board_size, natural_samples, observed_draw, stop_event):
        credit = getattr(self._local, "draw_sample_credit", 0) + natural_samples
        # Cap debt (including quiet runs without usable labels), never replace
        # natural data, and skip synthetic work on trajectories that found a draw.
        self._local.draw_sample_credit = min(credit, 2 * _NATURAL_ROWS_PER_DRAW)
        if observed_draw or natural_samples <= 0 or credit < _NATURAL_ROWS_PER_DRAW:
            return 0
        if stop_event is not None and stop_event.is_set():
            return 0
        self._local.draw_sample_credit -= _NATURAL_ROWS_PER_DRAW
        board = _sample_dead_draw(board_size, random.Random(random.getrandbits(64)))
        if board is None or (stop_event is not None and stop_event.is_set()):
            return 0
        feat, _, _ = self.encoder.encode(board, self.get_thread_solver(board_size), target_size=board_size)
        return self.buffer.add_observation(
            feat, 2, (feat[7] > 0.5).reshape(-1), verified=True,
        )

    def generate_single_game(self, stop_event: Optional[threading.Event] = None, seed: Optional[tuple] = None) -> int:
        """
        Rolls out a bounded tactical trajectory using Killer MCGS
        from main model tactical seeds (seed_queue).
        """
        fresh_samples = 0
        t_k_start = time.perf_counter()
        if stop_event is not None and stop_event.is_set():
            return 0

        # 1. Opening Deployment: Directly from Main Self-Play Tactical Seed Queue
        seed_item = seed
        if seed_item is None and self.seed_queue is not None:
            try:
                seed_item = self.seed_queue.get_nowait()
            except queue.Empty:
                pass
        if seed_item is not None:
            seed_grid, seed_p = seed_item
            N = seed_grid.shape[0]
            board = GomokuBoard(size=N)
            board.board = seed_grid.copy()
            board.current_player = seed_p
            board.compute_zobrist_hash()
        elif self.curriculum is not None:
            N = self.curriculum.sample_board_size()
            board = GomokuBoard(size=N)
            C = N // 2
            r1 = int(np.clip(C + np.random.randint(-1, 2), 0, N - 1))
            c1 = int(np.clip(C + np.random.randint(-1, 2), 0, N - 1))
            board.step(r1, c1)
            for _ in range(4):
                stone_coords = np.argwhere(board.board != GomokuBoard.EMPTY)
                candidates = set()
                for r, c in stone_coords:
                    for dr in range(-2, 3):
                        for dc in range(-2, 3):
                            nr, nc = r + dr, c + dc
                            if 0 <= nr < N and 0 <= nc < N and board.board[nr, nc] == GomokuBoard.EMPTY:
                                candidates.add((nr, nc))
                if not candidates:
                    break
                chosen = random.choice(list(candidates))
                board.step(chosen[0], chosen[1])
        else:
            N = self.board_size
            board = GomokuBoard(size=N)

        # Roll out with the certified solver and subspace MCGS.
        solver = self.get_thread_solver(N)
        mcgs = self.get_thread_mcgs()
        mcgs.clear_transposition_table()
        trajectory = []
        remaining = int(np.count_nonzero(board.board == GomokuBoard.EMPTY))
        nominal_sims = max(1, self.num_simulations)
        remaining_sims = _FULL_SEARCHES_PER_ROLLOUT * nominal_sims
        recorded_draw = False
        plies = 0
        limit = _RolloutDeadline(stop_event, time.perf_counter() + _ROLLOUT_SECONDS)

        def record(board, kind, proof_label, best_move=-1, action_probs=None, outcome_probs=None):
            feat, _, _ = self.encoder.encode(board, solver, target_size=N)
            # Tactical proposals are features, not action restrictions.
            cand_mask = (feat[7] > 0.5).reshape(-1)
            use_policy = 0 <= best_move < N * N and bool(cand_mask[best_move])
            trajectory.append({
                "feat": feat,
                "kind": kind,
                "player": int(board.current_player),
                "best_move": best_move if use_policy else -1,
                "proof_label": proof_label,
                "cand_mask": cand_mask,
                "action_probs": action_probs if use_policy else None,
                "outcome_probs": outcome_probs,
                "ply": plies,
            })

        while not board.is_game_over and remaining > 0 and plies < _MAX_ROLLOUT_PLIES:
            if limit.is_set() or remaining_sims <= 0:
                break

            cur_p = int(board.current_player)
            solver.set_board(board.board.astype(np.int32), cur_p)
            cand_info = solver.get_parallel_candidates(cur_p, True)
            kind = tactical_seed_kind(cand_info["planes"])
            if kind == "quiet" and _certified_no_five(board, remaining):
                # This is a board invariant, not a low tactical score or a timeout.
                record(board, kind, 2)
                recorded_draw = True
                break

            # Spend full effort on forcing positions and on finishing near-terminal
            # boards; use lighter searches for setup moves and quiet positions.
            fraction = 12 if remaining <= 6 else _SIM_FRACTIONS[kind]
            move_sims = min(remaining_sims, max(1, (nominal_sims * fraction + 11) // 12))
            remaining_sims -= move_sims
            temp = 0.6 if plies < 4 else 0.0
            try:
                outcome_probs, action_probs, best_move = mcgs.search(
                    board, num_simulations=move_sims, temperature=1.0,
                    root_exploration=True, stop_event=limit,
                )
            except SearchCancelled:
                # A rollout deadline permits learning from completed decisions.
                # External shutdown is handled before committing any samples.
                break
            proof_label = mcgs.last_proof

            if proof_label is None and temp > 0.0:
                p_arr = np.asarray(action_probs, dtype=np.float64)
                p_sum = p_arr.sum()
                if p_sum > 1e-8 and np.isfinite(p_arr).all():
                    p_arr = (p_arr / p_sum) ** (1.0 / temp)
                    best_move = int(np.random.choice(len(p_arr), p=p_arr / p_arr.sum()))

            played_search_move = 0 <= best_move < N * N and board.is_legal_move(*divmod(best_move, N))
            if not played_search_move:
                empty_cells = np.flatnonzero(board.board.reshape(-1) == GomokuBoard.EMPTY)
                if not empty_cells.size:
                    break
                best_move = int(np.random.choice(empty_cells))

            record(board, kind, proof_label, best_move if played_search_move else -1, action_probs, outcome_probs)
            if proof_label == 2:
                recorded_draw = True
                break
            board.step(best_move // N, best_move % N)
            remaining -= 1
            plies += 1

        if stop_event is not None and stop_event.is_set():
            return 0
        # A timeout/truncation is UNKNOWN, not a draw. The ranking keeps varied
        # legal search-policy observations but never labels their outcome.
        terminal = recorded_draw or (board.is_game_over and board.winner in (-1, 0, 1))
        policy_only = set() if terminal else _sample_cutoff_policies(trajectory, plies)
        winner = 0 if recorded_draw else board.winner
        policy_only_added = 0
        for i, step_data in enumerate(trajectory):
            proof_label = step_data["proof_label"]
            player = step_data["player"]
            if proof_label is not None:
                label = proof_label
                belief = None  # 算杀/MCGS 实证样本保持精确 one-hot
            elif i in policy_only:
                label = belief = None
            elif terminal:
                raw_label = 2 if winner == 0 else int(winner != player)
                steps_left = max(0, plies - 1 - step_data["ply"])
                conf = 0.70 if winner == 0 else 0.55 + 0.30 * (0.92 ** steps_left)
                prior = np.asarray(step_data["outcome_probs"], dtype=np.float32)
                if prior.shape != (3,) or not np.isfinite(prior).all() or (prior < 0).any() or prior.sum() <= 0:
                    prior = np.full(3, 1.0 / 3.0, dtype=np.float32)
                else:
                    prior = prior / prior.sum()
                belief = (conf * np.eye(3, dtype=np.float32)[raw_label] + (1.0 - conf) * prior).astype(np.float32)
                label = int(belief.argmax())
            else:
                continue
            added = self.buffer.add_observation(
                step_data["feat"], label, step_data["cand_mask"], step_data["best_move"],
                step_data["action_probs"], verified=proof_label is not None, belief=belief,
            )
            fresh_samples += added
            if label is None:
                policy_only_added += added

        draw_added = self._admit_supplemental_draw(N, fresh_samples, terminal and winner == 0, stop_event)
        fresh_samples += draw_added
        dur = time.perf_counter() - t_k_start
        print(f"⏱️ [Killer MCGS Probe] ({N:2d}x{N:2d}) | Total: {dur:5.2f}s | Moves: {len(board.move_history):2d} | Added: {fresh_samples:2d} (policy-only: {policy_only_added}, supplemental draw: {draw_added}) | Replay (WIN={len(self.buffer.win_buffer)}, LOSS={len(self.buffer.loss_buffer)}, NONE={len(self.buffer.none_buffer)}, POLICY_ONLY={len(self.buffer.policy_buffer)}, Merged={self.buffer.total_merged})", flush=True)

        return fresh_samples
