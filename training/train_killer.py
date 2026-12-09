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


class KillerOpponentPool:
    """
    Asynchronous Tactical Game Generator Pool for Killer AI.
    Pulls tactical seed positions from main model self-play (or dynamic openings),
    rolls them out with 1400-sim KillerMCGS, and generates verified multi-task samples.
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

    def generate_single_game(self, stop_event: Optional[threading.Event] = None, seed: Optional[tuple] = None) -> int:
        """
        Rolls out 1 tactical game using Killer MCGS (1400 sims/step)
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
        quiet_sample = None
        quiet_seen = 0
        nonforcing_plies = 0
        opening_plies = len(board.move_history)
        while not board.is_game_over and len(board.move_history) < N * N:
            if stop_event is not None and stop_event.is_set():
                return 0

            cur_p = int(board.current_player)
            solver.set_board(board.board.astype(np.int32), cur_p)
            cand_info = solver.get_parallel_candidates(cur_p, True)
            kind = tactical_seed_kind(cand_info["planes"])
            # Wide two-builders can light up with a single stone. They are
            # useful training geometry but must not keep an expensive rollout alive indefinitely.
            nonforcing_plies = 0 if kind in ("forcing", "sleeping_three") else nonforcing_plies + 1
            if nonforcing_plies >= 8:
                break

            ply = len(board.move_history) - opening_plies
            temp = 0.6 if ply < 4 else 0.0
            cancel_arg = {} if stop_event is None else {"stop_event": stop_event}
            try:
                outcome_probs, action_probs, best_move = mcgs.search(
                    board, num_simulations=self.num_simulations, temperature=1.0, **cancel_arg,
                )
            except SearchCancelled:
                return 0  # Replay additions happen only after a finished game.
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

            keep = kind != "quiet" or proof_label is not None
            if not keep:
                # One quiet row per rollout, sampled without retaining every quiet board.
                quiet_seen += 1
                keep = random.randrange(quiet_seen) == 0
            if keep:
                feat, _, _ = self.encoder.encode(board, solver, target_size=N)
                # Tactical proposals are features, not action restrictions.
                cand_mask = (feat[7] > 0.5).reshape(-1)
                in_subspace = played_search_move and bool(cand_mask[best_move])
                row = {
                    "feat": feat,
                    "kind": kind,
                    "player": cur_p,
                    "best_move": best_move if in_subspace else -1,
                    "proof_label": proof_label,
                    "cand_mask": cand_mask,
                    "action_probs": action_probs if in_subspace else None,
                    "outcome_probs": outcome_probs,
                    "ply": len(board.move_history),
                }
                if kind == "quiet" and proof_label is None:
                    quiet_sample = row
                else:
                    trajectory.append(row)

            board.step(best_move // N, best_move % N)

        if stop_event is not None and stop_event.is_set():
            return 0
        # A timeout/truncation is UNKNOWN, not a draw. We can still learn from
        # the legal search policy without giving the outcome head a label.
        if quiet_sample is not None:
            trajectory.append(quiet_sample)
        terminal = board.is_game_over and board.winner in (-1, 0, 1)
        policy_only = set()
        if not terminal:
            hidden = [i for i, row in enumerate(trajectory)
                      if row["proof_label"] is None and row["best_move"] >= 0
                      and row["kind"] in ("sleeping_three", "construct_two")]
            if quiet_sample is not None and quiet_sample["best_move"] >= 0:
                policy_only.add(len(trajectory) - 1)
            policy_only.update(random.sample(hidden, min(len(hidden), 2 - len(policy_only))))
        winner = board.winner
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
                steps_left = len(board.move_history) - 1 - step_data["ply"]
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

        dur = time.perf_counter() - t_k_start
        print(f"⏱️ [Killer MCGS Probe] ({N:2d}x{N:2d}) | Total: {dur:5.2f}s | Moves: {len(board.move_history):2d} | Added: {fresh_samples:2d} (policy-only: {policy_only_added}) | Replay (WIN={len(self.buffer.win_buffer)}, LOSS={len(self.buffer.loss_buffer)}, Neutral/Policy={len(self.buffer.none_buffer)}, Merged={self.buffer.total_merged})", flush=True)

        return fresh_samples
