"""
Multi-Source Opponent & Game Generator Pool for Anti-Collapse Training.
Combines:
1. Super-Human MCTS Self-Play (60%)
2. Exploitation vs Heuristic & Rule-based Bots (25%)
3. Tactical Puzzles & Opening Seed Scenarios (15%)
4. Arena Evaluator with SPRT / Elo Rating estimation.
"""

from typing import Tuple, Dict, Optional
from collections import OrderedDict
from queue import Full
import random
import threading
from weakref import WeakSet
import time
import numpy as np
import torch

from engine.gomoku_board import GomokuBoard
from engine import genius_tss_ext
from engine.gomoku_cpp import SearchCancelled
from engine.heuristic_bot import HeuristicBot
from model.feature_encoder import GomokuFeatureEncoder
from model.gomoku_transformer import KataGoGomokuNet
from mcgs.pure_mcgs import PureMCGS as BatchedMCGS
from training.arena_stats import paired_randomization, paired_sprt
from training.openings import opening_threat_counts


def tactical_seed_kind(planes) -> str:
    """Classify real geometry, not the always-available proposal fallback (plane 10)."""
    if planes[:6].any():
        return "forcing"
    if planes[6:8].any():
        return "sleeping_three"
    if planes[8:10].any():
        return "construct_two"
    return "quiet"


class OpponentPool:
    """
    Manages multi-source data generation to prevent policy collapse and forgetting.
    """
    def __init__(
        self,
        model: KataGoGomokuNet,
        encoder: GomokuFeatureEncoder,
        device: torch.device,
        batch_infer=None,
    ):
        self.model = model
        self.encoder = encoder
        self.device = device
        self.model_lock = threading.Lock()
        self._arena_lock = threading.Lock()
        self._heuristic_lock = threading.Lock()
        self._worker_heuristics = []
        self._closed = False
        try:
            self.heuristic_bot = HeuristicBot(randomness=0.05)
        except FileNotFoundError:
            self.heuristic_bot = None
        self.batch_infer = batch_infer
        self.tactical_expert = None
        self.mcts = BatchedMCGS(model, encoder, device, model_lock=self.model_lock, batch_infer=batch_infer)
        # Historical champion pool for league play
        self.champion_model: Optional[KataGoGomokuNet] = None
        self._local = threading.local()
        self._engines_lock = threading.Lock()
        self._engines = WeakSet((self.mcts,))
        self.tactical_seed_queue = None
        self.seed_novelty_history = OrderedDict()
        self.novelty_lock = threading.Lock()

    def close(self):
        """Release every pool-owned Rapfi bot after its self-play workers have joined."""
        with self._arena_lock:
            with self._heuristic_lock:
                if self._closed:
                    return
                self._closed = True
                arena_bot, self.heuristic_bot = self.heuristic_bot, None
                bots, self._worker_heuristics = self._worker_heuristics, []
                if arena_bot is not None:
                    bots.append(arena_bot)
            errors = []
            for bot in bots:
                try:
                    bot.close()
                except Exception as error:
                    errors.append(error)
            if errors:
                raise ExceptionGroup("Failed to close one or more Rapfi bots", errors)

    def set_tactical_seed_queue(self, queue):
        self.tactical_seed_queue = queue

    def get_thread_tss_solver(self, size: int):
        if not hasattr(self._local, 'tss_solvers'):
            self._local.tss_solvers = {}
        if size not in self._local.tss_solvers:
            self._local.tss_solvers[size] = genius_tss_ext.GeniusPastimeSolver(size)
        return self._local.tss_solvers[size]

    def get_thread_mcts(self) -> BatchedMCGS:
        """Returns thread-isolated BatchedMCGS instance with 0 weight duplication."""
        if not hasattr(self._local, 'mcts'):
            self._local.mcts = BatchedMCGS(
                self.model, self.encoder, self.device, model_lock=self.model_lock, batch_infer=self.batch_infer
            )
            with self._engines_lock:
                self._engines.add(self._local.mcts)
        return self._local.mcts

    def get_thread_heuristic_bot(self, is_weak: bool = False) -> HeuristicBot:
        """Returns thread-isolated HeuristicBot instance (standard randomness=0.05 or weak randomness=0.5)."""
        attr = 'weak_heuristic_bot' if is_weak else 'heuristic_bot'
        with self._heuristic_lock:
            if self._closed:
                raise RuntimeError("OpponentPool is closed")
            bot = getattr(self._local, attr, None)
            if bot is None:
                bot = HeuristicBot(randomness=0.5 if is_weak else 0.05)
                # Hold an explicit owner reference even after a worker's TLS is cleared.
                self._worker_heuristics.append(bot)
                setattr(self._local, attr, bot)
            return bot

    def clear_all_transposition_tables(self):
        """Invalidate every live worker graph at its next search boundary."""
        with self._engines_lock:
            engines = tuple(self._engines)
        for engine in engines:
            engine.request_transposition_clear()

    @staticmethod
    def _choose_search_move(probs: np.ndarray, temperature: float) -> int:
        """Sample a valid search distribution; never conceal a failed search."""
        p = np.asarray(probs, dtype=np.float64)
        if p.ndim != 1 or not np.isfinite(p).all() or np.any(p < 0) or p.sum() <= 0:
            raise RuntimeError("MCGS returned an invalid action probability distribution")
        return int(np.argmax(p)) if temperature == 0.0 else int(np.random.choice(len(p), p=p / p.sum()))

    def generate_game(
        self,
        board_size: int = 15,
        source_mode: str = "auto",
        fast_sims: int = 20,
        deep_sims: int = 1400,
        full_search_prob: float = 0.10,
        anneal_lambda: float = 1.0,
        allow_bot_learning: bool = False,
        batch_k: int = 16,
        stop_event: Optional[threading.Event] = None,
        progress: float = 0.0,
        is_retraining: bool = False,
    ) -> Optional[Dict[str, list]]:
        """
        Generates a single game trajectory with KataGo Playout Cap Randomization (PCR) and S-curve Annealed Exploration.
        source_mode in ['auto', 'self_play', 'vs_heuristic', 'puzzle']:
          - 'auto': Dynamic proportion transition during first 10% progress (Stage 1):
            * vs_heuristic: 25% -> 5%
            * self_play:    60% -> 70%
            * puzzle:       15% -> 25%
            After 10% progress or in retraining: locked at 70% self-play, 5% vs-heuristic, 25% puzzle.
        """
        if stop_event is not None and stop_event.is_set():
            return None

        # Ensure thread-local MCTS starts every fresh game with a clean slate
        thread_mcts = self.get_thread_mcts()
        thread_mcts.clear_transposition_table()
        expert = getattr(self, "tactical_expert", None)
        if expert is not None or hasattr(thread_mcts, "tactical_expert"):
            thread_mcts.tactical_expert = expert if expert is not None and random.random() >= 0.20 else None

        if source_mode == "auto":
            if is_retraining or progress >= 0.10:
                p_heuristic = 0.05 if self.heuristic_bot is not None else 0.0
                p_self_play = 0.70
            else:
                alpha = max(0.0, min(1.0, progress / 0.10))
                p_heuristic = (0.25 - 0.20 * alpha) if self.heuristic_bot is not None else 0.0
                p_self_play = 0.60 + 0.10 * alpha

            r = random.random()
            if r < p_self_play:
                source_mode = "self_play"
            elif r < p_self_play + p_heuristic:
                source_mode = "vs_heuristic"
            else:
                source_mode = "puzzle"
        elif source_mode == "vs_heuristic" and self.heuristic_bot is None:
            source_mode = "self_play"

        board = GomokuBoard(size=board_size)
        t_game_start = time.perf_counter()
        t_total_mcts = 0.0
        t_total_tss = 0.0
        t_total_lock_wait = 0.0
        t_total_gpu_fwd = 0.0
        t_total_cpu_sync = 0.0

        # Natural Tactical Opening Initialization (Pure-Algorithm Radial Multi-Distance)
        if source_mode == "self_play":
            # 15% clean 0-move / 40% verified balanced 5-move opening / 45% radial opening
            u = random.random()
            if u < 0.40:
                balanced = self._make_arena_opening(board_size, random, stop_event)
                if stop_event is not None and stop_event.is_set():
                    return None
                if balanced is not None:
                    board = balanced
                else:
                    self._init_natural_opening(board, first_move_mode="center_3x3", min_moves=3, max_moves=5)
            elif u < 0.85:
                self._init_natural_opening(board, first_move_mode="center_3x3", min_moves=3, max_moves=5)
        elif source_mode == "puzzle":
            # 100% Sharp 2D Gaussian with 1~8 radial opening moves
            self._init_natural_opening(board, first_move_mode="sharp_gaussian", min_moves=1, max_moves=8)
        elif source_mode == "vs_heuristic":
            # 20% (1/5) clean 0-move start / 80% Sharp 2D Gaussian with 1~8 radial opening moves
            if random.random() < 0.80:
                self._init_natural_opening(board, first_move_mode="sharp_gaussian", min_moves=1, max_moves=8)

        # Determine AI player color for vs_heuristic mode (Dynamic: 50% Black, 50% White)
        ai_color = GomokuBoard.BLACK if random.random() < 0.5 else GomokuBoard.WHITE
        # 50% high-temp (weak/blunder level) vs 50% low-temp (normal level)
        is_weak_bot = (random.random() < 0.5)

        # Tactical candidate seeds collection for Killer AI (Sampled without replacement at game completion)
        candidate_tactical_seeds = []

        game_states = []
        game_policies = []
        game_players = []
        game_is_full_search = []
        game_policy_valid = []
        game_search_values = []

        raw_board_grids = []

        current_root_node = None
        opening_plies = len(board.move_history)
        move_count = opening_plies
        while not board.is_game_over and move_count < board_size * board_size:
            if stop_event is not None and stop_event.is_set():
                return None
            current_player = board.current_player
            raw_board_grids.append(board.board.copy())

            # Adaptive Temperature Schedule (Board-size aware: Opening exploration -> Midgame transition -> Endgame tactical sharpening)
            if board_size <= 9:
                temp = 1.0 if move_count < 6 else (0.5 if move_count < 12 else 0.2)
            else:
                if move_count < 8:
                    temp = 1.0
                elif move_count < 16:
                    temp = 0.6
                else:
                    temp = 0.35

            # Seed stones did not use search. Count the first six played plies
            # (including the opponent's moves) from the resulting position.
            after_opening_ply = move_count - opening_plies
            explore_root = after_opening_ply < 6
            is_full = (random.random() < full_search_prob) or explore_root
            num_sims = deep_sims if is_full else fast_sims

            # Encode current state before playing (Native dynamic resolution)
            state_tensor = self.encoder.encode(board, target_size=board_size, compact=True)

            if source_mode == "vs_heuristic" and current_player != ai_color:
                # Heuristic Bot's Turn (Thread-Isolated Instance: High or Low Temp)
                thread_bot = self.get_thread_heuristic_bot(is_weak=is_weak_bot)
                h_move = thread_bot.select_move(board)

                learn_this = bool(allow_bot_learning and not is_weak_bot)
                game_states.append(state_tensor)
                action_prob = np.zeros(board_size * board_size, dtype=np.float32)
                action_prob[h_move[0] * board_size + h_move[1]] = 1.0
                game_policies.append(action_prob)
                game_players.append(current_player)
                game_is_full_search.append(learn_this)
                game_policy_valid.append(learn_this)
                game_search_values.append(None)


                board.step(*h_move)
                if current_root_node is not None:
                    current_root_node = current_root_node.children.get(h_move, None)
            else:
                # AI's Turn (Self-play or AI side of vs_heuristic / puzzle) with Subtree Reuse & PCR
                thread_mcts = self.get_thread_mcts()
                t_mcts_s = time.perf_counter()
                used_gumbel = not is_full and num_sims <= 64
                cancel_arg = {} if stop_event is None else {"stop_event": stop_event}
                try:
                    if used_gumbel:
                        action_probs, root_value, _, search_root = thread_mcts.search_gumbel(
                            board,
                            num_simulations=num_sims,
                            max_considered=min(16, max(2, num_sims // 3)),
                            target_size=board_size,
                            anneal_lambda=anneal_lambda,
                            batch_k=batch_k, **cancel_arg,
                        )
                    else:
                        action_probs, root_value, _, search_root = thread_mcts.search(
                            board,
                            num_simulations=num_sims,
                            temperature=temp,
                            add_dirichlet_noise=explore_root,
                            target_size=board_size,
                            root_node=current_root_node,
                            anneal_lambda=anneal_lambda,
                            batch_k=batch_k, **cancel_arg,
                        )
                except SearchCancelled:
                    return None  # Never publish an unfinished training trajectory.
                t_total_mcts += time.perf_counter() - t_mcts_s
                if hasattr(thread_mcts, 'last_probe'):
                    t_total_lock_wait += thread_mcts.last_probe["t_lock_wait"]
                    t_total_gpu_fwd += thread_mcts.last_probe["t_gpu_fwd"]
                    t_total_cpu_sync += thread_mcts.last_probe["t_cpu_sync"]

                # Sample move from action_probs
                planned = thread_mcts.last_probe.get("selected_move", -1) if used_gumbel else -1
                chosen_idx = planned if planned >= 0 else self._choose_search_move(action_probs, temp)

                chosen_move = (chosen_idx // board_size, chosen_idx % board_size)

                game_states.append(state_tensor)
                game_policies.append(action_probs)
                game_players.append(current_player)
                game_is_full_search.append(bool(is_full))
                game_policy_valid.append(bool(is_full or used_gumbel))
                game_search_values.append(float(root_value))


                if self.tactical_seed_queue is not None:
                    t_tss_s = time.perf_counter()
                    solver = self.get_thread_tss_solver(board_size)
                    solver.set_board(board.board.astype(np.int32), int(current_player))
                    c_info = solver.get_parallel_candidates(int(current_player), True)
                    candidate_tactical_seeds.append((
                        tactical_seed_kind(c_info["planes"]), raw_board_grids[-1], int(current_player),
                    ))
                    t_total_tss += time.perf_counter() - t_tss_s

                board.step(*chosen_move)
                current_root_node = search_root.children.get(chosen_move, None)

            move_count += 1

        # The outcome stays calibrated in the current player's perspective.
        winner = board.winner if board.winner is not None else 0
        final_ownership = board.get_ownership()
        final_grid = board.board.copy()
        n_moves = len(game_states)

        game_values = []
        game_ownerships = []
        game_future_ownerships = []

        for idx, p in enumerate(game_players):
            p_sign = 1.0 if p == GomokuBoard.BLACK else -1.0
            game_values.append(float(winner * p))

            # Legacy 1D ownership
            game_ownerships.append(final_ownership if p == GomokuBoard.BLACK else -final_ownership)

            # 3. Multi-Horizon Future Territory & Board State (Horizons: +2, +4, +8, Terminal Ownership)
            # Shapes: (H*W, 4)
            f_own = np.zeros((board_size * board_size, 4), dtype=np.float32)
            for h_i, delta in enumerate([2, 4, 8]):
                target_t = idx + delta
                if target_t < n_moves:
                    grid_t = raw_board_grids[target_t]
                    f_own[:, h_i] = (grid_t * p_sign).flatten().astype(np.float32)
                else:
                    f_own[:, h_i] = (final_grid * p_sign).flatten().astype(np.float32)

            # Horizon 3 is final territory ownership
            f_own[:, 3] = (final_ownership * p_sign).flatten().astype(np.float32)
            game_future_ownerships.append(f_own)

        if board.is_game_over and candidate_tactical_seeds and not (stop_event is not None and stop_event.is_set()):
            self._admit_tactical_seeds(candidate_tactical_seeds)

        t_game_dur = time.perf_counter() - t_game_start
        print(f"⏱️ [Game Probe] {source_mode:12s} ({board_size:2d}x{board_size:2d}) | Total: {t_game_dur:5.2f}s | Moves: {n_moves:2d} | MCTS: {t_total_mcts:5.2f}s (LockWait: {t_total_lock_wait*1000:4.0f}ms, GPU: {t_total_gpu_fwd*1000:4.0f}ms, CPUSync: {t_total_cpu_sync*1000:4.0f}ms) | TSS: {t_total_tss*1000:4.1f}ms", flush=True)

        return {
            "states": game_states,
            "policies": game_policies,
            "values": game_values,
            "ownerships": game_ownerships,
            "future_ownerships": game_future_ownerships,
            "is_full_search": game_is_full_search,
            "policy_valid": game_policy_valid,
            "search_values": game_search_values,
            "length": len(game_states),
            "winner": winner,
            "source": source_mode,
        }

    def _admit_tactical_seeds(self, candidates):
        queue = self.tactical_seed_queue
        if queue is None:
            return
        buckets = {kind: [] for kind in ("forcing", "sleeping_three", "construct_two", "quiet")}
        for candidate in candidates:
            buckets[candidate[0]].append(candidate)
        for bucket in buckets.values():
            random.shuffle(bucket)
        # Reserve one slot for each hidden class and at most one truly quiet slot.
        # When a stratum is unavailable, use additional tactical (not quiet) rows.
        with self.novelty_lock:
            admitted = 0
            remainder = []

            def offer(grid, player):
                snapshot = GomokuBoard(grid.shape[0])
                snapshot.board = grid
                snapshot.current_player = player
                key = snapshot.get_canonical_hash()
                if key in self.seed_novelty_history:
                    return False
                queue.put_nowait((grid, player))
                self.seed_novelty_history[key] = True
                if len(self.seed_novelty_history) > 20000:
                    self.seed_novelty_history.popitem(last=False)
                return True

            try:
                for kind, quota in (("forcing", 2), ("sleeping_three", 1), ("construct_two", 1), ("quiet", 1)):
                    accepted = 0
                    for candidate in buckets[kind]:
                        _, grid, player = candidate
                        if accepted == quota:
                            if kind != "quiet":
                                remainder.append(candidate)
                            continue
                        if offer(grid, player):
                            accepted += 1
                            admitted += 1
                random.shuffle(remainder)
                for _, grid, player in remainder:
                    if admitted == 5:
                        break
                    admitted += offer(grid, player)
            except Full:
                pass

    def _sample_gaussian_2d(self, N: int) -> Tuple[int, int]:
        """
        Samples a 2D coordinate on an N x N board via Sharp Center-Decayed Gaussian with 5% uniform exploration:
        mu = (N-1)/2, sigma = max(1.2, N / 9.5).
        (On 15x15: Center 3x3 ~42%, Subcenter 7x7 ~50%, Outer 11x11 ~6%, Border ~2%).
        """
        center = (N - 1) / 2.0
        sigma = max(1.2, N / 9.5)
        y, x = np.mgrid[0:N, 0:N]
        dist_sq = (y - center) ** 2 + (x - center) ** 2
        probs = np.exp(-dist_sq / (2.0 * sigma * sigma))
        probs /= probs.sum()
        # 95% sharp gaussian + 5% uniform background exploration
        probs = 0.95 * probs + 0.05 * (1.0 / (N * N))
        flat_idx = np.random.choice(N * N, p=probs.flatten())
        return int(flat_idx // N), int(flat_idx % N)

    def _init_natural_opening(
        self,
        board: GomokuBoard,
        first_move_mode: str = "sharp_gaussian",
        min_moves: int = 1,
        max_moves: int = 8,
    ):
        """
        Pure-Algorithm Radial Multi-Distance Natural Opening Generator (Zero NN calls, Zero hardcoded tables):
        1. Move 1 (Black):
           - 'center_3x3': Randomly sampled from center 3x3 (C +- 1).
           - 'sharp_gaussian': Sampled from sharp 2D center-decayed Gaussian across full board.
        2. Moves 2..N (n_moves in [min_moves, max_moves]):
           - Randomly pick an existing stone as anchor.
           - Radiate along 8 directions / knight offsets with multi-distance weights:
             * d = 1 (contact / direct / diagonal link): 45%
             * d = 2 (1-gap jump / diagonal leap / knight move): 40%
             * d = 3 (2-gap jump / flank extension): 15%
           - Place legal alternating Black / White stones.
        """
        N = board.size
        C = N // 2
        n_moves = random.randint(min_moves, max_moves)

        # 1. First move (Black)
        if first_move_mode == "center_3x3":
            r1 = int(np.clip(C + np.random.randint(-1, 2), 0, N - 1))
            c1 = int(np.clip(C + np.random.randint(-1, 2), 0, N - 1))
        else:
            r1, c1 = self._sample_gaussian_2d(N)
        board.step(r1, c1)

        # Radial direction vectors (8 straight/diagonal + 8 knight moves)
        base_dirs = [
            (-1, 0), (1, 0), (0, -1), (0, 1),
            (-1, -1), (-1, 1), (1, -1), (1, 1),
        ]
        knight_offsets = [
            (-2, -1), (-2, 1), (-1, -2), (-1, 2),
            (1, -2), (1, 2), (2, -1), (2, 1),
        ]

        # 2. Moves 2..N: Progressive radial multi-distance sampling
        for _ in range(2, n_moves + 1):
            stone_coords = np.argwhere(board.board != GomokuBoard.EMPTY)
            if len(stone_coords) == 0:
                break

            placed = False
            for _retry in range(30):
                # Pick random existing stone as anchor
                anchor = stone_coords[np.random.randint(len(stone_coords))]
                ar, ac = int(anchor[0]), int(anchor[1])

                # Sample distance mode: d=1 (45%), d=2 (40%), d=3 (15%)
                r_dist = random.random()
                if r_dist < 0.45:
                    # Distance 1: adjacent contact (straight or diagonal)
                    dr, dc = random.choice(base_dirs)
                    nr, nc = ar + dr, ac + dc
                elif r_dist < 0.85:
                    # Distance 2: 1-gap jump or knight jump
                    if random.random() < 0.5:
                        dr, dc = random.choice(base_dirs)
                        nr, nc = ar + 2 * dr, ac + 2 * dc
                    else:
                        dr, dc = random.choice(knight_offsets)
                        nr, nc = ar + dr, ac + dc
                else:
                    # Distance 3: 2-gap jump / wide extension
                    dr, dc = random.choice(base_dirs)
                    nr, nc = ar + 3 * dr, ac + 3 * dc

                if 0 <= nr < N and 0 <= nc < N and board.board[nr, nc] == GomokuBoard.EMPTY:
                    board.step(nr, nc)
                    placed = True
                    break

            if not placed:
                # Fallback to any legal empty cell near anchor
                empty_cells = [
                    (r, c) for r in range(max(0, ar - 2), min(N, ar + 3))
                    for c in range(max(0, ac - 2), min(N, ac + 3))
                    if board.board[r, c] == GomokuBoard.EMPTY
                ]
                if empty_cells:
                    fr, fc = random.choice(empty_cells)
                    board.step(fr, fc)

    def _make_arena_opening(self, size, rng, stop_event=None):
        center = size // 2
        points = [(r, c) for r in range(max(0, center - 2), min(size, center + 3))
                  for c in range(max(0, center - 2), min(size, center + 3))]
        if len(points) < 5:
            return None
        solver = self.get_thread_tss_solver(size)
        for _ in range(64):
            if stop_event is not None and stop_event.is_set():
                return None
            board = GomokuBoard(size)
            for move in rng.sample(points, 5):
                board.step(*move)
            if board.is_game_over:
                continue
            bt, bth = opening_threat_counts(board.board, GomokuBoard.BLACK)
            wt, wth = opening_threat_counts(board.board, GomokuBoard.WHITE)
            if bth or wth or bt >= 2 or wt >= 2 or bt > wt + 1:
                continue
            for color in (GomokuBoard.BLACK, GomokuBoard.WHITE):
                solver.set_board(board.board.astype(np.int32), int(color))
                info = solver.get_parallel_candidates(int(color))
                if info["is_immediate_win"] or info["is_immediate_loss"] or len(info["moves"]):
                    break
            else:
                return board
        return None

    def evaluate_arena(self, board_size=15, sims=1200, champ_games=40, bot_games=40,
                       batch_k=16, eval_temperature=0.0, eval_lambda=1.0, stop_event=None,
                       sprt_elo0=0.0, sprt_elo1=50.0, opening_seed=None):
        """Play all requested opening pairs and apply an exact fixed-sample test."""
        if champ_games < 0 or bot_games < 0 or champ_games % 2 or bot_games % 2:
            raise ValueError("Arena game counts must be nonnegative even integers")
        champion = (BatchedMCGS(self.champion_model, self.encoder, self.device)
                    if self.champion_model is not None else None)

        def play_pairs(games, opponent, versus_bot):
            label = "Rapfi" if versus_bot else "historical champion"
            print(f"[Arena step {opening_seed}] vs {label}: starting {games} games", flush=True)
            counts = [0] * 5
            wins = draws = losses = 0
            for index in range(games // 2):
                if stop_event is not None and stop_event.is_set():
                    return None
                rng = (random.Random((opening_seed << 17) + 2 * index + versus_bot)
                       if opening_seed is not None else random)
                opening = self._make_arena_opening(board_size, rng, stop_event)
                if opening is None:
                    if stop_event is not None and stop_event.is_set():
                        return None
                    raise RuntimeError(f"Could not generate verified Arena opening {index + 1}")
                pair = 0
                outcomes = []
                for color in (1, -1):
                    game_no = 2 * index + len(outcomes) + 1
                    game_started = time.monotonic()
                    print(f"[Arena step {opening_seed}] vs {label} {game_no}/{games} candidate={'black' if color == 1 else 'white'} started", flush=True)
                    board = opening.copy()
                    self.mcts.clear_transposition_table()
                    opponent.clear_cache() if versus_bot else opponent.clear_transposition_table()
                    while not board.is_game_over:
                        if stop_event is not None and stop_event.is_set():
                            return None
                        if versus_bot and board.current_player != color:
                            move = opponent.select_move(board)
                        else:
                            engine = self.mcts if board.current_player == color else opponent
                            cancel_arg = {} if stop_event is None else {"stop_event": stop_event}
                            try:
                                policy, _, _, _ = engine.search(
                                    board, num_simulations=sims, temperature=eval_temperature,
                                    target_size=board_size, anneal_lambda=eval_lambda, batch_k=batch_k, **cancel_arg,
                                )
                            except SearchCancelled:
                                return None
                            move = divmod(self._choose_search_move(policy, eval_temperature), board_size)
                        board.step(*move)
                    if board.winner == color:
                        outcomes.append(2)
                        pair += 2
                    elif board.winner == 0:
                        outcomes.append(1)
                        pair += 1
                    else:
                        outcomes.append(0)
                    w, d, l = wins + outcomes.count(2), draws + outcomes.count(1), losses + outcomes.count(0)
                    print(f"[Arena step {opening_seed}] vs {label} {game_no}/{games} result={'LDW'[outcomes[-1]]} | W/D/L={w}/{d}/{l} | score={(w + 0.5*d)/game_no:.1%} | {time.monotonic()-game_started:.1f}s", flush=True)
                wins += outcomes.count(2)
                draws += outcomes.count(1)
                losses += outcomes.count(0)
                counts[pair] += 1
            return wins, draws, losses, counts

        # Both the candidate graph and the Rapfi protocol session are stateful.
        # A call borrows those pool-owned resources rather than destroying them.
        with self._arena_lock:
            heuristic = self.heuristic_bot
            if champion is None:
                print(f"[Arena step {opening_seed}] historical champion unavailable; match skipped", flush=True)
            if heuristic is None:
                print(f"[Arena step {opening_seed}] Rapfi unavailable; match skipped", flush=True)
            champ = play_pairs(champ_games, champion, False) if champion else (0, 0, 0, [0] * 5)
            if champ is None:
                return {"cancelled": True}
            bot = play_pairs(bot_games, heuristic, True) if bot_games and heuristic is not None else (0, 0, 0, [0] * 5)
            if bot is None:
                return {"cancelled": True}

        def score(result):
            wins, draws, losses, _ = result
            return (wins + 0.5 * draws) / max(1, wins + draws + losses)

        promotion = paired_randomization(champ[3])
        champ_score = score(champ)
        bot_score = score(bot)
        return {
            "winrate": champ_score if champion else bot_score,
            "composite_winrate": (0.5 * (champ_score + bot_score) if bot[0] + bot[1] + bot[2]
                                  else champ_score) if champion else bot_score,
            "is_champion_dethroned": champion is not None and promotion["decision"] == "accept_h1",
            "has_champion": champion is not None,
            "winrate_vs_champ": champ_score, "winrate_vs_bot": bot_score,
            "champ_wins": champ[0], "champ_draws": champ[1], "champ_losses": champ[2], "champ_total": sum(champ[:3]),
            "bot_wins": bot[0], "bot_draws": bot[1], "bot_losses": bot[2], "bot_total": sum(bot[:3]),
            "champ_pentanomial": champ[3], "bot_pentanomial": bot[3],
            "champion_test": promotion,
            "sprt": paired_sprt(champ[3], elo0=sprt_elo0, elo1=sprt_elo1),
        }
