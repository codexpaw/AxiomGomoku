"""
Unified Subspace Monte Carlo Graph Search (KillerMCGS) for Gomoku Solver AI.
Directly powered by Native C++23 DAG MCGS Engine (FastMCGSEngine) aligned 100% with Main Model PureMCGS.
Features:
- Native C++23 Struct-Pool DAG Search with 0 Python Object Overhead
- 64-Bit Zobrist Transposition DAG Merging (Transposed states merge to identical Graph Nodes)
- Dual Visit Tracking: N(u, a) on Edges, N(s) & W(s) on Shared State Nodes
- Subspace-Constrained 21-Channel Killer Transformer Evaluation Callback
- S-Curve Annealed Lifespan Prior Integration
"""

import os
from contextlib import nullcontext
import threading
from typing import Dict, Tuple, Optional
import numpy as np
import torch

from engine.gomoku_board import GomokuBoard
from engine.gomoku_cpp import FastBoard, FastMCGSEngine, SearchCancelled, genius_tss_ext
from mcgs.inference import search_forward
from runtime_config import precision
from model.killer_feature_encoder import KillerFeatureEncoder
from model.killer_net import GomokuKillerNet



class _WeightsChangedDuringSearch(RuntimeError):
    pass


class KillerMCGS:
    """
    Unified High-Performance Subspace MCGS Search Engine.
    Powered by Native C++23 FastMCGSEngine with 64-bit Zobrist DAG deduplication.
    """
    def __init__(
        self,
        model: GomokuKillerNet,
        device: torch.device,
        c_puct: float = 1.5,
        virtual_loss: int = 3,
        model_lock: Optional[threading.Lock] = None,
        batch_infer=None,
        root_proof_ms: float = 100.0,
    ):
        self.model = model
        self.device = torch.device(device) if isinstance(device, str) else device
        self.c_puct = c_puct
        self.virtual_loss = virtual_loss
        self.model_lock = model_lock or threading.Lock()
        self.batch_infer = batch_infer
        self.root_proof_ms = root_proof_ms
        self.autocast_dtype = precision(self.device)
        self.last_proof = None
        self._tree_revision = None
        self.lock = threading.Lock()
        self.encoder = KillerFeatureEncoder()
        self.tss_solver_cache: Dict[int, genius_tss_ext.GeniusPastimeSolver] = {}
        self.guide_solver_cache: Dict[int, genius_tss_ext.GeniusPastimeSolver] = {}
        self.proof_guide_evals = min(8, max(0, int(os.environ.get("GOMOKU_PROOF_GUIDE_EVALS", "0"))))
        self.cpp_engine = FastMCGSEngine(puct=self.c_puct, virtual_loss=self.virtual_loss)
        self.winning_continuation = genius_tss_ext.WinningContinuation()
        self.carried_proof = False

    def clear_transposition_table(self):
        """Clears transposition cache in C++ engine between games."""
        with self.lock:
            self.cpp_engine.reset()
            self.winning_continuation.clear()

    def get_tss_solver(self, size: int) -> genius_tss_ext.GeniusPastimeSolver:
        if size not in self.tss_solver_cache:
            self.tss_solver_cache[size] = genius_tss_ext.GeniusPastimeSolver(size)
        return self.tss_solver_cache[size]

    def get_guide_solver(self, size: int) -> genius_tss_ext.GeniusPastimeSolver:
        if size not in self.guide_solver_cache:
            self.guide_solver_cache[size] = genius_tss_ext.GeniusPastimeSolver(size)
        return self.guide_solver_cache[size]

    def search(self, board: GomokuBoard, num_simulations: int = 1400, temperature: float = 1.0,
               anneal_lambda: float = 1.0, batch_k: int = 16, *,
               stop_event=None, root_exploration: bool = False) -> Tuple[np.ndarray, np.ndarray, int]:
        def check_stop():
            if stop_event is not None and stop_event.is_set():
                raise SearchCancelled("MCGS search cancelled")

        check_stop()
        raw = getattr(self.model, "_orig_mod", self.model)
        def version():
            revision = getattr(raw, "_search_revision", None)
            return revision if revision is not None else tuple(p._version for p in raw.parameters())

        def attempt(frozen=False):
            check_stop()
            revision = version()
            if revision != self._tree_revision:
                self.cpp_engine.reset(keep_proofs=True)
                self._tree_revision = revision
            def check_revision():
                if version() != revision:
                    raise _WeightsChangedDuringSearch
            result, used_nn = self._search(
                board, num_simulations, temperature, anneal_lambda, batch_k,
                check_revision=check_revision, model_locked=frozen,
                **({} if stop_event is None else {"stop_event": stop_event}),
                **({"root_exploration": True} if root_exploration else {}),
            )
            check_stop()
            if used_nn:
                check_revision()
            return result

        with self.lock:
            for _ in range(2):
                try:
                    return attempt()
                except _WeightsChangedDuringSearch:
                    self.cpp_engine.reset(keep_proofs=True)
                    self._tree_revision = None
            with self.model_lock:
                return attempt(frozen=True)

    def _search(
        self,
        board: GomokuBoard,
        num_simulations: int = 1400,
        temperature: float = 1.0,
        anneal_lambda: float = 1.0,
        batch_k: int = 16,
        *, check_revision, model_locked: bool = False, stop_event=None, root_exploration: bool = False,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, int], bool]:
        """
        Executes Specialized Subspace MCGS Search powered by Native C++23 FastMCGSEngine.
        Returns:
            outcome_probs: np.ndarray of shape (3,) [P(WIN), P(LOSS), P(NONE)]
            policy_probs: np.ndarray of shape (N*N,) strictly 0.0 on illegal points
            best_move: 1D integer index of the selected best move
        """
        if board.rule != "freestyle":
            raise ValueError(
                f"KillerMCGS only supports 'freestyle' rule, got '{board.rule}'; use genius_tss_ext.search_rules for standard/renju."
            )
        self.last_proof = None
        self.carried_proof = False
        N = board.size
        player = int(board.current_player)
        fast_board = FastBoard(N)
        fast_board.set_board(board.board, player)
        # Imported boards may not have Python's terminal flag set. Determine
        # the outcome from the native board, before proof reuse or inference.
        if fast_board.is_game_over:
            winner = fast_board.winner
            self.last_proof = 2 if winner == 0 else (0 if winner == player else 1)
            outcome = np.zeros(3, dtype=np.float32)
            outcome[self.last_proof] = 1.0
            self.winning_continuation.clear()
            return (outcome, np.zeros(N * N, dtype=np.float32), -1), False

        # 1. 根节点调用现有算杀器限定时间（100ms）
        solver = self.get_tss_solver(N)
        tss_res = self.winning_continuation.resume(board.board, player)
        self.carried_proof = tss_res.status == genius_tss_ext.TSSStatus.TSS_WIN
        graph_move = -1 if self.carried_proof else self.cpp_engine.follow_win(fast_board)
        if graph_move >= 0:
            self.carried_proof = True
            self.last_proof = 0
            policy = np.zeros(N * N, dtype=np.float32)
            policy[graph_move] = 1.0
            return (np.array([1.0, 0.0, 0.0], dtype=np.float32), policy, graph_move), False
        if not self.carried_proof and self.root_proof_ms > 0:
            solver.set_board(board.board, player)
            tss_res = solver.solve(current_player=player, limit_ms=self.root_proof_ms)
            if tss_res.status == genius_tss_ext.TSSStatus.TSS_WIN and getattr(tss_res, "proof", None) is not None:
                self.winning_continuation.remember(board.board, player, tss_res)

        if tss_res.status == genius_tss_ext.TSSStatus.TSS_WIN and tss_res.best_move >= 0:
            self.last_proof = 0
            win_m = tss_res.best_move
            outcome = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            policy = np.zeros(N * N, dtype=np.float32)
            policy[win_m] = 1.0
            return (outcome, policy, win_m), False

        if tss_res.status == genius_tss_ext.TSSStatus.TSS_LOSS and tss_res.best_move >= 0:
            self.last_proof = 1
            loss_m = tss_res.best_move
            outcome = np.array([0.0, 1.0, 0.0], dtype=np.float32)
            policy = np.zeros(N * N, dtype=np.float32)
            policy[loss_m] = 1.0
            return (outcome, policy, loss_m), False

        # 2. 算杀器未分出胜负（TSS_NONE / TSS_TIMEOUT）：运行神经网络与 MCGS 图搜索
        if stop_event is not None and stop_event.is_set():
            raise SearchCancelled("MCGS search cancelled")
        feat, _, _ = self.encoder.encode(board, solver, target_size=N)

        valid_moves = np.flatnonzero(feat[7].reshape(-1) > 0.5).tolist()
        if not valid_moves:
            outcome = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            policy = np.zeros(N * N, dtype=np.float32)
            return (outcome, policy, -1), False

        # 构建候选子空间掩码与神经网络前向推理
        cand_mask = torch.zeros((1, N * N), dtype=torch.bool)
        cand_mask[0, valid_moves] = True
        feat_cpu = torch.from_numpy(feat).unsqueeze(0)
        infer_net = getattr(self.model, '_orig_mod', self.model)

        if self.batch_infer is not None and not model_locked:
            check_revision()
            outputs = self.batch_infer.submit(feat_cpu, cand_mask, full_board=True, ownership=False)
            check_revision()
            root_prediction = torch.cat((outputs["policy_probs"][0].float(),
                                         outputs["outcome_probs"][0].float())).numpy()
        else:
            feat_t = feat_cpu.to(self.device)
            cand_mask_dev = cand_mask.to(self.device)
            with (nullcontext() if model_locked else self.model_lock):
                check_revision()
                with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=self.autocast_dtype, enabled=self.device.type == "cuda"):
                    outputs = search_forward(infer_net, feat_t, cand_mask_dev, self.autocast_dtype, tactical=True, to_host=True)
                    root_prediction = torch.cat((outputs["policy_probs"][0].float(),
                                                 outputs["outcome_probs"][0].float())).cpu().numpy()
        nn_policy, outcome_probs = root_prediction[:-3], root_prediction[-3:]

        if stop_event is not None and stop_event.is_set():
            raise SearchCancelled("MCGS search cancelled")
        if self.proof_guide_evals:
            guide_solver = self.get_guide_solver(N)
            def guide(grid, side):
                if side == board.current_player and np.array_equal(grid, board.board):
                    return nn_policy.tolist(), float(outcome_probs[0])
                branch = GomokuBoard(N)
                branch.board = grid
                branch.current_player = side
                features, _, _ = self.encoder.encode(branch, guide_solver, target_size=N)
                inp_cpu = torch.from_numpy(features).unsqueeze(0)
                mask = (features[7] > 0.5).reshape(1, -1)
                mask_cpu = torch.from_numpy(mask)
                if self.batch_infer is not None and not model_locked:
                    check_revision()
                    prediction = self.batch_infer.submit(inp_cpu, mask_cpu, full_board=True, ownership=False)
                    check_revision()
                    packed = torch.cat((prediction["policy_probs"][0].float(), prediction["outcome_probs"][0, :1].float()))
                else:
                    inp = inp_cpu.to(self.device)
                    candidate_mask = mask_cpu.to(self.device)
                    with (nullcontext() if model_locked else self.model_lock), torch.inference_mode(), torch.autocast(
                        device_type="cuda", dtype=self.autocast_dtype, enabled=self.device.type == "cuda"
                    ):
                        check_revision()
                        prediction = search_forward(infer_net, inp, candidate_mask, self.autocast_dtype, tactical=True, to_host=True)
                        packed = torch.cat((prediction["policy_probs"][0].float(), prediction["outcome_probs"][0, :1].float())).cpu()
                return packed[:-1].tolist(), float(packed[-1].item())

            guided = solver.solve_dfpn_guided(board.current_player, 23, 20.0, -1, self.proof_guide_evals, guide)
            if guided.status == genius_tss_ext.TSS_WIN and guided.best_move >= 0:
                if getattr(guided, "proof", None) is not None:
                    self.winning_continuation.remember(board.board, player, guided)
                self.last_proof = 0
                policy = np.zeros(N * N, dtype=np.float32)
                policy[guided.best_move] = 1.0
                return (np.array([1.0, 0.0, 0.0], dtype=np.float32), policy, guided.best_move), False

        # 归一化先验概率
        prior_probs = np.zeros(N * N, dtype=np.float32)
        prior_probs[valid_moves] = nn_policy[valid_moves]
        p_sum = prior_probs.sum()
        if p_sum > 1e-7:
            prior_probs /= p_sum
        else:
            prior_probs[valid_moves] = 1.0 / len(valid_moves)

        # 调用 C++23 FastMCGSEngine 运行动态图搜索推演
        cand_mask_u8 = np.zeros(N * N, dtype=np.uint8)
        cand_mask_u8[valid_moves] = 1

        def eval_callback(batch_feat_cpu, batch_mask_cpu):
            check_revision()
            if self.batch_infer is not None and not model_locked:
                out = self.batch_infer.submit(batch_feat_cpu, batch_mask_cpu, full_board=True, ownership=False)
                check_revision()
                pol = out["policy_probs"].float()
                out_p = out["outcome_probs"].float()
                val = out_p[:, 0] - out_p[:, 1]
            else:
                b_feat = batch_feat_cpu.to(self.device, non_blocking=True)
                b_mask = batch_mask_cpu.to(self.device, non_blocking=True)
                with (nullcontext() if model_locked else self.model_lock):
                    check_revision()
                    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=self.autocast_dtype, enabled=self.device.type == "cuda"):
                        infer_net = getattr(self.model, '_orig_mod', self.model)
                        out = search_forward(infer_net, b_feat, b_mask, self.autocast_dtype, tactical=True, to_host=True)
                        pol = out["policy_probs"].float()
                        out_p = out["outcome_probs"].float()
                        val = out_p[:, 0] - out_p[:, 1]
                        if pol.is_cuda:
                            packed = torch.cat((pol.flatten(), val)).cpu()
                            pol = packed[:pol.numel()].view_as(pol)
                            val = packed[pol.numel():]
            return pol.contiguous(), val.contiguous()

        stop = {} if stop_event is None else {"should_stop": stop_event.is_set}
        # Exploration is opt-in for data generation only; Arena and interactive
        # calls retain their old deterministic priors by default.
        exploration = ({"root_exploration": True, "prior_blend": min(0.85, anneal_lambda)}
                       if root_exploration else {})
        probs_list, root_val, raw_best_move = self.cpp_engine.search_subspace(
            fast_board,
            num_simulations,
            temperature,
            cand_mask_u8,
            prior_probs.astype(np.float32),
            batch_k,
            eval_callback,
            float(outcome_probs[0] - outcome_probs[1]),
            **stop, **exploration,
        )
        action_probs = np.asarray(probs_list, dtype=np.float32)
        proven = self.cpp_engine.root_proof()
        if proven == 0:  # Proven::Draw, never inferred from a numeric Q.
            self.last_proof = 2
        elif proven == -1 or (proven == 1 and self.cpp_engine.stats()["proof_available"]):
            self.last_proof = 0 if proven == 1 else 1

        best_move = raw_best_move if raw_best_move >= 0 else (int(np.argmax(action_probs)) if np.any(action_probs > 0) else -1)

        # Q already includes the network evaluation. Preserve as much of the
        # predicted draw mass as Q allows, and keep P(win) - P(loss) equal to Q.
        q = float(np.clip(root_val, -1.0, 1.0))
        draw = 1.0 if proven == 0 else min(float(outcome_probs[2]), 1.0 - abs(q))
        outcome = np.array([(1.0 - draw + q) * 0.5, (1.0 - draw - q) * 0.5, draw], dtype=np.float32)
        return (outcome, action_probs, best_move), True
