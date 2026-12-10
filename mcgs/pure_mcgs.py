"""
High-Performance Pure Monte Carlo Graph Search (MCGS / DAG Search) Engine for Gomoku.
Features:
- Native C++23 Struct-Pool DAG MCGS Engine (Zero Python Object Overhead)
- 64-Bit Zobrist Transposition DAG Merging (Transposed states merge to identical Graph Nodes)
- Dual Visit Tracking: N(u, a) on Edges, N(s) & W(s) on Shared State Nodes
- KataGo-style DAG Value Backpropagation
- Rule-Complete 1-2 Ply Instant Win / Forced Block Tactical Cutoff
- Batched GPU Inference with Virtual Loss & 1D FlashAttention Callback
"""

from contextlib import nullcontext
import threading
import time
from typing import Dict, Tuple, Optional
import numpy as np
import torch

from engine.gomoku_board import GomokuBoard
from engine.gomoku_cpp import FastBoard, FastMCGSEngine, SearchCancelled
from mcgs.inference import pack_cuda_search_outputs, search_forward
from runtime_config import precision
from model.feature_encoder import GomokuFeatureEncoder
from model.board_features import main_tail_offset
from model.gomoku_transformer import KataGoGomokuNet


class MCGSNode:
    """Represents a lightweight state node handle in the MCTS/MCGS tree for C++ subtree reuse."""
    __slots__ = (
        'parent', 'move', 'player', 'children', 'visit_count',
        'value_sum', 'prior', 'is_expanded', '_cpp_node_idx'
    )

    def __init__(self, parent: Optional['MCGSNode'] = None, move: Optional[Tuple[int, int]] = None, player: int = 1, prior: float = 0.0):
        self.parent = parent
        self.move = move
        self.player = player
        self.children: Dict[Tuple[int, int], MCGSNode] = {}
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.prior: float = prior
        self.is_expanded: bool = False
        self._cpp_node_idx: int = -1



class _WeightsChangedDuringSearch(RuntimeError):
    pass


class PureMCGS:
    """
    Batched MCGS (Monte Carlo Graph Search) search engine powered by Native C++23 DAG Kernel.
    Treats the search space as a Directed Acyclic Graph (DAG) with full Zobrist state deduplication.
    Zero Python object allocation overhead during graph traversal and simulation.
    """
    def __init__(
        self,
        model: KataGoGomokuNet,
        encoder: GomokuFeatureEncoder,
        device: torch.device,
        c_puct: float = 1.5,
        dirichlet_alpha: float = 0.3,
        dirichlet_eps: float = 0.25,
        virtual_loss: int = 3,
        discount_gamma: float = 1.0,
        model_lock: Optional[threading.Lock] = None,
        mlh_weight: float = 0.05,
        draw_utility: float = 0.0,
        batch_infer=None,
        root_proof_ms: float = 100.0,
    ):
        self.model = model
        self.encoder = encoder
        self.device = torch.device(device) if isinstance(device, str) else device
        self.c_puct = c_puct
        self.dirichlet_alpha = dirichlet_alpha
        self.dirichlet_eps = dirichlet_eps
        self.virtual_loss = virtual_loss
        self.discount_gamma = discount_gamma
        self.model_lock = model_lock or threading.Lock()
        self.mlh_weight = float(mlh_weight)
        self.draw_utility = float(draw_utility)
        self.batch_infer = batch_infer
        self.tactical_expert = None
        self._last_root_player = None
        self.autocast_dtype = precision(self.device)
        self.weight_version = None
        self.lock = threading.Lock()
        self._reset_requested = threading.Event()

        # Native C++23 Fast DAG MCGSEngine
        raw = getattr(self.model, "_orig_mod", self.model)
        # Older native extensions and third-party evaluators retain the ten planes.
        compact = (getattr(raw, "live_input_channels", 0) == 6
                   and hasattr(FastBoard, "encode_compact_planes"))
        feature_opts = {"compact_main_features": True} if compact else {}
        self.cpp_engine = FastMCGSEngine(puct=self.c_puct, virtual_loss=self.virtual_loss,
                                        discount_gamma=self.discount_gamma, root_proof_ms=root_proof_ms,
                                        **feature_opts)

    def clear_transposition_table(self):
        """Clears transposition cache in C++ engine between games."""
        with self.lock:
            self.cpp_engine.reset()

    def request_transposition_clear(self):
        self._reset_requested.set()

    def _apply_requested_reset(self):
        if self._reset_requested.is_set():
            self._reset_requested.clear()
            self.cpp_engine.reset(keep_proofs=True)

    def _search_snapshot(self, board, fast_board, target_size, ownership, run):
        raw = getattr(self.model, "_orig_mod", self.model)
        tracked = hasattr(raw, "_search_revision")
        expert = getattr(self, "tactical_expert", None)
        expert_revision = None if expert is None else expert.revision

        def version():
            weights = raw._search_revision if tracked else tuple(p._version for p in raw.parameters())
            return weights if expert_revision is None else (weights, expert_revision)

        def attempt(*, frozen=False):
            current = version()
            if (current != self.weight_version or
                    (self.draw_utility != 0.0 and board.current_player != self._last_root_player)):
                self.cpp_engine.reset(keep_proofs=True)
                self.weight_version = current
            self._last_root_player = board.current_player
            kwargs = {"model_locked": True} if frozen else {}
            callback, *probes = self._make_eval_callback(
                board, fast_board, target_size, need_ownership=ownership, **kwargs,
            )
            advisor = None if expert is None else expert.session(board.size, target_size)

            def evaluate(features, mask, root=False):
                result = callback(features, mask)
                if advisor is None:
                    return result
                return (*result, advisor(features, mask, root))

            def consistent_callback(features, mask, root=False):
                if version() != current:
                    raise _WeightsChangedDuringSearch
                result = evaluate(features, mask, root)
                if version() != current:
                    raise _WeightsChangedDuringSearch
                return result

            selected = evaluate if frozen else consistent_callback
            if advisor is not None:
                selected._tactical_expert = True
            result = run(selected)
            if version() != current:
                raise _WeightsChangedDuringSearch
            return result, probes

        for _ in range(2):
            try:
                return attempt()
            except _WeightsChangedDuringSearch:
                self.cpp_engine.reset(keep_proofs=True)
                self.weight_version = None
        # Bounded retry without mixing targets from different model versions.
        # The last attempt uses direct inference; a batch worker would need
        # the snapshot lock and deadlock while the caller waits.
        with self.model_lock:
            return attempt(frozen=True)

    def _make_eval_callback(
        self, board: GomokuBoard, fast_board, eff_target_size: int, need_ownership: bool = False, *, model_locked: bool = False
    ):
        size = board.size
        t_lock_wait_total = [0.0]
        t_gpu_fwd_total = [0.0]
        t_cpu_sync_total = [0.0]
        eval_calls = [0]
        root_ownership = [None]
        canonical = fast_board.canonical_transform() if need_ownership else 0
        canonical_stones = None
        if need_ownership:
            own = board.board == board.current_player
            opposing = board.board == -board.current_player

            def orient(grid):
                if canonical & 4:
                    grid = grid.T
                if canonical & 2:
                    grid = grid[::-1, :]
                if canonical & 1:
                    grid = grid[:, ::-1]
                return grid

            canonical_stones = np.stack((orient(own), orient(opposing)))
        offset = (eff_target_size - size) // 2
        area = slice(offset, offset + size)
        root_is_black = board.current_player == GomokuBoard.BLACK

        def eval_callback(batch_feat_cpu, batch_mask_cpu):
            eval_calls[0] += 1
            want_ownership = need_ownership and eval_calls[0] == 1 and np.array_equal(
                batch_feat_cpu[0, :2, area, area].numpy(), canonical_stones,
            )
            if self.batch_infer is not None and not want_ownership and not model_locked:
                t_fwd_start = time.perf_counter()
                outputs = self.batch_infer.submit(
                    batch_feat_cpu, batch_mask_cpu, full_board=eff_target_size == size, ownership=False,
                )
                t_gpu_fwd_total[0] += time.perf_counter() - t_fwd_start
            else:
                batch_feat = batch_feat_cpu.to(self.device, non_blocking=True)
                batch_mask = batch_mask_cpu.to(self.device, non_blocking=True)
                t_lock_start = time.perf_counter()
                with (nullcontext() if model_locked else self.model_lock):
                    t_lock_wait_total[0] += time.perf_counter() - t_lock_start
                    t_fwd_start = time.perf_counter()
                    with torch.inference_mode(), torch.autocast(
                        device_type="cuda", dtype=self.autocast_dtype, enabled=self.device.type == "cuda"
                    ):
                        infer_net = getattr(self.model, '_orig_mod', self.model)
                        outputs = search_forward(
                            infer_net, batch_feat, batch_mask, self.autocast_dtype,
                            full_board=eff_target_size == size, ownership=want_ownership, to_host=True,
                        )
                        t_gpu_fwd_total[0] += time.perf_counter() - t_fwd_start
                        if outputs["policy_probs"].is_cuda:
                            t_sync_start = time.perf_counter()
                            # An eager fallback still needs one transfer under
                            # model_lock; captured outputs already live on CPU.
                            outputs = pack_cuda_search_outputs(outputs)
                            t_cpu_sync_total[0] += time.perf_counter() - t_sync_start

            t_sync_start = time.perf_counter()
            policy = outputs["policy_probs"].float()
            raw_v = outputs["value"].float().flatten()
            value = raw_v
            mlh = outputs.get("moves_left_fraction")
            if mlh is not None and self.mlh_weight > 0.0:
                value = value + self.mlh_weight * raw_v * (0.5 - mlh.float().flatten())
            wdl = outputs.get("wdl_probs")
            if wdl is not None and self.draw_utility != 0.0:
                turn_plane = main_tail_offset(batch_feat_cpu.shape[1])
                is_root = (batch_feat_cpu[:, turn_plane, offset, offset] > 0.5) == root_is_black
                sign = torch.where(is_root, 1.0, -1.0).to(device=value.device, dtype=torch.float32)
                value = value + sign * self.draw_utility * wdl.float()[:, 1]
            value = value.clamp(-1.0, 1.0)
            if want_ownership:
                pred = outputs["ownership"][0].float().cpu().numpy().reshape(eff_target_size, eff_target_size)[area, area]
                if canonical & 1:
                    pred = pred[:, ::-1]
                if canonical & 2:
                    pred = pred[::-1, :]
                if canonical & 4:
                    pred = pred.T
                root_ownership[0] = pred
            t_cpu_sync_total[0] += time.perf_counter() - t_sync_start
            return (policy, value)

        return eval_callback, eval_calls, t_lock_wait_total, t_gpu_fwd_total, t_cpu_sync_total, root_ownership


    def search(
        self,
        board: GomokuBoard,
        num_simulations: int = 1400,
        temperature: float = 1.0,
        add_dirichlet_noise: bool = False,
        target_size: Optional[int] = None,
        root_node: Optional[MCGSNode] = None,
        anneal_lambda: float = 1.0,
        batch_k: int = 16,
        need_ownership: bool = False,
        *, stop_event=None,
    ) -> Tuple[np.ndarray, float, np.ndarray, MCGSNode]:
        """
        Executes parallel batched MCGS DAG simulations using native C++ struct pool with 0 Python object overhead.
        """
        if board.rule != "freestyle":
            raise ValueError(
                f"PureMCGS only supports 'freestyle' rule, got '{board.rule}'; "
                "use genius_tss_ext.search_rules for standard/renju."
            )
        if stop_event is not None and stop_event.is_set():
            raise SearchCancelled("MCGS search cancelled")
        stop = {} if stop_event is None else {"should_stop": stop_event.is_set}
        with self.lock:
            self._apply_requested_reset()
            size = board.size
            eff_target_size = target_size or size
            fast_board = FastBoard(size)
            fast_board.set_board(board.board, int(board.current_player))
            reuse_idx = getattr(root_node, '_cpp_node_idx', -1) if root_node is not None else -1

            def run(callback):
                return self.cpp_engine.search(
                    fast_board, num_simulations, temperature, add_dirichlet_noise,
                    self.dirichlet_alpha, self.dirichlet_eps, eff_target_size,
                    callback, reuse_idx, anneal_lambda, batch_k, **stop,
                )

            result, probes = self._search_snapshot(board, fast_board, eff_target_size, need_ownership, run)
            eval_calls, t_lock_wait_total, t_gpu_fwd_total, t_cpu_sync_total, root_ownership = probes
            probs_list, root_val, best_move, best_child_idx, child_moves, child_indices = result
            action_probs = np.asarray(probs_list, dtype=np.float32)
            ownership_map = root_ownership[0] if root_ownership[0] is not None else board.get_ownership()

            self.last_probe = {
                "eval_calls": eval_calls[0],
                "t_lock_wait": t_lock_wait_total[0],
                "t_gpu_fwd": t_gpu_fwd_total[0],
                "t_cpu_sync": t_cpu_sync_total[0],
            }

            res_root = MCGSNode(parent=None, move=None, player=-board.current_player)
            res_root._cpp_node_idx = -1
            # Populate lightweight Python children wrappers to support Subgraph Reuse
            if child_moves is not None and child_indices is not None:
                for m, c_idx in zip(child_moves, child_indices):
                    r, c = m // size, m % size
                    c_node = MCGSNode(parent=res_root, move=(r, c), player=board.current_player)
                    c_node._cpp_node_idx = c_idx
                    res_root.children[(r, c)] = c_node
            res_root.is_expanded = True
            return action_probs, float(root_val), ownership_map, res_root

    def search_gumbel(
        self,
        board: GomokuBoard,
        num_simulations: int = 20,
        max_considered: int = 16,
        target_size: Optional[int] = None,
        anneal_lambda: float = 1.0,
        batch_k: int = 16,
        need_ownership: bool = False,
        *, stop_event=None,
    ) -> Tuple[np.ndarray, float, np.ndarray, MCGSNode]:
        """Low-simulation Gumbel AlphaZero root planning with monotone policy improvement."""
        if board.rule != "freestyle":
            raise ValueError(
                f"PureMCGS.search_gumbel only supports 'freestyle' rule, got '{board.rule}'; "
                "use genius_tss_ext.search_rules for standard/renju."
            )
        if stop_event is not None and stop_event.is_set():
            raise SearchCancelled("MCGS search cancelled")
        stop = {} if stop_event is None else {"should_stop": stop_event.is_set}
        with self.lock:
            self._apply_requested_reset()
            size = board.size
            eff_target_size = target_size or size
            fast_board = FastBoard(size)
            fast_board.set_board(board.board, int(board.current_player))

            def run(callback):
                return self.cpp_engine.search_gumbel(
                    fast_board, num_simulations, max_considered, eff_target_size, callback,
                    50.0, 0.1, anneal_lambda, batch_k, **stop,
                )

            result, probes = self._search_snapshot(board, fast_board, eff_target_size, need_ownership, run)
            eval_calls, t_lock_wait_total, t_gpu_fwd_total, t_cpu_sync_total, root_ownership = probes
            probs_arr, root_val, selected_move = result
            self.last_probe = {
                "selected_move": selected_move,
                "eval_calls": eval_calls[0],
                "t_lock_wait": t_lock_wait_total[0],
                "t_gpu_fwd": t_gpu_fwd_total[0],
                "t_cpu_sync": t_cpu_sync_total[0],
            }
            res_root = MCGSNode(parent=None, move=None, player=-board.current_player)
            return np.asarray(probs_arr, dtype=np.float32), float(root_val), (
                root_ownership[0] if root_ownership[0] is not None else board.get_ownership()
            ), res_root
