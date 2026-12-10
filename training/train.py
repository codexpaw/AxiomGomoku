"""
Comprehensive Zero-Padding 1D Packed Training Loop for KataGo Gomoku AI.
Features:
- FP16 Mixed Precision Training (torch.autocast + GradScaler)
- FlashAttention-2 Varlen Non-Causal Backend
- Real-Time Gradient Vanishing & Exploding Monitor Probe (梯度消失/爆炸监控)
- Multi-Task Loss (Policy Cross-Entropy + Value MSE + Ownership MSE)
- Curriculum Progression (9x9 -> 15x15)
- Periodic Arena Evaluation against Heuristic Bot
"""

import os
import time
import math
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from collections import deque
import warnings
warnings.filterwarnings("ignore", message=".*Mismatch dtype between input and weight.*")
from pathlib import Path
from typing import Optional, Dict, Any
import torch
import torch.nn.functional as F
import torch.optim as optim

if hasattr(torch, "_inductor"):
    import torch._inductor.config
    torch._inductor.config.max_autotune = False
    torch._inductor.config.max_autotune_gemm = False

from model.feature_encoder import GomokuFeatureEncoder
from model.gomoku_transformer import KataGoGomokuNet
from training.replay_buffer import ReplayBuffer
from training.opponent_pool import OpponentPool
from training.curriculum_manager import CurriculumManager
from model.spatial_readout import occupancy_and_color_loss
from training.persistence import (
    checkpoint_round_state, load_checkpoint_data, model_sync_pairs, optimizer_layout_matches, promote_torch, save_json, save_torch,
)
from training.precision_guard import skip_nonfinite_update
from training.learning_rate import round_warmup, round_lr_factor
from training.packed_forward import make_packed_training_forward, warm_packed_training_forward
from mcgs.inference import BatchInferenceServer
from runtime_config import annealed_policy_weight, precision, project_path, startup_inference_lock


def value_targets(wdl, root_q, from_deep_search):
    """Use root Q as a partial teacher for nonsolved value targets."""
    q = root_q.clamp(-1, 1)
    q_valid = from_deep_search & torch.isfinite(root_q) & (q.abs() < 0.999)
    win = (1 - wdl[:, 1]) * (1 + torch.where(q_valid, q, 0)) * 0.5
    teacher = torch.stack((win, wdl[:, 1], 1 - wdl[:, 1] - win), dim=1)
    return torch.where(q_valid[:, None], 0.75 * wdl + 0.25 * teacher, wdl)


class ArenaCancellation:
    """Observe training shutdown and cancellation of a superseded evaluation."""

    def __init__(self, training_stop, evaluation_stop):
        self.training_stop = training_stop
        self.evaluation_stop = evaluation_stop

    def is_set(self):
        return self.training_stop.is_set() or self.evaluation_stop.is_set()


class GomokuTrainer:
    def __init__(
        self,
        save_dir: Optional[str] = None,
        hidden_size: int = 256,
        num_layers: int = 12,
        num_heads: int = 8,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        compile_enabled: bool = True,
        optimizer_type: str = "adamw",
        steps_per_game: int = 1,
        device: Optional[torch.device] = None,
        fast_sims: int = 20,
        deep_sims: int = 1400,
        eval_sims: int = 1200,
        full_search_prob: float = 0.10,
        warmup_samples: int = 1024,
        source_mode: str = "auto",
        eval_device: Optional[str] = None,
        eval_champ_games: int = 40,
        eval_bot_games: int = 40,
        eval_board_size: Optional[int] = None,
        killer_eval_puzzles: int = 151,
        killer_eval_sims: Optional[int] = None,
        killer_eval_suite: Optional[Path] = None,
        self_play_workers: Optional[int] = None,
        keep_champions: int = 5,
        local_stem: bool = False,
        muon_lr: Optional[float] = None,
    ):
        self.save_dir = Path(save_dir) if save_dir is not None else project_path("GOMOKU_CHECKPOINT_DIR", "checkpoints")
        self.fast_sims = fast_sims
        self.deep_sims = deep_sims
        self.eval_sims = eval_sims
        self.eval_champ_games = eval_champ_games
        self.eval_bot_games = eval_bot_games
        if eval_board_size is not None and not 5 <= eval_board_size <= 25:
            raise ValueError("eval_board_size must be in [5, 25]")
        self.eval_board_size = eval_board_size
        self.killer_eval_puzzles = killer_eval_puzzles
        self.killer_eval_sims = eval_sims if killer_eval_sims is None else killer_eval_sims
        self.killer_eval_suite = (Path(killer_eval_suite) if killer_eval_suite is not None else
                                  project_path("GOMOKU_KILLER_EVAL_SUITE", "build/positions151"))
        self.keep_champions = keep_champions
        self.full_search_prob = full_search_prob
        self.warmup_samples = warmup_samples
        self.source_mode = source_mode
        self.eval_device = torch.device(eval_device if eval_device is not None else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.save_dir.mkdir(parents=True, exist_ok=True)
        if isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device or (torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.self_play_workers = self_play_workers if self_play_workers is not None else (2 if self.device.type == "cuda" else 1)
        if not 1 <= self.self_play_workers <= 16:
            raise ValueError("self-play worker count must be in [1, 16]")
        self.killer_workers = 2 if self.device.type == "cuda" else 1
        self.autocast_dtype = precision(self.device)
        self.lr = lr
        self.muon_lr = lr if muon_lr is None else muon_lr
        if not math.isfinite(self.muon_lr) or self.muon_lr < 0:
            raise ValueError("Muon learning rate must be non-negative and finite")
        self.weight_decay = weight_decay
        self.optimizer_type = optimizer_type
        self.compile_enabled = compile_enabled

        print(f"🎮 Initializing Gomoku AI Engine on device: {self.device}")

        # Model & Feature Encoder
        self.encoder = GomokuFeatureEncoder()
        self.raw_model = KataGoGomokuNet(
            in_channels=10,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            local_stem=local_stem,
        ).to(self.device)

        self.model = self.raw_model


        self.optimizer = self._new_optimizer()
        self.scheduler = None

        self.scaler = torch.amp.GradScaler("cuda", enabled=self.autocast_dtype == torch.float16)

        # Dedicated Inference Shadow Model for Background Workers (0 Lock / 0 Autograd Version Conflict!)
        self.infer_model = KataGoGomokuNet(
            in_channels=10,
            hidden_size=hidden_size,
            num_layers=num_layers,
            num_heads=num_heads,
            local_stem=local_stem,
        ).to(self.device)
        self.infer_model.load_state_dict(self.raw_model.state_dict(), strict=True)
        self.infer_model.eval()
        self.infer_model._search_revision = 0
        self._infer_sync_pairs = model_sync_pairs(self.infer_model, self.raw_model)
        for p in self.infer_model.parameters():
            p.requires_grad = False

        # Training Components
        self.replay_buffer = ReplayBuffer(capacity=200000)
        buf_file = self.save_dir / "replay_buffer.pt"
        if buf_file.exists():
            n_loaded = self.replay_buffer.load_from_disk(str(buf_file))
            if n_loaded > 0:
                deep, fast = self.replay_buffer.pool_sizes()
                print(f"📦 Restored {n_loaded:,} replay buffer samples from {buf_file.name} (Deep: {deep:,}, Fast: {fast:,})")

        self.opponent_pool = OpponentPool(self.infer_model, self.encoder, self.device)
        self.batch_infer = (
            BatchInferenceServer(self.infer_model, self.device, self.autocast_dtype, self.opponent_pool.model_lock)
            if (self.device.type == "cuda" and self.self_play_workers > 1) else None
        )
        self.opponent_pool.batch_infer = self.batch_infer
        self.opponent_pool.mcts.batch_infer = self.batch_infer
        self.curriculum = CurriculumManager(start_size=9, final_size=19, winrate_threshold=0.50)

        # Metrics Log
        self.log_file = self.save_dir / "training_metrics.json"
        self.metrics_history = []
        if self.log_file.exists():
            try:
                with open(self.log_file, "r", encoding="utf-8") as f:
                    self.metrics_history = json.load(f)
            except Exception:
                self.metrics_history = []
        self.latest_arena_winrate = 0.0
        self.latest_champ_winrate = 0.0
        self.latest_composite_winrate = 0.0
        self.current_anneal_lambda = 0.05
        self.round_retraining = False
        self.teacher_revision = None

        # Main pacing is per game. Tactical pacing is per fresh replay batch.
        self.pacing_lock = threading.Lock()
        self.pacing_cond = threading.Condition(self.pacing_lock)
        self.steps_per_game = max(1, int(steps_per_game))
        self.training_step_credits = 0
        self.killer_fresh_samples = 0
        self.killer_credit_batch_size = 32
        self.total_games_generated = 0
        self._worker_error = None
        self.stop_event = threading.Event()

        # Decoupled Killer AI Components (Balanced 40/30/30 Sub-buffers, Seed Queue, Rollout Pool & Trainer)
        import queue
        from training.killer_replay_buffer import KillerReplayBuffer
        from training.killer_trainer import KillerTrainer
        from training.train_killer import KillerOpponentPool
        from model.killer_feature_encoder import KillerFeatureEncoder

        self.tactical_seed_queue = queue.Queue(maxsize=2000)
        self.opponent_pool.set_tactical_seed_queue(self.tactical_seed_queue)

        self.killer_buffer = KillerReplayBuffer(max_capacity=50000)
        self.killer_trainer = KillerTrainer(
            save_dir=str(self.save_dir / "killer"), device=self.device, compile_enabled=compile_enabled,
            optimizer_type=optimizer_type, lr=lr, muon_lr=self.muon_lr, keep_champions=keep_champions,
        )
        self.killer_pool = KillerOpponentPool(
            model=self.killer_trainer.infer_model,
            encoder=KillerFeatureEncoder(),
            buffer=self.killer_buffer,
            device=self.device,
            num_simulations=deep_sims,
            seed_queue=self.tactical_seed_queue,
            curriculum=self.curriculum,
        )
        self.killer_batch_infer = (
            BatchInferenceServer(
                self.killer_trainer.infer_model, self.device, self.killer_trainer.autocast_dtype,
                self.killer_pool.model_lock, tactical=True,
            ) if (self.device.type == "cuda" and self.killer_workers > 1) else None
        )
        self.killer_pool.batch_infer = self.killer_batch_infer
        self.last_k_metrics: Optional[Dict[str, float]] = None
        k_buf_file = self.save_dir / "killer" / "killer_buffer.pt"
        if k_buf_file.exists():
            k_loaded = self.killer_buffer.load_from_disk(str(k_buf_file))
            if k_loaded > 0:
                print(f"🗡️ Restored {k_loaded:,} Killer AI replay buffer samples (WIN: {len(self.killer_buffer.win_buffer)}, LOSS: {len(self.killer_buffer.loss_buffer)}, NONE: {len(self.killer_buffer.none_buffer)}, Policy: {len(self.killer_buffer.policy_buffer)})")

    def _new_optimizer(self):
        if self.optimizer_type == "muon" and self.device.type == "cuda":
            from training.muon import MuonAdamWCompoundOptimizer
            return MuonAdamWCompoundOptimizer(
                self.raw_model, muon_lr=self.muon_lr, adamw_lr=self.lr,
                muon_wd=self.weight_decay, adamw_wd=self.weight_decay,
                momentum=0.95, ns_steps=5,
            )
        return optim.AdamW(
            self.raw_model.parameters(), lr=self.lr, weight_decay=self.weight_decay, betas=(0.9, 0.999),
        )

    def grant_training_credits(self, num_games: int = 1):
        """Thread-safe credit issuance whenever a self-play game finishes."""
        with self.pacing_cond:
            self.total_games_generated += num_games
            self.training_step_credits += num_games * self.steps_per_game
            self.pacing_cond.notify_all()

    def grant_killer_samples(self, count: int):
        with self.pacing_cond:
            self.killer_fresh_samples = min(2 * self.killer_credit_batch_size, self.killer_fresh_samples + count)

    def acquire_killer_credit(self) -> bool:
        batch = self.killer_credit_batch_size
        with self.pacing_cond:
            if self.killer_fresh_samples < batch or not self.killer_buffer.is_ready_for_training(batch):
                return False
            self.killer_fresh_samples -= batch
            return True

    def acquire_training_credit(self) -> bool:
        """Thread-safe credit acquisition for 1 training step. Blocks with 0 CPU overhead until credit available."""
        with self.pacing_cond:
            self.pacing_cond.wait_for(lambda: self.training_step_credits > 0 or self.stop_event.is_set())
            if self._worker_error is not None:
                raise RuntimeError("Background self-play worker failed; training stopped") from self._worker_error
            if self.stop_event.is_set():
                return False
            self.training_step_credits -= 1
            self.pacing_cond.notify_all()
            return True

    def _run_background_worker(self, target, *args):
        """Deliver producer failures to the training thread instead of waiting forever for credits."""
        try:
            target(*args)
        except Exception as error:
            with self.pacing_cond:
                self._worker_error = error
                self.stop_event.set()
                self.pacing_cond.notify_all()

    def _monitor_and_clip_gradients(self, *, collect_names: bool = True) -> Dict[str, Any]:
        """True per-parameter norms; one normal-path device-to-host transfer."""
        named = [(name, p.grad.detach()) for name, p in self.model.named_parameters() if p.grad is not None]
        if not named:
            return dict(total_grad_norm=0.0, min_grad_norm=0.0, max_grad_norm=0.0,
                        vanishing_count=0, vanishing_layers=[])
        grads = [g for _, g in named]
        target = grads[0].device
        foreach = (hasattr(torch, "_foreach_norm") and
                   all(g.layout == torch.strided and g.device == target and g.dtype == grads[0].dtype
                       for g in grads))
        if foreach and grads[0].dtype in (torch.float32, torch.float64):
            norms = torch.stack(torch._foreach_norm(grads, 2.0))
        else:
            norms = torch.stack([
                torch.linalg.vector_norm(g if g.dtype == torch.float64 else g.float()).to(target)
                for g in grads
            ])
        vanishing = norms < 1e-6
        values = torch.stack([torch.linalg.vector_norm(norms), norms.min(), norms.max(),
                              vanishing.sum().to(norms.dtype)]).cpu().tolist()
        total, lo, hi, count = values
        if math.isfinite(total) and total > 1.0:
            scale = 1.0 / (total + 1e-6)
            if foreach and hasattr(torch, "_foreach_mul_"):
                torch._foreach_mul_(grads, scale)
            else:
                for grad in grads:
                    grad.mul_(scale)
        return dict(total_grad_norm=total, min_grad_norm=lo, max_grad_norm=hi,
                    vanishing_count=int(count),
                    vanishing_layers=[n for (n, _), v in zip(named, vanishing.cpu().tolist()) if v] if count and collect_names else [])

    def _async_self_play_worker(self, worker_id: int):
        """Background Worker Thread: Continuously generates multi-source games and pushes to Replay Buffer."""
        while not self.stop_event.is_set():
            with self.pacing_cond:
                self.pacing_cond.wait_for(
                    lambda: self.training_step_credits < 8 * self.steps_per_game or self.stop_event.is_set(),
                )
                if self.stop_event.is_set():
                    return
            cur_step = getattr(self, 'current_step_num', 0)
            current_board_size, game_stage, is_retrain, allow_bot = self.curriculum.sample_game_settings(cur_step)
            cur_lambda = getattr(self, 'current_anneal_lambda', 0.0)
            cur_prog = getattr(self, 'current_train_progress', 0.0)
            game_data = self.opponent_pool.generate_game(
                board_size=current_board_size,
                source_mode=self.source_mode,
                fast_sims=self.fast_sims,
                deep_sims=self.deep_sims,
                full_search_prob=self.full_search_prob,
                anneal_lambda=cur_lambda,
                allow_bot_learning=allow_bot,
                batch_k=16,
                stop_event=self.stop_event,
                progress=cur_prog,
                is_retraining=is_retrain,
            )
            if self.stop_event.is_set() or game_data is None:
                break
            self.replay_buffer.push_game(
                game_data["states"],
                game_data["policies"],
                game_data["values"],
                game_data["ownerships"],
                board_size=current_board_size,
                augment=True,
                is_full_search=game_data.get("is_full_search", None),
                future_ownerships=game_data.get("future_ownerships", None),
                policy_valid=game_data.get("policy_valid"),
                search_values=game_data.get("search_values"),
            )
            self.curriculum.record_game(board_size=current_board_size, game_stage=game_stage)
            self.grant_training_credits(1)

    def _async_killer_worker(self):
        """Background Worker Thread: Continuously rolls out tactical seeds with 1400-sim MCGS."""
        import queue
        while not self.stop_event.is_set():
            try:
                seed = self.tactical_seed_queue.get(timeout=0.05)
            except queue.Empty:
                continue
            count = self.killer_pool.generate_single_game(stop_event=self.stop_event, seed=seed)
            self.grant_killer_samples(count)

    def _set_training_progress(self, step: int, round_step: int, round_total: int, retraining: bool):
        self.current_step_num = step
        self.current_train_progress = min(1.0, float(round_step) / max(1, round_total))
        self.current_anneal_lambda = annealed_policy_weight(self.current_train_progress, retraining)

    def train_epoch(
        self,
        total_steps: int = 1000,
        batch_size: int = 32,
        steps_per_game: Optional[int] = None,
        eval_interval: int = 2000,
    ):
        """Runs the complete self-play + zero-padding 1D packed gradient update loop with FP16."""
        self.killer_credit_batch_size = batch_size
        if steps_per_game is not None:
            self.steps_per_game = max(1, int(steps_per_game))
        print("=" * 115)
        print("🚀 Starting KataGo-Style Gomoku Zero-Padding Packed Training Pipeline (FlashAttention-2)")
        print(f"   Max Board: {self.curriculum.final_size}x{self.curriculum.final_size} | "
              f"Curriculum Start: {self.curriculum.start_size}x{self.curriculum.start_size} | "
              f"Device: {self.device}")
        print("=" * 115)

        self.packed_forward = make_packed_training_forward(
            self.raw_model, self.device, self.compile_enabled, batch_size, top_left_readouts=True,
        )
        self.killer_trainer.configure_packed_forward(batch_size)
        if self.compile_enabled and self.device.type == "cuda":
            print(f"Inductor enabled for both packed training forwards (batch capacity {max(2, batch_size)}).")

        best_winrate = 0.0
        start_time = time.time()
        last_grad_info = {"total_grad_norm": 0.0, "min_grad_norm": 0.0, "max_grad_norm": 0.0, "vanishing_count": 0}
        resumed_step = 0
        is_interrupted_run = False
        saved_round_total = total_steps
        saved_round_curr = 0

        # Check for checkpoint resumption: prioritize latest_model.pt, fallback to best_model.pt
        ckpt_to_resume = None
        if (self.save_dir / "latest_model.pt").exists():
            ckpt_to_resume = "latest_model.pt"
        elif (self.save_dir / "best_model.pt").exists():
            ckpt_to_resume = "best_model.pt"

        if ckpt_to_resume is not None:
            ckpt_info = self.load_checkpoint(ckpt_to_resume)
            resumed_step = ckpt_info["step"]
            best_winrate = ckpt_info.get("winrate", 0.0)
            saved_round_total, saved_round_curr, is_training_completed, is_interrupted_run = (
                checkpoint_round_state(ckpt_info, total_steps)
            )
        else:
            ckpt_info = {}
            is_training_completed = False
            is_interrupted_run = False
            saved_round_total = total_steps
            saved_round_curr = 0

        # Check if best_model.pt exists to initialize baseline best_winrate
        best_ckpt_file = self.save_dir / "best_model.pt"
        if best_ckpt_file.exists():
            try:
                b_ckpt = load_checkpoint_data(best_ckpt_file)
                best_winrate = max(best_winrate, float(b_ckpt.get("winrate", 0.0)))
            except Exception as e:
                print(f"⚠️ Warning loading best_model winrate: {e}")

        if resumed_step == 0:
            # 场景 1: 【全新从零开练】(Step 0 开始的新模型) -> 0% NN-Prior 起步, 0% -> 100% S曲线退火
            is_completed_restart = False
            self.round_retraining = False
            curr_target_total = total_steps
            saved_round_curr = 0
            final_target_step = total_steps
            print(f"🚀 Starting Brand New Training Round (0 -> {total_steps} steps)")
            print(f"📈 NN-Prior: 5% -> 100% (S-curve Anneal over {total_steps} steps)\n")
        elif is_interrupted_run:
            # 场景 2: 【中途断点续训】(当前训练未完成，无论 Ctrl+C 还是中断恢复，无缝顺延当前轮次进度，绝不加 50%！)
            is_completed_restart = False
            self.round_retraining = ckpt_info.get("round_retraining", False)
            curr_target_total = saved_round_total
            remaining_steps = curr_target_total - saved_round_curr
            final_target_step = resumed_step + remaining_steps
            print(f"🔄 Resuming Incomplete Training Run @ Step {resumed_step} (Round Progress: {saved_round_curr}/{curr_target_total})")
            print("📈 NN-Prior continuing smoothly from historical timeline (NO reset, NO 50% offset!)\n")
        elif not is_training_completed:
            # Weights-only checkpoints (including best_model.pt) don't carry
            # a training schedule. Global step is an offset, not round progress.
            is_completed_restart = True
            self.round_retraining = bool(ckpt_info.get("round_retraining", False))
            curr_target_total = total_steps
            saved_round_curr = 0
            final_target_step = resumed_step + total_steps
            print(f"Starting a new {total_steps}-step round from {ckpt_to_resume} @ Step {resumed_step}")
        else:
            # 场景 3: 【一次训练完整结束后的再训练】(上一轮已 100% 跑满正常结束，开启新一轮加训) -> NN-Prior 从 50% 起步过渡到 100%
            is_completed_restart = True
            self.round_retraining = True
            curr_target_total = total_steps
            saved_round_curr = 0
            final_target_step = resumed_step + total_steps
            self.curriculum.start_retraining()
            print(f"🌟 Starting New Training Round on Completed Model (+{total_steps} steps | Base: {resumed_step} steps)")
            print("🔄 Retraining Mature Phase: Self-play mixes all boards from 9x9 to 19x19 (30% each for 15x15 and 19x19).")
            print(f"📈 NN-Prior: 50% -> 100% (S-curve Anneal over new {total_steps} steps)\n")

        # Main round identity derives from global step minus progress, not the
        # command's requested steps. It is stable through interruption/resume.
        self.teacher_revision = None
        self.opponent_pool.tactical_expert = None
        teacher_disabled_at_start = (is_interrupted_run and "teacher_revision" in ckpt_info and
                                     ckpt_info["teacher_revision"] is None)
        if self.round_retraining and not teacher_disabled_at_start:
            from mcgs.tactical_expert import TacticalExpert, freeze_teacher
            base = resumed_step - saved_round_curr if is_interrupted_run else resumed_step
            snapshot = freeze_teacher(self.save_dir, base,
                                      ckpt_info.get("teacher_revision") if is_interrupted_run else None)
            if snapshot is not None:
                from engine import mcgs_fast_ext
                if getattr(mcgs_fast_ext, "TACTICAL_EXPERT_ABI", 0) != 1:
                    raise RuntimeError("Rebuild mcgs_fast_ext: this extension does not support the round teacher")
                self.opponent_pool.tactical_expert = TacticalExpert(snapshot, self.save_dir, self.device)
                self.teacher_revision = snapshot["revision"]
            else:
                print("[Killer teacher] No trained checkpoint available; native proofs and main search remain active.",
                      flush=True)

        warmup_steps = round_warmup(curr_target_total)
        for group in self.optimizer.param_groups:
            group["initial_lr"] = group["lr"] = group.get("base_lr", self.lr)

        def lr_lambda(curr_step: int):
            return round_lr_factor(curr_step, curr_target_total, warmup_steps)

        self.scheduler = optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda=lr_lambda)
        saved_scheduler = ckpt_info.get("scheduler_state_dict")
        if saved_scheduler is not None and not is_completed_restart:
            self.scheduler.last_epoch = saved_scheduler["last_epoch"]
            for group in self.optimizer.param_groups:
                group["lr"] = group["initial_lr"] * lr_lambda(self.scheduler.last_epoch)

        if self.killer_trainer is not None:
            self.killer_trainer.configure_scheduler(
                curr_target_total, is_completed_restart=is_completed_restart, main_elapsed=saved_round_curr,
            )

        # Restore weights, curriculum, schedules and credits BEFORE generating
        # any new replay samples. Both progress consumers use the current round.
        self._set_training_progress(resumed_step, saved_round_curr, curr_target_total, self.round_retraining)
        if resumed_step < final_target_step and len(self.replay_buffer) < self.warmup_samples:
            print(f"Populating replay to {self.warmup_samples:,} positions")
            while len(self.replay_buffer) < self.warmup_samples:
                current_board_size = self.curriculum.sample_board_size()
                game_data = self.opponent_pool.generate_game(
                    board_size=current_board_size, source_mode=self.source_mode,
                    fast_sims=self.fast_sims, deep_sims=self.deep_sims, full_search_prob=self.full_search_prob,
                    anneal_lambda=self.current_anneal_lambda,
                    allow_bot_learning=self.curriculum.is_warmup_active(resumed_step),
                    batch_k=16, stop_event=self.stop_event,
                    progress=self.current_train_progress,
                    is_retraining=self.curriculum.is_retraining,
                )
                if game_data is None:
                    # Warmup may stop before the main worker finalizer exists.
                    self.opponent_pool.close()
                    return
                self.replay_buffer.push_game(
                    game_data["states"], game_data["policies"], game_data["values"], game_data["ownerships"],
                    board_size=current_board_size, augment=True,
                    is_full_search=game_data.get("is_full_search"),
                    future_ownerships=game_data.get("future_ownerships"),
                    policy_valid=game_data.get("policy_valid"),
                    search_values=game_data.get("search_values"),
                )
                self.curriculum.record_game(board_size=current_board_size)
                self.grant_training_credits(1)
        print(f"✅ Buffer ready with {len(self.replay_buffer):,} augmented states.")

        if (resumed_step < final_target_step and self.compile_enabled and self.device.type == "cuda"
                and not self.stop_event.is_set()):
            with startup_inference_lock:
                print("Warming up main model training graph.")
                warm_packed_training_forward(
                    self.packed_forward, self.raw_model, self.device, self.autocast_dtype, batch_size,
                )
                if self.stop_event.is_set():
                    return
                print("Warming up tactical model training graph.")
                warm_packed_training_forward(
                    self.killer_trainer.packed_forward, self.killer_trainer.raw_model, self.device,
                    self.killer_trainer.autocast_dtype, batch_size, tactical=True,
                )
                print("Both training graphs warmed up.")

        # 2. Launch Background Self-Play Workers (Dual-Stream Producer-Consumer Architecture)
        num_workers = self.self_play_workers
        workers = [
            threading.Thread(target=self._run_background_worker,
                             args=(self._async_self_play_worker, w_id), daemon=True)
            for w_id in range(num_workers)
        ]
        killer_threads = [
            threading.Thread(target=self._run_background_worker,
                             args=(self._async_killer_worker,), daemon=True)
            for _ in range(self.killer_workers)
        ]
        has_saved = False
        last_updated_step = resumed_step
        arena = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arena") if eval_interval else None
        assessment = None
        evaluation_stop = threading.Event()
        final_evaluation_stop = threading.Event()
        replay_io = ThreadPoolExecutor(max_workers=1, thread_name_prefix="replay-save")
        replay_write = None

        def _flush_replays():
            self.replay_buffer.save_to_disk(str(self.save_dir / "replay_buffer.pt"))
            self.killer_buffer.save_to_disk(str(self.save_dir / "killer" / "killer_buffer.pt"))

        def _save_state_on_exit(reason: str, is_completed: bool = False):
            nonlocal has_saved
            if has_saved:
                return
            self.stop_event.set()
            with self.pacing_cond:
                self.pacing_cond.notify_all()
            for worker in workers:
                worker.join()
            replay_io.shutdown(wait=True)
            if replay_write is not None:
                try:
                    replay_write.result()
                except Exception as error:
                    print(f"Replay autosave failed; retrying final save: {error!r}")
            print("\n" + "=" * 80)
            print(f"💾 [{reason}] Gracefully saving current training state at Step {last_updated_step}...")
            saved_run_step = last_updated_step - (resumed_step - saved_round_curr if is_interrupted_run else resumed_step)
            _flush_replays()
            self.killer_trainer.save_checkpoint("killer_net_latest.pt")
            # Mark the main round committed only after dependent snapshots/replays are durable.
            self.save_checkpoint("latest_model.pt", last_updated_step, best_winrate, round_total_steps=curr_target_total, round_curr_step=saved_run_step, is_interrupted=(not is_completed), is_training_completed=is_completed)
            self._save_metrics_log()
            print(f"💾 Saved {len(self.replay_buffer):,} main + {len(self.killer_buffer):,} Killer AI samples safely to disk.")
            print("✅ You can resume training anytime with: python run_train.py --mode train")
            print("=" * 80 + "\n")
            has_saved = True

        if resumed_step < final_target_step:
            print(f"⚡ Launching {num_workers} Async Self-Play Producer Thread + {self.killer_workers} Killer MCGS Workers...\n")
            workers.extend(killer_threads)
            for worker in workers:
                worker.start()
        else:
            workers = []

        try:
            step = resumed_step
            start_time = time.perf_counter()
            speed_window = deque([(start_time, 0.)], maxlen=21)
            credit_wait = 0.
            for step in range(resumed_step + 1, final_target_step + 1):
                # Calculate current run step at the very beginning of the loop
                curr_run_step = step - (resumed_step - saved_round_curr if is_interrupted_run else resumed_step)
                self._set_training_progress(step, curr_run_step, curr_target_total, self.round_retraining)

                # Automatic 3-Stage Progress Milestones (0.8% -> Stage 2, 2% -> Stage 3)
                new_stage = self.curriculum.update_progress(self.current_train_progress, current_step=step)
                if new_stage == 2:
                    print("\n🎓 [Curriculum 0.8% Milestone] Automatically switched from 9x9 -> 15x15 standard competition board (Stage 2)!\n")
                elif new_stage == 3:
                    print("\n🌌 [Curriculum 2% Milestone] Automatically switched to Stage 3 (KataGo Multi-Scale: 30% 19x19 + 30% 15x15 + 40% 9..18)!\n")

                # Each optimizer update consumes one credit from completed main games.
                credit_started = time.perf_counter()
                acquired = self.acquire_training_credit()
                credit_wait += time.perf_counter() - credit_started
                if not acquired:
                    break

                current_board_size = self.curriculum.current_size

                # 1. Zero-Padding 1D Packed Gradient Update with FP16 Autocast (GPU Full Speed)
                self.model.train()
                packed_batch = self.replay_buffer.sample_packed_batch(batch_size=batch_size, device=self.device)

                self.optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type="cuda", dtype=self.autocast_dtype, enabled=self.device.type == "cuda"):
                    # Zero-padding packed forward
                    outputs = self.packed_forward(
                        board_features=packed_batch["board_features"],
                        cu_seqlens=packed_batch["cu_seqlens"],
                        grid_y=packed_batch["grid_y"],
                        grid_x=packed_batch["grid_x"],
                        sample_indices=packed_batch["sample_indices"],
                        max_seqlen=packed_batch["max_seqlen"],
                    )

                    pred_logits_packed = outputs["policy_logits_packed"]
                    pred_next_shape_loc_packed = outputs["next_shape_loc_packed"]

                    target_policies_packed = packed_batch["target_policies_packed"]
                    target_future_ownerships_packed = packed_batch.get("target_future_ownerships_packed", None)
                    target_next_shape_locs_packed = packed_batch.get("target_next_shape_locs_packed", None)
                    target_next_shape_masks = packed_batch.get("target_next_shape_masks", None)

                    # 1. Policy Loss: Pure GPU Vectorized Variable-Length Segmented Cross-Entropy (0 Host Syncs, 0 Python Loops)
                    sample_indices = packed_batch["sample_indices"]
                    cu_seqlens = packed_batch["cu_seqlens"]
                    B = cu_seqlens.shape[0] - 1
                    target_policy_masks = packed_batch.get("target_policy_masks", None)
                    logits_f = pred_logits_packed.float()

                    # Vectorized Log-Sum-Exp per sample
                    max_logits = torch.full((B,), -float('inf'), device=self.device, dtype=torch.float32)
                    max_logits.scatter_reduce_(0, sample_indices, logits_f, reduce='amax')

                    shifted = logits_f - max_logits[sample_indices]
                    exp_shifted = torch.exp(shifted)
                    sum_exp = torch.zeros(B, device=self.device, dtype=torch.float32)
                    sum_exp.scatter_add_(0, sample_indices, exp_shifted)
                    log_sum_exp = torch.log(sum_exp.clamp(min=1e-8)) + max_logits

                    log_softmax_packed = logits_f - log_sum_exp[sample_indices]
                    token_ce = -(target_policies_packed.float() * log_softmax_packed)

                    sample_ce = torch.zeros(B, device=self.device, dtype=torch.float32)
                    sample_ce.scatter_add_(0, sample_indices, token_ce)

                    sample_masks = torch.ones_like(sample_ce)
                    if target_policy_masks is not None:
                        sample_masks.zero_()
                        sample_masks.scatter_reduce_(0, sample_indices, target_policy_masks.float(), reduce='amax')
                    target_probs = target_policies_packed.float()
                    neg_entropy = torch.zeros_like(sample_ce)
                    neg_entropy.scatter_add_(0, sample_indices, target_probs * target_probs.clamp(min=1e-8).log())
                    surprise = (sample_ce.detach() + neg_entropy).clamp(0, 2)
                    weights = sample_masks * (1 + 0.25 * surprise)
                    policy_loss = (sample_ce * weights).sum() / weights.sum().clamp(min=1.0)

                    value_target = value_targets(
                        packed_batch["target_wdl"], packed_batch["target_aux"][:, 1],
                        packed_batch["search_wdl_mask"] & packed_batch["target_aux_mask"][:, 1].bool()
                    )
                    value_loss = F.cross_entropy(outputs["wdl_logits"].float(), value_target)
                    predicted_aux = torch.stack((outputs["moves_left_fraction"], outputs["search_value"]), dim=1)
                    aux_errors = F.smooth_l1_loss(predicted_aux, packed_batch["target_aux"], reduction="none")
                    aux_mask = packed_batch["target_aux_mask"]
                    auxiliary_loss = (aux_errors * aux_mask).sum() / aux_mask.sum().clamp(min=1)

                    target_maps = target_future_ownerships_packed.float()
                    features = packed_batch["board_features"]
                    if features.ndim != 2:
                        features = features[sample_indices, :, packed_batch["grid_y"], packed_batch["grid_x"]]
                    unknown_cell = (features[:, 0] <= .5) & (features[:, 1] <= .5)
                    occ_loss = occupancy_and_color_loss(outputs["future_fill_logits_packed"],
                        outputs["future_color_logits_packed"], target_maps[:, :3], unknown_cell)
                    terminal_loss = F.binary_cross_entropy_with_logits(
                        outputs["terminal_ownership_logits_packed"].float(), (target_maps[:, 3:4] + 1.) * .5)
                    ownership_loss = (3 * occ_loss + terminal_loss) / 4

                    # 4. Next Shape Spatial Location Loss: Spatial Heatmap BCE (Masked: 仅限对手下一步为1400深搜局面)
                    if target_next_shape_locs_packed is not None and target_next_shape_masks is not None:
                        enabled = target_next_shape_masks[sample_indices].float()
                        target_shape = target_next_shape_locs_packed.float()
                        shape_logits = pred_next_shape_loc_packed.float()
                        # Heatmap labels include occupied stones supporting the next shape.
                        # Balance two strata without mistaking this head for the move policy.
                        by_stratum = []
                        for stratum in (unknown_cell, ~unknown_cell):
                            mask_shape = enabled * stratum
                            pos = (target_shape * mask_shape).sum()
                            neg = mask_shape.sum() - pos
                            pos_weight = (neg / pos.clamp_min(1)).clamp(1, 32)
                            raw = F.binary_cross_entropy_with_logits(shape_logits, target_shape,
                                reduction="none", pos_weight=pos_weight)
                            weights = mask_shape * (1 + (pos_weight - 1) * target_shape)
                            by_stratum.append((raw * mask_shape).sum() / weights.sum().clamp_min(1))
                        next_shape_loc_loss = sum(by_stratum) / 2
                    else:
                        next_shape_loc_loss = torch.tensor(0.0, device=self.device)

                    # Total Multi-Task Loss with Balanced Weights
                    total_loss = (
                        policy_loss
                        + 1.2 * value_loss
                        + 0.8 * ownership_loss
                        + 0.3 * next_shape_loc_loss
                        + 0.2 * auxiliary_loss
                    )

                # Numerical Safety Check
                if not torch.isfinite(total_loss):
                    print(f"⚠️ Warning: Encountered NaN/Inf loss at Step {step}, skipping update.")
                    self.optimizer.zero_grad()
                    continue

                # Scaled Backward
                self.scaler.scale(total_loss).backward()
                self.scaler.unscale_(self.optimizer)

                # Gradient Vanishing / Exploding Monitor
                last_grad_info = self._monitor_and_clip_gradients(collect_names=False)
                if math.isnan(last_grad_info["total_grad_norm"]) or math.isinf(last_grad_info["total_grad_norm"]):
                    print(f"⚠️ Warning: Encountered NaN/Inf gradients at Step {step}, skipping update.")
                    skip_nonfinite_update(self.optimizer, self.scaler)
                    continue

                # Optimizer Step
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.scheduler.step()
                last_updated_step = step

                # Periodically sync latest weights to inference shadow model & retire stale TT cache (Thread-Safe)
                if step % 20 == 0:
                    with self.opponent_pool.model_lock:
                        with torch.no_grad():
                            raw_infer = getattr(self.infer_model, '_orig_mod', self.infer_model)
                            for dst, src in self._infer_sync_pairs:
                                dst.copy_(src)
                            raw_infer.rope_2d._cached_tables.clear()
                            if self.device.type == "cuda":
                                torch.cuda.current_stream(self.device).synchronize()
                            raw_infer._search_revision += 1
                    with self.killer_pool.model_lock:
                        copied = self.killer_trainer.sync_infer_model()
                        if copied and self.device.type == "cuda":
                            torch.cuda.current_stream(self.device).synchronize()
                if step % 200 == 0:
                    self.opponent_pool.clear_all_transposition_tables()
                    if replay_write is None or replay_write.done():
                        if replay_write is not None:
                            try:
                                replay_write.result()
                            except Exception as error:
                                print(f"Replay autosave failed; retrying: {error!r}")
                        replay_write = replay_io.submit(_flush_replays)

                # Real-Time Step-by-Step Training Log (每一轮训练实时详尽打印)
                small_count = last_grad_info["vanishing_count"]
                with torch.no_grad():
                    loss_total, loss_p, loss_v, loss_own, loss_loc = torch.stack((
                        total_loss, policy_loss, value_loss, ownership_loss, next_shape_loc_loss,
                    )).cpu().tolist()
                now = time.perf_counter()
                elapsed = now - start_time
                speed_window.append((now, credit_wait))
                measured_steps = len(speed_window) - 1
                window_sec = max(1e-4, now - speed_window[0][0])
                steps_per_sec = measured_steps / window_sec
                wait_share = min(1., max(0., (credit_wait - speed_window[0][1]) / window_sec))
                eta_sec = (final_target_step - step) / max(1e-4, steps_per_sec)
                eta_text = f"{eta_sec / 60:.1f}m" if measured_steps == 20 else "sampling"

                deep_buffer_size, fast_buffer_size = self.replay_buffer.pool_sizes()
                k_w = len(self.killer_buffer.win_buffer)
                k_l = len(self.killer_buffer.loss_buffer)
                k_n = len(self.killer_buffer.none_buffer)
                k_p = len(self.killer_buffer.policy_buffer)
                k_total = k_w + k_l + k_n + k_p
                if self.last_k_metrics is not None:
                    killer_status_str = f"🗡️ Killer: [Step {self.killer_trainer.step_count:4d} | Buf: {k_total:,} (W:{k_w} L:{k_l} N:{k_n} P:{k_p}) | Loss: {self.last_k_metrics['loss_total']:.3f} (OutAcc:{self.last_k_metrics['outcome_acc']:.0%})]"
                else:
                    killer_status_str = f"Killer replay: {k_total} positions (W:{k_w} L:{k_l} N:{k_n} P:{k_p})"

                print(
                    f"Step [{step:5d} | Run: {curr_run_step:4d}/{curr_target_total:4d}] "
                    f"Stage {self.curriculum.stage} ({current_board_size}x{current_board_size}) | "
                    f"Loss: {loss_total:.4f} (P:{loss_p:.2f}, V:{loss_v:.2f}, Own:{loss_own:.2f}, Loc:{loss_loc:.2f}) | "
                    f"Grad: {last_grad_info['total_grad_norm']:.3f} (tensors <1e-6: {small_count}) | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.2e} | "
                    f"NN-Prior: {self.current_anneal_lambda * 100:.1f}% | "
                    f"Games: {self.total_games_generated:,} | Buffer: {len(self.replay_buffer)} [Deep: {deep_buffer_size} | Fast: {fast_buffer_size}] | "
                    f"{killer_status_str} | "
                    f"Credits: {self.training_step_credits} | Recent ({measured_steps} steps): {steps_per_sec:.2f} steps/s | CreditWait: {wait_share:.0%} | ETA at this rate: {eta_text}"
                )

                # At most one tactical update per main step. Credits require a
                # batch's worth of new boards or newly verified evidence.
                if self.acquire_killer_credit():
                    k_batch = self.killer_buffer.sample_packed_batch(batch_size=batch_size, device=self.device)
                    k_metrics = self.killer_trainer.train_step(k_batch, main_round_step=curr_run_step)
                    updated_killer = k_metrics is not None and not k_metrics.get("skipped", False)
                    if updated_killer:
                        self.last_k_metrics = k_metrics
                    if updated_killer and self.killer_trainer.step_count % 5 == 0:
                        print(f"🗡️  [Killer AI Step #{self.killer_trainer.step_count:4d}] | "
                              f"Buffer: {k_total:,} (WIN={len(self.killer_buffer.win_buffer)}, LOSS={len(self.killer_buffer.loss_buffer)}, NONE={k_n}, Policy={k_p}) | "
                              f"Loss: {k_metrics['loss_total']:.4f} (Outcome: {k_metrics['loss_outcome']:.4f}, Policy: {k_metrics['loss_policy']:.4f}) | "
                              f"Outcome Acc: {k_metrics['outcome_acc']:.1%}")

                # 3. Model Weights & Metrics Save (Every 20 Steps) + Heavy Replay Buffer Save (Every 200 Steps)
                save_interval = 20
                if step % save_interval == 0 or step == final_target_step:
                    metric_entry = {
                        "step": step,
                        "stage": self.curriculum.stage,
                        "board_size": current_board_size,
                        "total_loss": loss_total,
                        "policy_loss": loss_p,
                        "value_loss": loss_v,
                        "ownership_loss": loss_own,
                        "next_shape_loc_loss": loss_loc,
                        "buffer_size": len(self.replay_buffer),
                        "deep_buffer_size": deep_buffer_size,
                        "fast_buffer_size": fast_buffer_size,
                        "killer_step": self.killer_trainer.step_count,
                        "killer_total_loss": float(self.last_k_metrics["loss_total"]) if self.last_k_metrics else 0.0,
                        "killer_outcome_acc": float(self.last_k_metrics["outcome_acc"]) if self.last_k_metrics else 0.0,
                        "killer_policy_acc": float(self.last_k_metrics["policy_acc"]) if self.last_k_metrics else 0.0,
                        "killer_buffer_size": len(self.killer_buffer),
                        "killer_win_count": len(self.killer_buffer.win_buffer),
                        "killer_loss_count": len(self.killer_buffer.loss_buffer),
                        "killer_none_count": len(self.killer_buffer.none_buffer),
                        "killer_policy_only_count": len(self.killer_buffer.policy_buffer),
                        "arena_winrate": float(self.latest_arena_winrate),
                        "arena_winrate_bot": float(self.latest_arena_winrate),
                        "arena_winrate_champ": float(self.latest_champ_winrate),
                        "arena_composite_winrate": float(self.latest_composite_winrate),
                        "grad_norm": float(last_grad_info["total_grad_norm"]),
                        "min_grad_norm": float(last_grad_info["min_grad_norm"]),
                        "small_grad_tensors": small_count,
                        "vanishing_layers": small_count,  # Legacy dashboard key; counts tensors.
                        "recent_steps_per_sec": steps_per_sec,
                        "credit_wait_fraction": wait_share,
                        "lr": float(self.optimizer.param_groups[0]["lr"]),
                        "elapsed_sec": float(elapsed),
                    }
                    self.metrics_history.append(metric_entry)
                    self._save_metrics_log()
                    self.killer_trainer._save_metrics_log()

                    # Save latest model weights checkpoint (lightweight, ~5MB)
                    if step < final_target_step:
                        self.save_checkpoint("latest_model.pt", step, self.latest_arena_winrate,
                                             round_total_steps=curr_target_total, round_curr_step=curr_run_step,
                                             is_interrupted=True)
                        self.killer_trainer.save_checkpoint("killer_net_latest.pt")

                # Heavy replay buffer disk flush every 200 steps (eliminates disk I/O blocking)
                if assessment is not None and assessment.done():
                    try:
                        arena_step, arena_stats, killer_stats = assessment.result()
                        self.killer_trainer.apply_tactical_result(killer_stats)
                        if not arena_stats.get("cancelled"):
                            self.latest_arena_winrate = float(arena_stats["winrate_vs_bot"])
                            self.latest_champ_winrate = float(arena_stats["winrate_vs_champ"])
                            self.latest_composite_winrate = float(arena_stats["composite_winrate"])
                            if arena_stats["is_champion_dethroned"]:
                                best_winrate = arena_stats["winrate"]
                            if arena_stats["bot_total"] >= 20:
                                self.curriculum.check_progression(self.latest_arena_winrate, current_step=step,
                                                                  expected_stage=arena_stats["curriculum_stage"])
                            print(f"Completed paired Arena for step {arena_step}: {arena_stats['champion_test']}")
                        if not arena_stats.get("cancelled"):
                            save_json({"step": arena_step, "arena": arena_stats, "killer": killer_stats},
                                      self.save_dir / "arena_latest.json")
                    except Exception as error:
                        print(f"Arena worker failed: {error!r}")
                    assessment = None

                is_final_assessment = step == final_target_step
                if arena is not None and step % eval_interval == 0 and assessment is not None and not is_final_assessment:
                    print(f"[Arena step {step}] skipped: previous evaluation still running", flush=True)
                if arena is not None and (is_final_assessment or (assessment is None and step % eval_interval == 0)):
                    if is_final_assessment and assessment is not None:
                        evaluation_stop.set()
                        assessment.cancel()
                    eval_size = self.eval_board_size if self.eval_board_size is not None else self.curriculum.eval_board_size
                    print(f"[Arena step {step}] scheduled | board={eval_size} | device={self.eval_device} | killer step={self.killer_trainer.step_count}", flush=True)
                    assessment = arena.submit(
                        self._evaluate_snapshot, step, eval_size,
                        self._cpu_weights(self.raw_model),
                        self._cpu_weights(self.killer_trainer.raw_model),
                        ArenaCancellation(self.stop_event, final_evaluation_stop if is_final_assessment else evaluation_stop),
                        self.curriculum.stage,
                        self.killer_trainer.step_count,
                    )

            if self._worker_error is not None:
                raise RuntimeError("A background worker failed before the round could finish") from self._worker_error

            if last_updated_step == final_target_step and not self.stop_event.is_set():
                # A stop during final evaluation leaves all optimizer steps
                # written but the round uncommitted. Re-run just the final gate.
                if arena is not None and assessment is None and resumed_step == final_target_step:
                    eval_size = self.eval_board_size if self.eval_board_size is not None else self.curriculum.eval_board_size
                    assessment = arena.submit(
                        self._evaluate_snapshot, final_target_step, eval_size,
                        self._cpu_weights(self.raw_model), self._cpu_weights(self.killer_trainer.raw_model),
                        ArenaCancellation(self.stop_event, final_evaluation_stop), self.curriculum.stage,
                        self.killer_trainer.step_count,
                    )
                if assessment is not None:
                    try:
                        arena_step, arena_stats, killer_stats = assessment.result()
                        self.killer_trainer.apply_tactical_result(killer_stats)
                        if not arena_stats.get("cancelled"):
                            self.latest_arena_winrate = float(arena_stats["winrate_vs_bot"])
                            self.latest_champ_winrate = float(arena_stats["winrate_vs_champ"])
                            self.latest_composite_winrate = float(arena_stats["composite_winrate"])
                            if arena_stats["is_champion_dethroned"]:
                                best_winrate = arena_stats["winrate"]
                            if arena_stats["bot_total"] >= 20:
                                self.curriculum.check_progression(self.latest_arena_winrate, current_step=arena_step,
                                                                  expected_stage=arena_stats["curriculum_stage"])
                            print(f"Completed final paired Arena for step {arena_step}: {arena_stats['champion_test']}")
                        if not arena_stats.get("cancelled"):
                            save_json({"step": arena_step, "arena": arena_stats, "killer": killer_stats},
                                      self.save_dir / "arena_latest.json")
                    except Exception as error:
                        print(f"Final Arena worker failed: {error!r}")
                    assessment = None
                if self.stop_event.is_set():
                    _save_state_on_exit("Interrupted during final evaluation", is_completed=False)
                    return
                print("=" * 115)
                print(f"Training completed. Checkpoint directory {self.save_dir}")
                print("=" * 115)
                self.stop_event.set()
                _save_state_on_exit("Training Completed", is_completed=True)
            else:
                _save_state_on_exit("Interrupted / Paused", is_completed=False)

        except KeyboardInterrupt:
            self.stop_event.set()
            _save_state_on_exit("Ctrl+C Interrupted", is_completed=False)
        except Exception as e:
            self.stop_event.set()
            print(f"⚠️ Exception in training loop: {e}")
            _save_state_on_exit(f"Exception ({type(e).__name__})", is_completed=False)
            raise e
        finally:
            self.stop_event.set()
            evaluation_stop.set()
            final_evaluation_stop.set()
            if arena is not None:
                arena.shutdown(wait=True, cancel_futures=True)
            with self.pacing_cond:
                self.pacing_cond.notify_all()
            _save_state_on_exit("Shutdown / Stop Event", is_completed=False)
            for worker in workers:
                worker.join()
            try:
                self.opponent_pool.close()
            finally:
                try:
                    if self.batch_infer is not None:
                        self.batch_infer.close()
                finally:
                    if self.killer_batch_infer is not None:
                        self.killer_batch_infer.close()

    @staticmethod
    def _cpu_weights(model):
        return {key: tensor.detach().to("cpu", copy=True) for key, tensor in model.state_dict().items()}

    def _evaluate_snapshot(self, step, board_size, main_weights, killer_weights, stop_event,
                           curriculum_stage=None, killer_step=None):
        if stop_event.is_set():
            return step, {"cancelled": True}, {}
        from model.killer_net import GomokuKillerNet

        started = time.monotonic()
        print(f"[Arena step {step}] started | device={self.eval_device} | board={board_size} | sims={self.eval_sims}", flush=True)
        best_path = self.save_dir / "best_model.pt"
        raw = self.raw_model
        shape = dict(
            in_channels=raw.in_channels, hidden_size=raw.hidden_size, num_layers=raw.num_layers,
            num_heads=raw.num_heads, local_stem=getattr(raw.token_stem, "local_projection", None) is not None,
            stem_type="mlp" if hasattr(raw.token_stem, "ffn1") else "cnn",
        )
        candidate = KataGoGomokuNet(**shape).to(self.eval_device)
        candidate.load_checkpoint_state_dict(main_weights)
        candidate.eval().requires_grad_(False)
        pool = OpponentPool(candidate, self.encoder, self.eval_device)
        try:
            bot_games = self.eval_bot_games
            if pool.heuristic_bot is not None:
                pool.heuristic_bot.randomness = 0.0
                if getattr(pool.heuristic_bot, '_rapfi_bot', None) is not None:
                    pool.heuristic_bot._rapfi_bot.randomness = 0.0
            else:
                bot_games = 0
            if best_path.exists():
                incumbent = KataGoGomokuNet(**shape).to(self.eval_device)
                weights = load_checkpoint_data(best_path)["model_state_dict"]
                incumbent.load_checkpoint_state_dict(weights)
                pool.champion_model = incumbent.eval().requires_grad_(False)
            stats = pool.evaluate_arena(
                board_size=board_size, sims=self.eval_sims, champ_games=self.eval_champ_games,
                bot_games=bot_games, stop_event=stop_event, opening_seed=step,
            )
        finally:
            pool.close()
        stats["curriculum_stage"] = curriculum_stage
        stats["elapsed_seconds"] = time.monotonic() - started
        if stats.get("cancelled"):
            print(f"[Arena step {step}] main evaluation cancelled", flush=True)
        else:
            print(f"[Arena step {step}] main completed | champion W/D/L={stats['champ_wins']}/{stats['champ_draws']}/{stats['champ_losses']} | Rapfi W/D/L={stats['bot_wins']}/{stats['bot_draws']}/{stats['bot_losses']} | {stats['elapsed_seconds']:.1f}s", flush=True)
        if stats.get("cancelled") or stop_event.is_set():
            return step, {**stats, "cancelled": True}, {}
        if stats["is_champion_dethroned"] or not best_path.exists():
            promote_torch({"model_state_dict": main_weights, "step": step, "winrate": stats["winrate"]},
                          best_path, self.keep_champions)

        if stop_event.is_set():
            return step, stats, {"cancelled": True}
        if not (self.killer_eval_suite / "manifest.jsonl").is_file():
            message = f"151-position manifest missing in {self.killer_eval_suite}; see docs/RELEASING.md"
            print(f"Killer evaluation skipped: {message}", flush=True)
            return step, stats, {"total": 0, "skipped": message}
        killer_raw = self.killer_trainer.raw_model
        killer = GomokuKillerNet(
            in_channels=killer_raw.in_channels, hidden_size=killer_raw.hidden_size, num_layers=killer_raw.num_layers,
        ).to(self.eval_device)
        killer.load_checkpoint_state_dict(killer_weights)
        killer.eval().requires_grad_(False)
        tactical_started = time.monotonic()
        print(f"[Arena step {step}] starting Killer evaluation at killer step {killer_step}", flush=True)
        tactical = self.killer_trainer.evaluate_tactical_suite(
            num_puzzles=self.killer_eval_puzzles, suite_dir=self.killer_eval_suite,
            num_simulations=self.killer_eval_sims, snapshot=killer, snapshot_step=killer_step, stop_event=stop_event,
        )
        tactical["elapsed_seconds"] = time.monotonic() - tactical_started
        state = "cancelled" if tactical.get("cancelled") else f"failed: {tactical['error']}" if tactical.get("error") else "completed"
        print(f"[Arena step {step}] Killer evaluation {state} | {tactical['elapsed_seconds']:.1f}s | total {time.monotonic()-started:.1f}s", flush=True)
        return step, stats, tactical

    def save_checkpoint(self, filename: str, step: int, winrate: float, round_total_steps: int = 1000, round_curr_step: int = 0, is_interrupted: bool = False, is_training_completed: bool = False):
        ckpt_path = self.save_dir / filename
        raw_state_dict = getattr(self.model, '_orig_mod', self.model).state_dict()
        save_torch({
                "schema_version": 2,
                "step": step,
                "winrate": winrate,
                "round_total_steps": round_total_steps,
                "round_curr_step": round_curr_step,
                "is_interrupted": is_interrupted,
                "is_training_completed": is_training_completed,
                "round_retraining": self.round_retraining,
                "teacher_revision": self.teacher_revision,
                "model_state_dict": raw_state_dict,
                "optimizer_state_dict": self.optimizer.state_dict(),
                "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler is not None else None,
                "scaler_state_dict": self.scaler.state_dict(),
                "curriculum_state": self.curriculum.get_status(),
                "total_games_generated": self.total_games_generated,
                "training_step_credits": self.training_step_credits,
                "killer_fresh_samples": self.killer_fresh_samples,
        }, ckpt_path)

    def load_checkpoint(self, filename: str = "latest_model.pt") -> Dict[str, Any]:
        """Loads model weights, optimizer, scaler, scheduler, and curriculum status for seamless resumption."""
        ckpt_path = self.save_dir / filename
        if not ckpt_path.exists():
            return {"step": 0, "winrate": 0.0, "is_interrupted": False}

        checkpoint = load_checkpoint_data(ckpt_path)

        if any(not torch.isfinite(v).all().item() for v in checkpoint["model_state_dict"].values()):
            raise RuntimeError(f"Checkpoint {filename} contains non-finite weights")

        state_dict = checkpoint["model_state_dict"]
        stem = self.raw_model.token_stem
        self.raw_model.load_checkpoint_state_dict(state_dict, migrate_stem=True)
        replaced_stem = self.raw_model.token_stem is not stem
        if replaced_stem:
            # Loading a legacy local stem can replace parameters. Never keep
            # optimizer or inference-sync pointers into a detached module.
            self.optimizer = self._new_optimizer()
            self.scheduler = None
        raw_infer = getattr(self.infer_model, '_orig_mod', self.infer_model)
        if replaced_stem:
            from copy import deepcopy
            raw_infer.token_stem = deepcopy(self.raw_model.token_stem).requires_grad_(False).eval()
        raw_infer.load_state_dict(self.raw_model.state_dict(), strict=True)
        raw_infer.eval().requires_grad_(False)
        self._infer_sync_pairs = model_sync_pairs(raw_infer, self.raw_model)
        if "optimizer_state_dict" in checkpoint:
            saved_optimizer = checkpoint["optimizer_state_dict"]
            compound = hasattr(self.optimizer, "adamw_opt")
            if optimizer_layout_matches(self.optimizer, saved_optimizer):
                self.optimizer.load_state_dict(saved_optimizer)
                # The scalar-to-WDL readout changes only the last linear layer.
                if checkpoint.get("schema_version", 1) < 2:
                    adam = self.optimizer.adamw_opt if compound else self.optimizer
                    for parameter in self.raw_model.value_head[2].parameters():
                        adam.state.pop(parameter, None)
            else:
                print("Checkpoint optimizer structure differs; loaded model weights and initialized fresh optimizer state.")
        if self.scaler.is_enabled() and checkpoint.get("scaler_state_dict"):
            self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if "curriculum_state" in checkpoint:
            self.curriculum.set_status(checkpoint["curriculum_state"])

        self.total_games_generated = checkpoint.get("total_games_generated", 0)
        # Restore exact persistent credit count from checkpoint (strictly no artificial credits)
        with self.pacing_cond:
            self.training_step_credits = int(checkpoint.get("training_step_credits", 0))
            self.killer_fresh_samples = max(0, min(2 * self.killer_credit_batch_size,
                                                   int(checkpoint.get("killer_fresh_samples", 0))))

        # Restore metrics history and latest arena winrates
        if self.log_file.exists():
            try:
                with open(self.log_file, "r", encoding="utf-8") as f:
                    self.metrics_history = json.load(f)
                for entry in reversed(self.metrics_history):
                    if entry.get("arena_winrate", 0.0) > 0 or entry.get("arena_winrate_champ", 0.0) > 0:
                        self.latest_arena_winrate = float(entry.get("arena_winrate_bot", entry.get("arena_winrate", 0.0)))
                        self.latest_champ_winrate = float(entry.get("arena_winrate_champ", 0.0))
                        self.latest_composite_winrate = float(entry.get("arena_composite_winrate", self.latest_arena_winrate))
                        break
            except Exception:
                pass

        return checkpoint

    def _save_metrics_log(self):
        save_json(self.metrics_history, self.log_file)
