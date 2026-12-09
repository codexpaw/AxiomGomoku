"""
Decoupled Trainer Pipeline for Specialized Killer / Solver AI.
Optimizes:
  1. Outcome 3-Class CrossEntropy Loss (WIN / LOSS / NONE)
  2. Subspace Masked Policy Negative Log-Likelihood Loss (Killing path / Defensive delay)
Includes:
  - NaN/Inf Gradient Clip and Skipping
  - FP16 GradScaler
  - Tactical Suite Exam ("Killer Examiner" / 算杀考官)
  - Full Checkpoint & Metrics Log (killer_net_best.pt / killer_metrics.json)
"""

from typing import Dict, Optional, Any
from pathlib import Path
from contextlib import nullcontext
import json
import math
import time
import re
from urllib.parse import urlsplit
import random
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from model.killer_net import GomokuKillerNet
from engine.gomoku_board import GomokuBoard
from engine.gomoku_cpp import SearchCancelled
from engine.position_records import sgf_positions
from engine.tactical_positions import KILLER_SUITE_POSITIONS, SIZE, load_positions
from engine.heuristic_bot import HeuristicBot
from mcgs.killer_mcgs import KillerMCGS
from runtime_config import precision, project_path
from training.arena_stats import paired_sprt
from training.persistence import load_checkpoint_data, model_sync_pairs, promote_torch, optimizer_layout_matches, save_json, save_torch
from training.packed_forward import make_packed_training_forward
from training.precision_guard import skip_nonfinite_update
from training.learning_rate import CreditRoundSchedule
from training.openings import make_balanced_openings


def _tactical_outcome_loss(logits, targets):
    """A zero soft target means policy-only, not a draw or a negative."""
    logits = logits.float()
    if targets.ndim == 1:
        labeled = (targets != -100)  # cross_entropy's ignore_index
    else:
        targets = targets.float()
        labeled = (targets.sum(dim=-1) > 0)
    return F.cross_entropy(logits, targets, reduction="sum") / labeled.sum().clamp_min(1)


def _mcnemar_one_sided_p(wins_a: int, wins_b: int) -> float:
    n = wins_a + wins_b
    if n == 0 or wins_a <= wins_b:
        return 1.0
    return sum(math.comb(n, k) for k in range(wins_a, n + 1)) / (1 << n)

def _duel_sensitivity(counts, missing, min_pairs=10):
    complete = sum(counts)
    pairs = complete + missing
    pessimistic, optimistic = list(counts), list(counts)
    pessimistic[0] += missing
    optimistic[4] += missing
    low, high = paired_sprt(pessimistic), paired_sprt(optimistic)
    decision = "inconclusive"
    if complete >= min_pairs:
        if low["decision"] == "accept_h1":
            decision = "accept_h1"
        elif high["decision"] == "accept_h0":
            decision = "accept_h0"
    score = sum(i * n for i, n in enumerate(counts))
    return {
        **paired_sprt(counts), "decision": decision,
        "llr_lower": low["llr"], "llr_upper": high["llr"],
        "score_lower": score / (4 * pairs) if pairs else 0.0,
        "score_upper": (score + 4 * missing) / (4 * pairs) if pairs else 1.0,
    }


def _blind_promotion(p_value, candidate_only, incumbent_only, complete_games, duel):
    return (p_value <= 0.05 and candidate_only > incumbent_only and complete_games >= 20 and
            duel["decision"] != "accept_h0" and duel["score_lower"] >= 0.45)


def _freestyle_puzzle(rule, bank):
    source = bank.get("link")
    try:
        host = urlsplit(source).hostname if isinstance(source, str) else None
    except ValueError:
        host = None
    encoding = bank.get("ruleEncoding")
    legacy = encoding == "renju-puzzle" or (encoding is None and host in {
        "lfz084.gitee.io", "lfz084.github.io",
    })
    if isinstance(rule, str):
        return rule.strip().casefold() == "freestyle"
    if rule is None:
        return True
    return type(rule) is int and (rule == 0 or (legacy and rule == 1))


def _parse_stone_string(stone_str: str, size: int = 15) -> np.ndarray:
    moves = re.findall(r"([A-Za-z])(\d{1,2})", stone_str)
    if not moves:
        raise ValueError("empty puzzle")
    board = np.zeros((size, size), dtype=np.int32)
    for ply, (column, row_text) in enumerate(moves):
        c, r = ord(column.upper()) - ord("A"), size - int(row_text)
        if not (0 <= r < size and 0 <= c < size) or board[r, c]:
            raise ValueError(f"invalid {size}x{size} puzzle coordinate {column}{row_text}")
        board[r, c] = 1 if ply % 2 == 0 else -1
    return board


class KillerTrainer:
    def __init__(
        self,
        save_dir: str = "checkpoints/killer",
        hidden_size: int = 256,
        num_layers: int = 8,
        lr: float = 1e-4,
        weight_decay: float = 1e-4,
        device: Optional[torch.device] = None,
        compile_enabled: bool = True,
        optimizer_type: str = "adamw",
        keep_champions: int = 5,
        muon_lr: Optional[float] = None,
    ):
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or (torch.device("cuda" if torch.cuda.is_available() else "cpu"))
        self.autocast_dtype = precision(self.device)
        self.compile_enabled = compile_enabled
        self.optimizer_type = optimizer_type

        print(f"🗡️ Initializing Killer AI Trainer on device: {self.device} (Optimizer: {optimizer_type})")

        # 1. Training Model (Raw + Compiled)
        self.raw_model = GomokuKillerNet(
            in_channels=21,
            hidden_size=hidden_size,
            num_layers=num_layers,
        ).to(self.device)
        self.model = self.raw_model
        self.configure_packed_forward()

        self.infer_model = GomokuKillerNet(in_channels=21, hidden_size=hidden_size, num_layers=num_layers).to(self.device)
        self.infer_model.load_state_dict(self.raw_model.state_dict(), strict=True)
        self.infer_model.eval().requires_grad_(False)
        self.infer_model._search_revision = 0
        self._infer_sync_pairs = model_sync_pairs(self.infer_model, self.raw_model)
        self._infer_dirty = False
        self.lr = lr
        self.muon_lr = lr if muon_lr is None else muon_lr
        if not math.isfinite(self.muon_lr) or self.muon_lr < 0:
            raise ValueError("Muon learning rate must be non-negative and finite")
        self.weight_decay = weight_decay
        self.optimizer = self._new_optimizer()
        self.scheduler = None
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.autocast_dtype == torch.float16)
        self.step_count = 0
        self._published_infer_step = 0
        self.keep_champions = keep_champions
        self.best_composite_acc = 0.0
        self.metrics_history = []
        self.metrics_log_file = self.save_dir / "killer_metrics.json"
        if self.metrics_log_file.exists():
            try:
                self.metrics_history = json.loads(self.metrics_log_file.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                pass

        puzzles = {}
        puzzle_dir = project_path("GOMOKU_PUZZLE_DIR", "data/real_puzzles")
        for path in sorted(puzzle_dir.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as error:
                print(f"Skipping malformed puzzle bank {path.name}: {error}")
                continue
            bank = raw if isinstance(raw, dict) else {}
            items = raw if isinstance(raw, list) else bank.get("puzzles", [])
            settings = bank.get("defaultSettings") or {}
            for item in items:
                if not isinstance(item, dict) or not _freestyle_puzzle(item.get("rule", settings.get("rule")), bank):
                    continue
                stones = item.get("stones") or item.get("board_str") or item.get("moves")
                try:
                    size = int(item.get("size", settings.get("size", 15)))
                    if not isinstance(stones, str) or not 5 <= size <= 25:
                        continue
                    grid = _parse_stone_string(stones, size)
                except (ValueError, TypeError):
                    continue
                raw_side = item.get("side", 1)
                side = -1 if raw_side in (2, -1, "white") else 1
                puzzles.setdefault(size, {})[(grid.tobytes(), side)] = (grid, side)
        sgf_dir = project_path("GOMOKU_FREESTYLE_SGF_DIR", "build/pcn-gomoku")
        for _, grid, side in sgf_positions(sgf_dir):
            puzzles.setdefault(len(grid), {})[(grid.tobytes(), side)] = (grid, side)
        self.puzzle_pool = {size: tuple(positions.values()) for size, positions in puzzles.items()}

        self._loaded_scheduler_state = None
        # Checkpoint restoration
        latest_ckpt = self.save_dir / "killer_net_latest.pt"
        if latest_ckpt.exists():
            self.load_checkpoint("killer_net_latest.pt")

    def _new_optimizer(self):
        if self.optimizer_type == "muon" and self.device.type == "cuda":
            from training.muon import MuonAdamWCompoundOptimizer
            return MuonAdamWCompoundOptimizer(
                self.raw_model, muon_lr=self.muon_lr, adamw_lr=self.lr, muon_wd=self.weight_decay,
                adamw_wd=self.weight_decay, momentum=0.95, ns_steps=5,
            )
        return optim.AdamW(self.raw_model.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    def configure_packed_forward(self, batch_size=None):
        self.packed_forward = make_packed_training_forward(
            self.raw_model, self.device, self.compile_enabled, batch_size, tactical=True, top_left_readouts=True,
        )

    def configure_scheduler(self, total_steps: int, is_completed_restart: bool = False, *, main_elapsed=None):
        """Schedule time by round progress, with an actual-update ramp."""
        resume = None if is_completed_restart else getattr(self, "_loaded_scheduler_state", None)
        self.scheduler = CreditRoundSchedule(self.optimizer, self.lr, total_steps, main_elapsed, resume)

    def train_step(self, batch: Dict[str, Any], *, main_round_step=None) -> Optional[Dict[str, float]]:
        """Run a packed update; rejected losses and gradients do not advance it."""
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        is_packed = "cu_seqlens" in batch

        with torch.autocast(device_type="cuda", dtype=self.autocast_dtype, enabled=self.device.type == "cuda"):
            if is_packed:
                # 1. 1D Packed FlashAttention-2 Varlen Forward Pass (0 Padding Overhead!)
                cu_seqlens = batch["cu_seqlens"].to(self.device, non_blocking=True)
                sample_indices = batch["sample_indices"].to(self.device, non_blocking=True)
                B = cu_seqlens.shape[0] - 1

                cand_mask_packed = batch.get("candidate_mask_packed")
                if cand_mask_packed is None:
                    cand_mask_packed = torch.ones_like(sample_indices, dtype=torch.bool)
                else:
                    cand_mask_packed = cand_mask_packed.to(self.device, dtype=torch.bool, non_blocking=True)

                outputs = self.packed_forward(
                    board_features=batch["board_features"].to(self.device, non_blocking=True),
                    cu_seqlens=cu_seqlens,
                    grid_y=batch["grid_y"].to(self.device, non_blocking=True),
                    grid_x=batch["grid_x"].to(self.device, non_blocking=True),
                    sample_indices=sample_indices,
                    max_seqlen=batch["max_seqlen"],
                    candidate_mask_packed=cand_mask_packed,
                )
                outcome_logits = outputs["outcome_logits"]  # (B, 3)
                outcomes = batch["outcomes"].to(self.device, non_blocking=True)

                # Outcome 3-Class CrossEntropy Loss
                outcome_targets = batch.get("outcome_targets", outcomes).to(self.device)
                loss_outcome = _tactical_outcome_loss(outcome_logits, outcome_targets)

                # Pure GPU Vectorized Variable-Length Segmented Cross-Entropy (0 Host Syncs, 0 Python Loops)
                pred_logits_packed = outputs["policy_logits_packed"]
                target_policy_masks = batch.get("target_policy_masks", None)
                if target_policy_masks is not None:
                    target_policy_masks = target_policy_masks.to(self.device, non_blocking=True)
                target_policies_packed = batch["target_policies_packed"].to(self.device, non_blocking=True)
                logits_f = pred_logits_packed.float()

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

                if target_policy_masks is not None:
                    sample_masks = torch.zeros(B, device=self.device, dtype=torch.float32)
                    sample_masks.scatter_reduce_(0, sample_indices, target_policy_masks.float(), reduce='amax')
                    valid_mask_sum = sample_masks.sum().clamp(min=1.0)
                    loss_policy = (sample_ce * sample_masks).sum() / valid_mask_sum
                else:
                    loss_policy = sample_ce.mean()

                total_loss = loss_outcome + 1.0 * loss_policy
            else:
                # 2D Legacy / Eager Fallback
                feats_tensor = batch["features"] if "features" in batch else batch["feats"]
                features = feats_tensor.to(self.device, non_blocking=True)
                outcomes = batch["outcomes"].to(self.device, non_blocking=True)
                targets = batch["targets"].to(self.device, non_blocking=True)
                cand_masks = batch["candidate_masks"].to(self.device, non_blocking=True)

                outputs = self.model(features, candidate_mask=cand_masks)
                outcome_logits = outputs["outcome_logits"]
                policy_logits = outputs["policy_logits"]

                outcome_targets = batch.get("outcome_targets", outcomes).to(self.device)
                loss_outcome = _tactical_outcome_loss(outcome_logits, outcome_targets)
                valid_target_mask = (targets >= 0)
                if valid_target_mask.any():
                    valid_logits = policy_logits[valid_target_mask].float()
                    if "target_policies" in batch:
                        target_p = batch["target_policies"].to(self.device)[valid_target_mask].float()
                        log_probs = F.log_softmax(valid_logits, dim=-1)
                        loss_policy = -(target_p * log_probs).sum(dim=-1).mean()
                    else:
                        valid_targets = targets[valid_target_mask]
                        loss_policy = F.cross_entropy(valid_logits, valid_targets)
                else:
                    loss_policy = torch.tensor(0.0, device=self.device)

                total_loss = loss_outcome + 1.0 * loss_policy

        if not bool(torch.isfinite(total_loss)):
            self.optimizer.zero_grad(set_to_none=True)
            return self._skipped_update(
                "nonfinite loss", total_loss, loss_outcome, loss_policy, grad_norm=None,
            )

        self.scaler.scale(total_loss).backward()
        self.scaler.unscale_(self.optimizer)

        # Gradient Clip & NaN / Inf Monitor on raw_model
        grad_norm = torch.nn.utils.clip_grad_norm_(self.raw_model.parameters(), max_norm=1.0)
        grad_norm_val = float(grad_norm.item() if isinstance(grad_norm, torch.Tensor) else grad_norm)
        if not math.isfinite(grad_norm_val):
            skip_nonfinite_update(self.optimizer, self.scaler)
            return self._skipped_update(
                "nonfinite gradient norm", total_loss, loss_outcome, loss_policy, grad_norm=grad_norm_val,
            )

        scheduled = isinstance(self.scheduler, CreditRoundSchedule)
        if scheduled:
            self.scheduler.prepare(main_round_step)
        update_lr = float(self.optimizer.param_groups[0]["lr"])
        self.scaler.step(self.optimizer)
        self.scaler.update()
        if scheduled:
            self.scheduler.step(main_round_step)
        elif self.scheduler is not None:
            self.scheduler.step()
        self.step_count += 1
        self._infer_dirty = True

        # Metrics computation (Pure GPU O(B) outcome_acc & policy_acc)
        with torch.no_grad():
            pred_outcomes = torch.argmax(outcome_logits, dim=-1)
            valid_outcomes = ((outcome_targets.sum(dim=-1) > 0) if outcome_targets.ndim == 2
                              else outcome_targets != -100)
            n_labeled = valid_outcomes.sum()
            outcome_acc = ((pred_outcomes == outcomes) & valid_outcomes).sum() / n_labeled.clamp_min(1)
            outcome_acc, outcome_count = torch.stack((outcome_acc, n_labeled)).cpu().tolist()

            if is_packed:
                targets = batch["targets"].to(self.device, non_blocking=True)
                valid_mask = (targets >= 0)
                if valid_mask.any():
                    target_global_idx = cu_seqlens[:-1].long() + targets.clamp(min=0)
                    target_logits = logits_f[target_global_idx]
                    is_hit = (target_logits >= max_logits - 1e-5) & (target_logits > -50.0)
                    policy_acc = is_hit[valid_mask].float().mean().item()
                else:
                    policy_acc = 0.0
            else:
                valid_mask = (targets >= 0)
                if valid_mask.any():
                    pred_moves = torch.argmax(policy_logits[valid_mask], dim=-1)
                    policy_acc = (pred_moves == targets[valid_mask]).float().mean().item()
                else:
                    policy_acc = 0.0

        metrics = {
            "step": self.step_count,
            "loss_total": float(total_loss.item()),
            "loss_outcome": float(loss_outcome.item()),
            "loss_policy": float(loss_policy.item()),
            "outcome_acc": float(outcome_acc),
            "outcome_count": int(outcome_count),
            "policy_acc": float(policy_acc),
            "lr": update_lr,
        }
        self.metrics_history.append(metrics)
        if self.step_count % 5 == 0:
            self._save_metrics_log()
        return metrics

    def _skipped_update(self, reason, total_loss, loss_outcome, loss_policy, *, grad_norm):
        print(f"⚠️ [Killer AI] {reason} at step {self.step_count}; update skipped.")
        return {
            "step": self.step_count,
            "loss_total": float(total_loss.detach().item()),
            "loss_outcome": float(loss_outcome.detach().item()),
            "loss_policy": float(loss_policy.detach().item()),
            "outcome_acc": 0.0,
            "policy_acc": 0.0,
            "lr": float(self.optimizer.param_groups[0]["lr"]),
            "grad_norm": grad_norm,
            "skipped": True,
            "skip_reason": reason,
        }

    def sync_infer_model(self, *, force=False):
        """Publish updated tensors under the caller's inference model lock."""
        if not (force or self._infer_dirty):
            return False
        raw_infer = self.infer_model
        with torch.no_grad():
            for target, source in self._infer_sync_pairs:
                target.copy_(source)
            raw_infer.rope_2d._cached_tables.clear()
            raw_infer._search_revision += 1
            self._published_infer_step = self.step_count
            self._infer_dirty = False
        return True

    def _save_metrics_log(self):
        save_json(self.metrics_history, self.metrics_log_file)

    def evaluate_tactical_suite(
        self,
        board_size: int = 15,
        num_puzzles: int = KILLER_SUITE_POSITIONS,
        num_simulations: int = 1200,
        num_duels: int = KILLER_SUITE_POSITIONS,
        model_lock: Optional[Any] = None,
        snapshot: Optional[GomokuKillerNet] = None,
        stop_event=None, *, snapshot_step=None, suite_dir=None,
    ) -> Dict[str, Any]:
        """Evaluate paired completed games and blind-solve evidence separately."""
        if suite_dir is None:
            puzzles = self.puzzle_pool.get(board_size, ())
        else:
            board_size = SIZE
            puzzles = tuple((np.asarray(case.board, dtype=np.int32).reshape(SIZE, SIZE), 1)
                            for case in load_positions(Path(suite_dir)))
        if not puzzles:
            return {"cand_acc": 0.0, "champ_acc": 0.0, "composite_cand": 0.0, "total": 0}

        if snapshot is None:
            # Freeze a single published model for the whole evaluation. The
            # hot-swap lock is held only while copying that version.
            with (model_lock if model_lock is not None else nullcontext()), torch.no_grad():
                source = self.infer_model
                state = {name: tensor.detach().to("cpu", copy=True) for name, tensor in source.state_dict().items()}
                snapshot_step = self._published_infer_step
                device = next(source.parameters()).device
            candidate = GomokuKillerNet(in_channels=source.in_channels, hidden_size=source.hidden_size,
                                        num_layers=source.num_layers, num_heads=source.num_heads).to(device)
            candidate.load_checkpoint_state_dict(state)
        else:
            candidate = snapshot
            device = next(candidate.parameters()).device
        candidate.eval().requires_grad_(False)
        cand_mcgs = KillerMCGS(candidate, device=device)
        prefix = f"[Killer eval step {snapshot_step}]"
        print(f"{prefix} started | device={device} | board={board_size} | sims={num_simulations} | bank={len(puzzles)}", flush=True)

        # 1. Load Champion Model if exists
        champ_model = None
        champ_mcgs = None
        best_ckpt_path = self.save_dir / "killer_net_best.pt"
        if best_ckpt_path.exists():
            try:
                ckpt = load_checkpoint_data(best_ckpt_path)
                champ_model = GomokuKillerNet(
                    in_channels=21,
                    hidden_size=getattr(candidate, "hidden_size", 256),
                    num_layers=getattr(candidate, "num_layers", 8),
                    num_heads=getattr(candidate, "num_heads", 8),
                ).to(device)
                champ_model.load_checkpoint_state_dict(ckpt["model_state"])
                champ_model.eval()
                champ_mcgs = KillerMCGS(champ_model, device=device)
            except Exception as error:
                # Never silently treat an unreadable incumbent checkpoint as "no champion".
                print(f"⚠️ [Killer Eval Aborted] Failed to load existing {best_ckpt_path.name}: {error!r}", flush=True)
                return {"error": str(error), "is_promoted": False}

        # =========================================================================
        # Track 1: Symmetrical Double-Handed Arena Duel (攻守互换对弈)
        # =========================================================================
        if champ_mcgs is None:
            print(f"{prefix} historical champion unavailable; duel skipped", flush=True)
        tactical_duels = random.Random(board_size + 1000).sample(
            puzzles, min(num_duels, len(puzzles)),
        ) if champ_mcgs is not None else []
        balanced_openings = []
        balanced_seed = None
        duel_strata = {"tactical": [0] * 5, "balanced": [0] * 5}
        cand_duel_wins = champ_duel_wins = duel_draws = 0

        def stopped():
            return stop_event is not None and stop_event.is_set()

        cancel_arg = {"stop_event": stop_event} if stop_event is not None else {}

        def tactical_boards():
            for grid, attacker in tactical_duels:
                board = GomokuBoard(size=board_size)
                board.board = grid.copy()
                board.current_player = attacker
                board.compute_zobrist_hash()
                yield board

        def play_duel(opening, candidate_color):
            board = opening.copy()
            cand_mcgs.clear_transposition_table()
            champ_mcgs.clear_transposition_table()
            while not board.is_game_over:
                if stopped():
                    raise SearchCancelled("Killer duel cancelled")
                engine = cand_mcgs if board.current_player == candidate_color else champ_mcgs
                _, _, move = engine.search(board, num_simulations=num_simulations, **cancel_arg)
                if not 0 <= move < board_size * board_size or not board.is_legal_move(*divmod(move, board_size)):
                    raise ValueError("Invalid tactical duel move")
                board.step(*divmod(move, board_size))
            return 1 if board.winner == 0 else (2 if board.winner == candidate_color else 0)

        try:
            # The additional slots measure head-to-head play. The fixed puzzles
            # remain the only positions in the Rapfi blind-solving track.
            if champ_mcgs is not None and suite_dir is not None:
                balanced_seed = random.SystemRandom().getrandbits(64)
                balanced_openings = make_balanced_openings(
                    board_size, random.Random(balanced_seed),
                    exclude=(grid for grid, _ in puzzles), stop_event=stop_event,
                )
                print(f"Killer Arena: {len(tactical_duels)} tactical and {len(balanced_openings)} balanced "
                      f"opening pairs (balanced seed {balanced_seed})", flush=True)
            with torch.no_grad():
                for label, openings in (("tactical", tactical_boards()), ("balanced", balanced_openings)):
                    total_pairs = len(tactical_duels) if label == "tactical" else len(balanced_openings)
                    for index, opening in enumerate(openings, 1):
                        pair_started = time.monotonic()
                        print(f"{prefix} {label} duel pair {index}/{total_pairs} started", flush=True)
                        a = play_duel(opening, opening.current_player)
                        print(f"{prefix} {label} pair {index}/{total_pairs} first game={'LDW'[a]}", flush=True)
                        b = play_duel(opening, -opening.current_player)
                        duel_strata[label][a + b] += 1
                        cand_duel_wins += (a == 2) + (b == 2)
                        champ_duel_wins += (a == 0) + (b == 0)
                        duel_draws += (a == 1) + (b == 1)
                        n = cand_duel_wins + duel_draws + champ_duel_wins
                        print(f"{prefix} {label} pair {index}/{total_pairs} second game={'LDW'[b]} | total W/D/L={cand_duel_wins}/{duel_draws}/{champ_duel_wins} | score={(cand_duel_wins+0.5*duel_draws)/n:.1%} | {time.monotonic()-pair_started:.1f}s", flush=True)
        except SearchCancelled:
            return {"cancelled": True, "is_promoted": False}
        except (OSError, ValueError, RuntimeError) as error:
            return {"error": str(error), "is_promoted": False}

        duel_pentanomial = [a + b for a, b in zip(duel_strata["tactical"], duel_strata["balanced"])]
        total_duels = 2 * sum(duel_pentanomial)
        duel_sprt = _duel_sensitivity(duel_pentanomial, 0)
        s_duel = (cand_duel_wins + 0.5 * duel_draws) / total_duels if total_duels else 0.5
        s_champ_duel = (champ_duel_wins + 0.5 * duel_draws) / total_duels if total_duels else 0.5

        # =========================================================================
        # Track 2: Blind test against Rapfi
        # =========================================================================
        k = min(num_puzzles, len(puzzles))
        sampled = random.Random(board_size).sample(puzzles, k)
        cand_solved = 0
        champ_solved = 0
        cand_only = 0
        champ_only = 0
        total_puzzles = len(sampled)

        try:
            defender_bot = HeuristicBot(randomness=0.0) if sampled else None
        except FileNotFoundError:
            defender_bot = None
            print("⚠️ [Track 2 Skipped] RAPFI25 binary unavailable; scoring Killer evaluation on Track 1 Duel only.")

        def run_puzzle_attempt(mcgs_engine: KillerMCGS, initial_grid: np.ndarray, attacker_side: int) -> bool:
            b = GomokuBoard(size=board_size)
            b.board = initial_grid.copy()
            b.current_player = attacker_side
            b.compute_zobrist_hash()
            defender_bot.clear_cache()
            mcgs_engine.clear_transposition_table()

            while not b.is_game_over:
                if stopped():
                    raise SearchCancelled("Killer blind evaluation cancelled")
                if b.current_player == attacker_side:
                    _, _, mv = mcgs_engine.search(b, num_simulations=num_simulations, **cancel_arg)
                    if not 0 <= mv < board_size * board_size or not b.is_legal_move(*divmod(mv, board_size)):
                        raise ValueError("Invalid tactical candidate move")
                    b.step(mv // board_size, mv % board_size)
                    if b.winner == attacker_side:
                        return True
                else:
                    def_r, def_c = defender_bot.select_move(b)
                    if not b.is_legal_move(def_r, def_c):
                        raise ValueError("Invalid tactical defender move")
                    b.step(def_r, def_c)
                    if b.winner == -attacker_side:
                        return False
            return b.winner == attacker_side

        if defender_bot is not None:
            print(f"🎯 [Track 2: Blind Exam vs Rapfi] Evaluating {total_puzzles} Bank Puzzles (True Five-in-a-Row Kill)...")
            try:
                with torch.no_grad():
                    for index, (board_grid, attacker_side) in enumerate(sampled, 1):
                        puzzle_started = time.monotonic()
                        print(f"{prefix} vs Rapfi puzzle {index}/{total_puzzles} candidate started", flush=True)
                        if stop_event is not None and stop_event.is_set():
                            return {"cancelled": True}
                        cand_ok = run_puzzle_attempt(cand_mcgs, board_grid, attacker_side)
                        if cand_ok:
                            cand_solved += 1
                        if champ_mcgs is not None:
                            print(f"{prefix} vs Rapfi puzzle {index}/{total_puzzles} candidate={int(cand_ok)} champion started", flush=True)
                            champ_ok = run_puzzle_attempt(champ_mcgs, board_grid, attacker_side)
                            if champ_ok:
                                champ_solved += 1
                            if cand_ok and not champ_ok:
                                cand_only += 1
                            elif champ_ok and not cand_ok:
                                champ_only += 1
                        champ_report = f"{champ_solved}/{index} ({champ_solved/index:.1%})" if champ_mcgs is not None else "N/A"
                        print(f"{prefix} vs Rapfi puzzle {index}/{total_puzzles} | candidate={cand_solved}/{index} ({cand_solved/index:.1%}) | champion={champ_report} | {time.monotonic()-puzzle_started:.1f}s", flush=True)
            except SearchCancelled:
                return {"cancelled": True, "is_promoted": False}
            except (OSError, ValueError, RuntimeError) as error:
                return {"error": str(error), "is_promoted": False}
            finally:
                defender_bot.close()
            if stopped():
                return {"cancelled": True, "is_promoted": False}
            s_cand_solve = cand_solved / max(1, total_puzzles)
            s_champ_solve = champ_solved / max(1, total_puzzles) if champ_model is not None else 0.0
            cand_composite = (0.5 * s_duel + 0.5 * s_cand_solve) if champ_model is not None else s_cand_solve
            champ_composite = 0.5 * s_champ_duel + 0.5 * s_champ_solve if champ_model is not None else 0.5
        else:
            s_cand_solve = s_champ_solve = 0.0
            cand_composite = s_duel
            champ_composite = s_champ_duel if champ_model is not None else 0.5

        mcnemar_p = _mcnemar_one_sided_p(cand_only, champ_only)
        label = f"step {snapshot_step}" if snapshot_step is not None else "external snapshot"
        print(f"\n🗡️ [Killer Tactical Evaluation Summary @ {label}]")
        print(f"   • 轨 1 (换座对弈): 候选得分 {s_duel*100:.1f}% | {cand_duel_wins} 胜 / {duel_draws} 和 / {champ_duel_wins} 负 | 得分下界 {duel_sprt['score_lower']:.1%} | {duel_sprt['decision']} (LLR={duel_sprt['llr']:.2f})")
        if defender_bot is not None:
            print(f"   • 轨 2 (盲测破题率): 候选 = {s_cand_solve*100:.1f}% ({cand_solved}/{total_puzzles}) vs 擂主 = {s_champ_solve*100:.1f}% | Paired +{cand_only}/-{champ_only} (McNemar p={mcnemar_p:.4f})")
        print(f"   • 综合加权得分 (Composite): 候选 = {cand_composite*100:.1f} 分 vs 擂主 = {champ_composite*100:.1f} 分")

        has_evidence = total_duels > 0 or (defender_bot is not None and total_puzzles > 0)
        if champ_model is None:
            # Initial champion requires >= 30% blind solve rate if RAPFI exists, else establishes Gen-1 baseline.
            is_promoted = (has_evidence and cand_composite >= 0.30) if defender_bot is not None else True
        elif defender_bot is None:
            is_promoted = has_evidence and duel_sprt["decision"] == "accept_h1"
        else:
            # These tracks may reuse openings. Never pool them as independent observations.
            is_promoted = has_evidence and (
                (duel_sprt["decision"] == "accept_h1" and s_cand_solve >= s_champ_solve)
                or _blind_promotion(mcnemar_p, cand_only, champ_only, total_duels, duel_sprt)
            )
        if stopped():
            return {"cancelled": True, "is_promoted": False}
        if is_promoted:
            champion = {"model_state": {name: tensor.detach().cpu() for name, tensor in candidate.state_dict().items()},
                        "best_accuracy": cand_composite}
            if snapshot_step is not None:
                champion["step_count"] = snapshot_step
            promote_torch(champion, best_ckpt_path, self.keep_champions)
            if champ_model is not None:
                print(f"🌟 [NEW KILLER CHAMPION BORN] Candidate achieved higher composite score ({cand_composite*100:.1f} vs {champ_composite*100:.1f})! Saved to killer_net_best.pt\n", flush=True)
            else:
                print(f"🌟 [INITIAL KILLER CHAMPION BORN] Candidate established record ({cand_composite*100:.1f})! Saved to killer_net_best.pt\n", flush=True)
        else:
            print(f"🔒 [Killer Champion Defended] Champion ({champ_composite*100:.1f}) held off Candidate ({cand_composite*100:.1f}). killer_net_best.pt preserved.\n", flush=True)

        result = {
            "evaluated_step": snapshot_step,
            "cand_duel": s_duel,
            "champ_duel": s_champ_duel,
            "blind_puzzles": total_puzzles if defender_bot is not None else 0,
            "cand_solved": cand_solved,
            "champ_solved": champ_solved,
            "cand_solve": s_cand_solve,
            "champ_solve": s_champ_solve,
            "cand_composite": cand_composite,
            "champ_composite": champ_composite,
            "duel_pentanomial": duel_pentanomial,
            "duel_strata": duel_strata,
            "balanced_opening_seed": str(balanced_seed) if balanced_seed is not None else None,
            "balanced_openings": [
                {"moves": opening.move_history, "to_move": int(opening.current_player)}
                for opening in balanced_openings
            ],
            "duel_sprt": duel_sprt,
            "cand_only": cand_only,
            "champ_only": champ_only,
            "mcnemar_p": mcnemar_p,
            "duel_games": total_duels,
            "duel_draws": duel_draws,
            "duel_unresolved_pairs": 0,
            "duel_unplayed_pairs": 0,
            "board_size": board_size,
            "num_simulations": num_simulations,
            "is_promoted": is_promoted,
        }
        if snapshot is None:
            self.apply_tactical_result(result)
            self._save_metrics_log()
        return result

    def apply_tactical_result(self, result):
        """Only the training owner applies the result of a background evaluation."""
        if result.get("is_promoted") and math.isfinite(float(result["cand_composite"])):
            self.best_composite_acc = float(result["cand_composite"])

    def save_checkpoint(self, filename: str = "killer_net_latest.pt"):
        save_path = self.save_dir / filename
        save_path.parent.mkdir(parents=True, exist_ok=True)
        raw_state = getattr(self.model, '_orig_mod', self.model).state_dict()
        data = {
            "model_state": raw_state,
            "optimizer_state": self.optimizer.state_dict(),
            "scheduler_state": self.scheduler.state_dict() if self.scheduler is not None else None,
            "scaler_state": self.scaler.state_dict(),
            "step_count": self.step_count,
            "best_accuracy": self.best_composite_acc,
        }
        if filename == "killer_net_best.pt":
            promote_torch(data, save_path, self.keep_champions)
        else:
            save_torch(data, save_path)

    def load_checkpoint(self, filename: str = "killer_net_latest.pt"):
        load_path = self.save_dir / filename
        if load_path.exists():
            ckpt = load_checkpoint_data(load_path)
            model_state = ckpt["model_state"]
            saved_proj = model_state.get("token_stem.input_proj.weight")
            if saved_proj is None:
                saved_proj = model_state.get("_orig_mod.token_stem.input_proj.weight")
            channel_migrated = saved_proj is not None and saved_proj.shape[1] != self.raw_model.in_channels
            # Channel migration must preserve the saved stem; replacing an
            # MLP stem with a freshly initialized CNN is not a hot upgrade.
            stem = self.raw_model.token_stem
            self.raw_model.load_checkpoint_state_dict(model_state)
            if self.raw_model.token_stem is not stem:
                self.optimizer = self._new_optimizer()
                self.scheduler = None
                self.configure_packed_forward()
                # Checkpoint migration can replace the stem. Rebuild the
                # inference topology only here, never in a periodic hot sync.
                from copy import deepcopy
                self.infer_model.token_stem = deepcopy(self.raw_model.token_stem).requires_grad_(False).eval()
                self._infer_sync_pairs = model_sync_pairs(self.infer_model, self.raw_model)
            self.step_count = ckpt.get("step_count", 0)
            if self.sync_infer_model(force=True) and self.device.type == "cuda":
                torch.cuda.current_stream(self.device).synchronize()
            state = ckpt.get("optimizer_state")
            if not channel_migrated and optimizer_layout_matches(self.optimizer, state):
                self.optimizer.load_state_dict(state)
                self._loaded_scheduler_state = ckpt.get("scheduler_state")
            else:
                self._loaded_scheduler_state = None
            if self.scaler.is_enabled() and ckpt.get("scaler_state"):
                self.scaler.load_state_dict(ckpt["scaler_state"])
            self.best_composite_acc = ckpt.get("best_accuracy", 0.0)
            print(f"✅ Loaded Killer AI checkpoint from {load_path.name} (step: {self.step_count}, best acc: {self.best_composite_acc*100:.1f}%)")
