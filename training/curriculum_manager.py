"""
Curriculum Learning Manager for Smooth Board Size Transitions (9x9 -> 15x15 -> Multi-Scale).
Coordinates training stages, dynamic board resizing, progression thresholds, and stage-based Bot warmup.
"""

import random
import threading
from typing import Dict, Any, Optional


class CurriculumManager:
    """
    Manages progressive expansion across 3 distinct training stages:
    - Stage 1 (0% ~ 0.8% progress): 9x9 fast bootstrap & opening pattern exploration
    - Stage 2 (0.8% ~ 2% progress): 15x15 standard competition board tactical mastery
    - Stage 3 (2% ~ 100% progress / Mature Phase): KataGo Multi-Scale Distribution
      * 30%: 19x19 standard Go/Gomoku grand board
      * 30%: 15x15 standard competition board
      * 40%: All other multi-scales (9..14, 16..18) evenly distributed!

    Bot Warm-up Policy:
    - Each new stage allows the model to learn from Heuristic Bot for the first 5,000 training steps of that stage.
    - Pure step-duration based (no board size restriction).
    """
    def __init__(
        self,
        start_size: int = 9,
        final_size: int = 19,
        winrate_threshold: float = 0.50,
        min_games_per_stage: int = 200,
        warmup_steps_per_stage: int = 5000,
        min_steps_per_stage: int = 200,
    ):
        self.start_size = start_size
        self.final_size = final_size
        self._lock = threading.RLock()
        self.current_size = start_size
        self.winrate_threshold = winrate_threshold
        self.min_games_per_stage = min_games_per_stage
        self.warmup_steps_per_stage = warmup_steps_per_stage
        self.min_steps_per_stage = min_steps_per_stage

        self.stage: int = 1
        self.games_in_current_stage: int = 0
        self.total_games: int = 0
        self.is_retraining: bool = False

        # Stage step tracking for pure 5,000-step per-stage Bot warmup
        self.stage_start_step: int = 0
        self.stage_start_progress: float = 0.0

        # Precompute other multi-scales for the 40% uniform distribution pool
        self._other_scales_pool = [s for s in range(9, 20) if s != 15 and s != 19]

    @property
    def is_final_stage(self) -> bool:
        with self._lock:
            return self.is_retraining or self.stage >= 3 or self.current_size >= 19

    @property
    def eval_board_size(self) -> int:
        """Stable Arena/Killer size, not the last worker's sampled size."""
        with self._lock:
            return self.current_size

    def start_retraining(self):
        with self._lock:
            self.stage = 3
            self.is_retraining = True
            self.current_size = 15

    def record_game(self, board_size: int = 15, *, game_stage: Optional[int] = None):
        with self._lock:
            if game_stage is None or game_stage == self.stage:
                self.games_in_current_stage += 1
            self.total_games += 1

    def _sample_board_size(self) -> int:
        if self.is_retraining or self.stage >= 3:
            r = random.random()
            return 19 if r < 0.30 else 15 if r < 0.60 else random.choice(self._other_scales_pool)
        return self.current_size

    def sample_board_size(self) -> int:
        with self._lock:
            return self._sample_board_size()

    def sample_game_settings(self, current_step: int):
        """One consistent stage snapshot for a new self-play game."""
        with self._lock:
            return (self._sample_board_size(), self.stage, self.is_retraining,
                    self.is_warmup_active(current_step))

    def is_warmup_active(self, current_step: int) -> bool:
        with self._lock:
            steps_in_stage = current_step - self.stage_start_step
            return 0 <= steps_in_stage < self.warmup_steps_per_stage

    def _advance(self, stage: int, progress: float, current_step: int) -> int:
        self.stage = stage
        self.current_size = 15
        self.is_retraining = stage >= 3
        self.games_in_current_stage = 0
        self.stage_start_step = current_step
        self.stage_start_progress = progress
        return stage

    def update_progress(self, progress: float, current_step: int = 0) -> Optional[int]:
        with self._lock:
            if not self.is_retraining:
                steps_in_stage = current_step - self.stage_start_step
                ready = (self.games_in_current_stage >= self.min_games_per_stage
                         and steps_in_stage >= self.min_steps_per_stage)
                if ready and self.stage == 1 and progress >= 0.008:
                    return self._advance(2, progress, current_step)
                if ready and self.stage == 2 and progress >= 0.020:
                    return self._advance(3, progress, current_step)
        return None

    def check_progression(self, arena_winrate_vs_heuristic: float, current_step: int = 0,
                          *, expected_stage: Optional[int] = None) -> Optional[int]:
        with self._lock:
            if expected_stage is not None and self.stage != expected_stage:
                return None
            if (self.games_in_current_stage < self.min_games_per_stage or
                    current_step - self.stage_start_step < self.min_steps_per_stage):
                return None
            if arena_winrate_vs_heuristic >= self.winrate_threshold:
                if self.stage == 1:
                    return self._advance(2, 0.008, current_step)
                if self.stage == 2:
                    return self._advance(3, 0.020, current_step)
        return None

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "stage": self.stage,
                "current_board_size": self.current_size,
                "final_board_size": self.final_size,
                "games_in_stage": self.games_in_current_stage,
                "total_games": self.total_games,
                "is_final_stage": self.is_final_stage,
                "is_retraining": self.is_retraining,
                "stage_start_step": self.stage_start_step,
                "stage_start_progress": self.stage_start_progress,
                "warmup_steps_per_stage": self.warmup_steps_per_stage,
            }

    def set_status(self, status: Dict[str, Any]):
        """Restore a checkpoint, including ones whose Stage 3 saved a random size."""
        if not status:
            return
        with self._lock:
            self.stage = status.get("stage", self.stage)
            self.is_retraining = status.get("is_retraining", self.is_retraining)
            if self.stage >= 3 or self.is_retraining:
                self.stage = 3
                self.is_retraining = True
            self.current_size = 15 if self.stage >= 2 else self.start_size
            self.stage_start_step = status.get("stage_start_step", 0)
            self.stage_start_progress = status.get(
                "stage_start_progress", 0.020 if self.stage >= 3 else (0.008 if self.stage >= 2 else 0.0),
            )
            self.warmup_steps_per_stage = status.get("warmup_steps_per_stage", self.warmup_steps_per_stage)
            self.final_size = max(status.get("final_board_size", self.final_size), self.final_size)
            self.games_in_current_stage = status.get("games_in_stage", self.games_in_current_stage)
            self.total_games = status.get("total_games", self.total_games)
