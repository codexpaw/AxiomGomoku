"""
Unified Gomoku Bot Interface.
Powered solely by RAPFI25 (Gomocup Champion Engine, 500ms budget).
Supports stochastic exploration with probability: randomness * 0.1 in neighborhood candidates.
Zero fallback to legacy heuristic engines.
"""

from typing import Tuple, Optional
from engine.gomoku_board import GomokuBoard
from engine.rapfi_bot import RapfiBot


class HeuristicBot:
    """
    Drop-in Bot replacement powered solely by RAPFI25 (500ms budget by default).
    - Exploration: randomness * 0.1 probability to explore nearby candidate points.
    - Zero fallback to legacy heuristic engines.
    """

    def __init__(
        self,
        *_legacy_args,
        randomness: float = 0.0,
        time_limit_ms: int = 500,
        board_size: Optional[int] = None,
        **legacy_kwargs,
    ):
        # Historical heuristic-only options never affected Rapfi. Accept them
        # for callers upgrading from the old wrapper, without storing or forwarding them.
        unknown = legacy_kwargs.keys() - {"depth", "max_branch", "use_rapfi"}
        if unknown:
            raise TypeError(f"Unsupported HeuristicBot options: {', '.join(sorted(unknown))}")
        self.randomness = float(randomness)
        self.time_limit_ms = int(time_limit_ms)

        # Powered solely by RAPFI25
        self._rapfi_bot = RapfiBot(
            time_limit_ms=self.time_limit_ms,
            board_size=board_size,
            rule=0,
            randomness=self.randomness,
        )

    def clear_cache(self):
        """Clears transposition table and search history."""
        if getattr(self, '_rapfi_bot', None) is not None:
            self._rapfi_bot.clear_cache()

    def select_move(self, board: GomokuBoard) -> Tuple[int, int]:
        """Selects move directly via RAPFI25 (or neighborhood exploration with randomness * 0.1)."""
        bot = self._rapfi_bot
        if bot is None:
            raise RuntimeError("HeuristicBot is closed")
        return bot.select_move(board)

    def close(self):
        """Shuts down underlying engine process."""
        bot = getattr(self, '_rapfi_bot', None)
        if bot is not None:
            self._rapfi_bot = None
            bot.close()

    def __del__(self):
        self.close()


__all__ = ["HeuristicBot", "RapfiBot"]
