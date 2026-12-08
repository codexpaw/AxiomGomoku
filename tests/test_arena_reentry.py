import threading

import numpy as np
import pytest

import training.opponent_pool as module


class ShortGame:
    def __init__(self):
        self.current_player = 1
        self.is_game_over = False
        self.winner = 0
        self.turns = 0

    def copy(self):
        return ShortGame()

    def step(self, *_move):
        self.turns += 1
        self.current_player *= -1
        self.is_game_over = self.turns == 2


class TrackingBot:
    def __init__(self, **settings):
        self.settings = settings
        self.close_count = 0
        self.select_count = 0
        self.fail = False

    def clear_cache(self):
        assert self.close_count == 0

    def select_move(self, _board):
        assert self.close_count == 0
        self.select_count += 1
        if self.fail:
            raise RuntimeError("synthetic failure")
        return 0, 0

    def close(self):
        self.close_count += 1


class Candidate:
    def __init__(self, *_args, **_kwargs):
        pass

    def clear_transposition_table(self):
        pass

    def search(self, _board, **_kwargs):
        return np.eye(1, 81, dtype=np.float32)[0], 0, None, None


@pytest.fixture
def arena(monkeypatch):
    monkeypatch.setattr(module, "HeuristicBot", TrackingBot)
    monkeypatch.setattr(module, "BatchedMCGS", Candidate)
    pool = module.OpponentPool(None, None, "cpu")
    pool._make_arena_opening = lambda *_args: ShortGame()
    return pool


def play(pool, **kwargs):
    return pool.evaluate_arena(board_size=9, sims=1, champ_games=0, bot_games=2, **kwargs)


def test_repeated_arena_reuses_custom_bot_until_owner_closes(arena):
    bot = arena.heuristic_bot
    assert bot.settings == {"randomness": 0.05}
    first, second = play(arena), play(arena)
    assert first == second
    assert first["bot_total"] == first["bot_draws"] == 2
    assert arena.heuristic_bot is bot and bot.select_count == 4 and bot.close_count == 0
    arena.close()
    arena.close()
    assert bot.close_count == 1 and arena.heuristic_bot is None
    assert play(arena)["bot_total"] == 0


def test_arena_cancellation_and_failure_do_not_close_shared_bot(arena):
    bot = arena.heuristic_bot
    event = threading.Event()
    event.set()
    assert play(arena, stop_event=event) == {"cancelled": True}
    bot.fail = True
    with pytest.raises(RuntimeError, match="synthetic failure"):
        play(arena)
    assert arena.heuristic_bot is bot and bot.close_count == 0
    bot.fail = False
    assert play(arena)["bot_total"] == 2
    arena.close()
    assert bot.close_count == 1
