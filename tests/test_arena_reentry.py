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


def test_complete_main_arena_plays_two_forty_game_matches(arena, monkeypatch):
    arena.champion_model = object()
    monkeypatch.setattr(module, "paired_sprt", lambda *_args, **_kwargs: {"decision": "accept_h1"})
    result = arena.evaluate_arena(board_size=9)
    assert result["champ_total"] == result["bot_total"] == 40
    assert sum(result["champ_pentanomial"]) == sum(result["bot_pentanomial"]) == 20


def test_killer_full_suite_and_both_tracks_run_past_old_ply_caps(monkeypatch, tmp_path):
    from types import SimpleNamespace

    import torch
    import training.killer_trainer as module
    from training.train import ArenaCancellation, GomokuTrainer

    class Model(torch.nn.Linear):
        def __init__(self, **_kwargs):
            super().__init__(1, 1)

        def load_checkpoint_state_dict(self, weights):
            self.load_state_dict(weights)

    class LongGame(ShortGame):
        def __init__(self, size):
            super().__init__()
            assert size == 15
            self.winner = None

        def compute_zobrist_hash(self):
            pass

        def is_legal_move(self, *_move):
            return not self.is_game_over

        def step(self, *_move):
            self.turns += 1
            self.current_player *= -1
            if self.turns == 35:
                self.is_game_over = True
                self.winner = 1

    class Engine(Candidate):
        def search(self, board, num_simulations, **_kwargs):
            assert isinstance(board, LongGame)
            assert num_simulations == 1200
            return None, None, 0

    class Defender(TrackingBot):
        def select_move(self, board):
            assert isinstance(board, LongGame)
            return super().select_move(board)

    model = Model()
    (tmp_path / "killer_net_best.pt").touch()
    monkeypatch.setattr(module, "load_checkpoint_data", lambda _: {"model_state": model.state_dict()})
    monkeypatch.setattr(module, "GomokuKillerNet", Model)
    monkeypatch.setattr(module, "GomokuBoard", LongGame)
    monkeypatch.setattr(module, "KillerMCGS", Engine)
    monkeypatch.setattr(module, "HeuristicBot", Defender)
    def load(path):
        assert path == tmp_path
        return [SimpleNamespace(board=[0] * 225) for _ in range(151)]
    monkeypatch.setattr(module, "load_positions", load)

    trainer = module.KillerTrainer.__new__(module.KillerTrainer)
    trainer.save_dir = tmp_path
    result = trainer.evaluate_tactical_suite(board_size=9, suite_dir=tmp_path, snapshot=model)
    assert result["board_size"] == 15
    assert result["duel_games"] == 302
    assert result["blind_puzzles"] == result["cand_solved"] == result["champ_solved"] == 151

    stop = ArenaCancellation(threading.Event(), threading.Event())
    assert not stop.is_set()
    stop.training_stop.set()
    assert trainer.evaluate_tactical_suite(suite_dir=tmp_path, snapshot=model, stop_event=stop)["cancelled"]

    import inspect
    assert inspect.signature(GomokuTrainer).parameters["steps_per_game"].default == 1
