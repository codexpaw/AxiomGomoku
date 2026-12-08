import inspect
import os
from concurrent.futures import ThreadPoolExecutor
import threading

import pytest
import torch
from engine.gomoku_board import GomokuBoard
from engine.heuristic_bot import HeuristicBot
from engine.rapfi_bot import RapfiBot
import training.opponent_pool as module


class NullSearch:
    def __init__(self, *_args, **_kwargs):
        pass


class TrackingBot:
    def __init__(self, **options):
        self.options = options
        self.closed = 0
        self.fail_close = False

    def close(self):
        self.closed += 1
        if self.fail_close:
            raise ValueError("synthetic close failure")


def test_pool_close_reaps_warmup_and_worker_bots_and_blocks_new_acquisition(monkeypatch):
    monkeypatch.setattr(module, "HeuristicBot", TrackingBot)
    monkeypatch.setattr(module, "BatchedMCGS", NullSearch)
    pool = module.OpponentPool(None, None, torch.device("cpu"))
    warmup = pool.get_thread_heuristic_bot()
    arena = pool.heuristic_bot
    barrier = threading.Barrier(2)

    def worker():
        strong = pool.get_thread_heuristic_bot()
        assert strong is pool.get_thread_heuristic_bot()
        weak = pool.get_thread_heuristic_bot(is_weak=True)
        assert strong.options == {"randomness": 0.05}
        assert weak.options == {"randomness": 0.5}
        barrier.wait(timeout=5)
        return strong, weak

    with ThreadPoolExecutor(max_workers=2) as workers:
        results = [workers.submit(worker) for _ in range(2)]
        worker_bots = [b for future in results for b in future.result(timeout=10)]
    all_bots = [arena, warmup, *worker_bots]
    assert len({id(b) for b in all_bots}) == 6
    assert all(b.closed == 0 for b in all_bots)
    warmup.fail_close = True
    with pytest.raises(ExceptionGroup, match="Failed to close"):
        pool.close()
    pool.close()
    assert all(b.closed == 1 for b in all_bots)
    assert pool.heuristic_bot is None
    with pytest.raises(RuntimeError, match="OpponentPool is closed"):
        pool.get_thread_heuristic_bot()
    with ThreadPoolExecutor(max_workers=1) as worker:
        future = worker.submit(pool.get_thread_heuristic_bot, is_weak=True)
        with pytest.raises(RuntimeError, match="OpponentPool is closed"):
            future.result(timeout=5)


def test_legacy_rapfi_options_are_unused(monkeypatch, tmp_path):
    fake_rapfi = tmp_path / "fake-instance"
    fake_rapfi.touch()
    monkeypatch.setattr("engine.rapfi_bot._find_rapfi_executable", lambda: (tmp_path, fake_rapfi))
    assert not {"depth", "max_branch", "use_rapfi"}.intersection(inspect.signature(HeuristicBot).parameters)
    bot = HeuristicBot(depth=1, max_branch=1, use_rapfi=False, time_limit_ms=25)
    raw = bot._rapfi_bot
    assert raw.time_limit_ms == 25
    assert raw.proc is None
    assert not hasattr(raw, "depth") and not hasattr(raw, "max_branch")
    assert not hasattr(bot, "depth") and not hasattr(bot, "max_branch")
    # Retain the existing external positional contract in the protocol adapter.
    assert RapfiBot(25, 1, 1).time_limit_ms == 25
    bot.close()
    with pytest.raises(RuntimeError, match="HeuristicBot is closed"):
        bot.select_move(GomokuBoard(9))


@pytest.mark.skipif(os.getenv("GOMOKU_TEST_REAL_RAPFI") != "1", reason="requires installed local Rapfi")
def test_pool_close_reaps_all_real_worker_processes(monkeypatch):
    monkeypatch.setattr(module, "BatchedMCGS", NullSearch)
    pool = module.OpponentPool(None, None, torch.device("cpu"))
    barrier = threading.Barrier(2)
    def boot(bot):
        raw = bot._rapfi_bot
        raw.time_limit_ms = 25
        raw.randomness = 0.0
        board = GomokuBoard(9)
        assert board.step(4, 4)
        assert board.is_legal_move(*bot.select_move(board))
        assert raw.proc is not None and raw.proc.poll() is None
        return raw.proc
    def worker(weak):
        barrier.wait(timeout=10)
        return boot(pool.get_thread_heuristic_bot(is_weak=weak))
    try:
        processes = [boot(pool.get_thread_heuristic_bot())]
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(worker, weak) for weak in (False, True)]
            processes += [f.result(timeout=15) for f in futures]
        assert len({p.pid for p in processes}) == 3
        assert all(p.poll() is None for p in processes)
    finally:
        pool.close()
    assert all(p.poll() is not None for p in processes)
