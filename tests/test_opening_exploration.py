from types import SimpleNamespace

import numpy as np
import pytest

from engine.gomoku_board import GomokuBoard
from training import opponent_pool as opp


@pytest.mark.parametrize("source, opening_plies, ai_color, pcr", [
    ("self_play", 0, 1, 0.0),
    ("self_play", 5, 1, 0.0),
    *[("puzzle", n, 1, p) for n in (6,7,8) for p in (0.0,1.0)],
    *[("vs_heuristic", n, side, p) for n in (6,7,8) for side in (1,-1) for p in (0.0,1.0)],
])
def test_exploration_is_relative_to_completed_opening(monkeypatch, source, opening_plies, ai_color, pcr):
    # Finish real legal games, but observe the actual search dispatch rather
    # than guessing whether a changed move was due to noise or model priors.
    pool = opp.OpponentPool.__new__(opp.OpponentPool)
    pool.heuristic_bot = object()
    pool.tactical_seed_queue = None
    pool.encoder = SimpleNamespace(encode=lambda b, **kw: b.board.copy())
    gen = np.random.default_rng(733)
    ordered = list(map(int, gen.permutation(81)))
    calls = []

    def pick(b):
        return next(divmod(idx,9) for idx in ordered if not b.board.flat[idx])

    def opening(b, **kw):
        for _ in range(opening_plies):
            b.step(*pick(b))
        assert len(b.move_history) == opening_plies and not b.is_game_over

    def search(board, *, num_simulations, add_dirichlet_noise=False, mode="plain", **kwargs):
        row,col = pick(board)
        idx = 9*row+col
        calls.append((len(board.move_history) - opening_plies, board.current_player,
                      num_simulations, add_dirichlet_noise, mode, kwargs.get("temperature")))
        probs = np.zeros(81, dtype=np.float32)
        probs[idx] = 1.
        engine.last_probe["selected_move"] = idx
        return probs, 0.0, None, SimpleNamespace(children={})

    engine = SimpleNamespace(
        clear_transposition_table=lambda: None,
        search=search, search_gumbel=lambda *args, **kw: search(*args, mode="gumbel", **kw),
        last_probe={"t_lock_wait":0.0, "t_gpu_fwd":0.0, "t_cpu_sync":0.0},
    )
    pool.get_thread_mcts = lambda: engine
    pool.get_thread_heuristic_bot = lambda **kw: SimpleNamespace(select_move=pick)
    pool._init_natural_opening = opening

    # Initializer selector, AI color, bot strength. Subsequent draws drive PCR.
    prefix=[]
    if source == "self_play":
        prefix.append(.99 if opening_plies == 0 else .60)
    elif source == "vs_heuristic":
        prefix.append(.10)
    prefix.extend([.25 if ai_color == 1 else .75, .75])
    rng = iter(prefix)
    monkeypatch.setattr(opp.random, "random", lambda: next(rng, .50))

    result = pool.generate_game(9,source_mode=source,fast_sims=20,deep_sims=140,
                                full_search_prob=pcr,allow_bot_learning=False)
    assert result["length"] >= 10 and result["source"] == source
    np.testing.assert_array_equal([np.count_nonzero(b) for b in result["states"]],
                                  np.arange(opening_plies, opening_plies+result["length"]))
    expected_plies = []
    for ply in range(result["length"]):
        side = 1 if (ply + opening_plies)%2 == 0 else -1
        if source == "vs_heuristic" and side != ai_color:
            assert not result["is_full_search"][ply] and result["search_values"][ply] is None
            continue
        expected_plies.append(ply)
        got = calls[len(expected_plies)-1]
        noisy = ply < 6
        deep = noisy or pcr == 1.
        assert got[:5] == (ply, side, 140 if deep else 20, noisy, "plain" if deep else "gumbel")
        if deep:
            absolute = opening_plies + ply
            assert got[5] == (1.0 if absolute < 6 else .5 if absolute < 12 else .2)
        assert result["is_full_search"][ply] == deep
        assert result["policy_valid"][ply]
    assert [x[0] for x in calls] == expected_plies
    assert any(p < 6 for p in expected_plies) and any(p >= 6 for p in expected_plies)
