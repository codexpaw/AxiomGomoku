import numpy as np
import torch
from types import SimpleNamespace
from engine import genius_tss_ext as tss
from engine.gomoku_board import GomokuBoard
from model.killer_feature_encoder import KillerFeatureEncoder
from mcgs.killer_mcgs import KillerMCGS

def test_knight_move_reaches_real_native_mcg_search(monkeypatch):
    b = GomokuBoard(9)
    b.step(4,4); b.step(0,8)
    knight = 5*9 + 6
    encoder=KillerFeatureEncoder()
    initial, proposal, _=encoder.encode(b)
    assert knight not in proposal and initial[20].flat[knight]==0
    assert initial[7].flat[knight]==1
    native=tss.GeniusPastimeSolver(9)
    engine=KillerMCGS(torch.nn.Linear(1,1),device='cpu')
    class AlwaysUnknown:
        set_board=staticmethod(native.set_board)
        get_parallel_candidates=staticmethod(native.get_parallel_candidates)
        def solve(self,**kwargs):
            return SimpleNamespace(status=tss.TSS_TIMEOUT)
    monkeypatch.setattr(engine,'get_tss_solver',lambda n:AlwaysUnknown())
    engine.proof_guide_evals=0
    counts=[0,0]
    def debug_call(model, feats, masks, dtype, **kw):
        f=feats.numpy();m=masks.numpy()
        np.testing.assert_array_equal(m,(f[:,7]>0.5).reshape(len(f),-1))
        empty=(1-(f[:,0]+f[:,1])).reshape(len(f),-1)>0.5
        np.testing.assert_array_equal(m,empty)
        p=masks.float()
        for i,feature in enumerate(f):
            if np.array_equal(feature,initial):
                p[i].zero_(); p[i,knight]=1
                counts[0]+=1
            else:
                counts[1]+=1
                live=GomokuBoard(9)
                live.current_player=1 if feature[6,0,0]>0.5 else -1
                live.board=(feature[0]-feature[1]).astype(np.int32)*live.current_player
                check,_,_=encoder.encode(live)
                np.testing.assert_allclose(feature,check,atol=1e-6)
        p=p/p.sum(1,keepdim=True)
        return {'policy_probs':p,'outcome_probs':torch.tensor([[.33,.33,.34]]).expand(len(f),3)}
    monkeypatch.setattr('mcgs.killer_mcgs.search_forward',debug_call)
    _,p,m=engine.search(b,num_simulations=1,batch_k=1)
    assert m==knight and p[knight]>0 and counts[0]==1 and counts[1]>=1

def test_single_stone_twos_are_not_an_active_tactic():
    s=tss.GeniusPastimeSolver(9)
    # Exhaust every single stone position, both colors, against both directions.
    for stone in (1,-1):
        for q in range(81):
            g=np.zeros((9,9),np.int32)
            g.flat[q]=stone
            s.set_board(g,1)
            for player in (1,-1):
                info=s.get_parallel_candidates(player,True)
                assert not info['planes'][:6].any()
                assert info['planes'][8 if player==stone else 9].any()

def test_quiet_seed_continues_within_budget_and_only_adds_policy_samples(monkeypatch):
    from training.killer_replay_buffer import KillerReplayBuffer
    from training.train_killer import KillerOpponentPool

    n = 19
    seed = np.zeros((n, n), np.int32)
    seed[5, 5] = 1
    replay = KillerReplayBuffer(100)
    pool = KillerOpponentPool(
        None, KillerFeatureEncoder(), replay, torch.device("cpu"),
        num_simulations=1,
    )

    class Trace:
        last_proof = None

        def __init__(self):
            self.budgets = []

        def clear_transposition_table(self):
            pass

        def search(self, board, *, num_simulations, root_exploration, **kwargs):
            self.budgets.append(num_simulations)
            assert root_exploration
            # Spacing out the stones keeps the rollout nonterminal. Use a
            # legal-move iterator independent of the expected search count.
            move = next(r * n + c for r in range(0, n, 5) for c in range(0, n, 5)
                        if board.is_legal_move(r, c))
            policy = np.zeros(n * n, np.float32)
            policy[move] = 1
            return np.array([.33, .33, .34]), policy, move

    trace = Trace()
    monkeypatch.setattr(pool, "get_thread_mcgs", lambda: trace)
    added = pool.generate_single_game(seed=(seed, -1))

    # Each search costs at least one simulation and the game-wide budget is 12.
    assert trace.budgets == [1] * 12
    assert 0 < added == len(replay.policy_buffer) < len(trace.budgets)
    assert not (len(replay.win_buffer) or len(replay.loss_buffer) or len(replay.none_buffer))
    for row in replay.policy_buffer:
        assert not row.verified and not row.belief.any()
        assert row.target_move >= 0 and row.candidate_mask[row.target_move]
