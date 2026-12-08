import threading

import numpy as np
import pytest
import torch

from engine.gomoku_cpp import FastBoard, FastMCGSEngine, SearchCancelled
from engine.gomoku_board import GomokuBoard
from mcgs.pure_mcgs import PureMCGS
from mcgs.killer_mcgs import KillerMCGS


def policy_and_value(f, legal):
    scores = torch.arange(1, legal.shape[-1] + 1, dtype=torch.float32)
    return scores.expand(len(f), -1).contiguous(), torch.zeros(len(f))


def calls_for(kind):
    n=9
    b=FastBoard(n)
    grid=np.zeros((n,n),dtype=np.int8)
    grid[4,4]=1
    grid[4,5]=-1
    b.set_board(grid,1)
    prior=np.full(n*n,1/n/n,dtype=np.float32)
    mask=(grid.ravel()==0).astype(np.uint8)
    def call(e,cb,stop=None,sims=128):
        if kind=="puct":
            return e.search(b,sims,0.,False,.3,0.,n,cb,-1,.75,8,should_stop=stop)
        if kind=="gumbel":
            return e.search_gumbel(b,sims,8,n,cb,50.,.1,.75,8,should_stop=stop)
        return e.search_subspace(b,sims,0.,mask,prior,8,cb,0.,should_stop=stop)
    return b,call


@pytest.mark.parametrize("kind",["puct","gumbel","subspace"])
def test_preserves_graph_on_precancel_and_reuses_after_mid_cancel(kind):
    b,call=calls_for(kind)
    e=FastMCGSEngine()
    expected=call(e,policy_and_value,sims=16)
    old_visits=e.stats()["root_visits"]
    assert old_visits>0
    calls=0
    def never(*args):
        pytest.fail("pre-cancel must not evaluate")
    with pytest.raises(SearchCancelled):
        call(e,never,lambda:True)
    assert e.stats()["root_visits"]==old_visits
    # Fresh graph so PUCT must enter the asynchronous multi-wave path.
    e.reset()
    ev=threading.Event()
    entered=threading.Event()
    def setter():
        assert entered.wait(4.)
        ev.set()
    def eval_cb(*args):
        nonlocal calls
        calls+=1
        if calls==3:
            entered.set()
            assert ev.wait(3.)
        return policy_and_value(*args)
    bg=threading.Thread(target=setter)
    bg.start()
    try:
        with pytest.raises(SearchCancelled):
            call(e,eval_cb,ev.is_set,sims=500)
    finally:
        entered.set()
        bg.join(5.)
    assert not bg.is_alive()
    assert calls==3
    assert e.stats().get("in_flight",0)==0
    assert e.stats().get("root_visits",0)==0
    out=call(e,policy_and_value,sims=16)
    assert out[2]>=0 and e.stats()["in_flight"]==0
    if kind!="gumbel":
        np.testing.assert_array_equal(out[0],expected[0])
        assert out[1:3]==expected[1:3]


@pytest.mark.parametrize("kind",["puct","subspace"])
def test_false_predicate_preserves_exact_deterministic_search(kind):
    _,call=calls_for(kind)
    base,test=FastMCGSEngine(),FastMCGSEngine()
    a=call(base,policy_and_value)
    b=call(test,policy_and_value,lambda:False)
    np.testing.assert_array_equal(a[0],b[0])
    assert a[1:]==b[1:]
    assert base.stats()==test.stats()


@pytest.mark.parametrize("method",[PureMCGS.search,PureMCGS.search_gumbel,KillerMCGS.search])
def test_wrapper_precancel_precedes_model_access(method):
    stop=threading.Event(); stop.set()
    with pytest.raises(SearchCancelled):
        method(object(),GomokuBoard(9),stop_event=stop)


def test_killer_blind_cancelled_mid_search_is_not_a_loss(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from training import killer_trainer as kt
    stop=threading.Event()
    cleanup=[]
    class FakeDefender:
        def __init__(self, **kwargs): pass
        def clear_cache(self): pass
        def close(self): cleanup.append("closed")
    class FakeMCGS:
        def __init__(self,*args,**kwargs): pass
        def clear_transposition_table(self): pass
        def search(self,*args,**kwargs):
            assert kwargs["stop_event"] is stop
            stop.set()
            raise SearchCancelled("MCGS search cancelled")
    monkeypatch.setattr(kt,"KillerMCGS",FakeMCGS)
    monkeypatch.setattr(kt,"HeuristicBot",FakeDefender)
    t=SimpleNamespace(puzzle_pool={9:[(np.zeros((9,9),np.int8),1)]}, save_dir=tmp_path)
    got=kt.KillerTrainer.evaluate_tactical_suite(t,board_size=9,
        num_puzzles=1,num_duels=0,snapshot=torch.nn.Linear(1,1),stop_event=stop)
    assert got=={"cancelled":True,"is_promoted":False}
    assert cleanup==["closed"]


def test_killer_duel_deadline_discards_partial_pair(monkeypatch,tmp_path):
    from types import SimpleNamespace
    from training import killer_trainer as kt
    class Stop:
        deadline=100.
        def is_set(self): return False
    clock=[0.]
    def missing(*args,**kwargs): raise FileNotFoundError
    class FakeModel(torch.nn.Linear):
        def load_checkpoint_state_dict(self, state):
            return self.load_state_dict(state, strict=True)
    def make_model(**kwargs): return FakeModel(1, 1)
    class FakeMCGS:
        def __init__(self,*args,**kwargs): pass
        def clear_transposition_table(self): pass
        def search(self,*args,**kwargs):
            stop=kwargs["stop_event"]
            assert not stop.is_set()
            # Current task is evaluated with a 45% sub-deadline.
            clock[0]=46.
            assert stop.is_set()
            raise SearchCancelled("MCGS search cancelled")
    monkeypatch.setattr(kt,"KillerMCGS",FakeMCGS)
    monkeypatch.setattr(kt,"HeuristicBot",missing)
    monkeypatch.setattr(kt,"GomokuKillerNet",make_model)
    monkeypatch.setattr(kt,"time",SimpleNamespace(monotonic=lambda:clock[0]))
    net=make_model()
    torch.save({"model_state":net.state_dict()},tmp_path/"killer_net_best.pt")
    t=SimpleNamespace(puzzle_pool={9:[(np.zeros((9,9),np.int8),1)]},
                      save_dir=tmp_path,raw_model=net,step_count=3)
    got=kt.KillerTrainer.evaluate_tactical_suite(t,board_size=9,
        num_puzzles=1,num_duels=1,snapshot=net,stop_event=Stop())
    assert got["duel_games"]==0 and got["duel_unresolved_pairs"]==1
    assert not got["is_promoted"] and not got.get("error")
