import queue
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from engine import genius_tss_ext as tss
from engine.gomoku_board import GomokuBoard
from mcgs.killer_mcgs import KillerMCGS
from mcgs.pure_mcgs import PureMCGS
from model.killer_feature_encoder import KillerFeatureEncoder
from training.train import GomokuTrainer

def test_sleeping_two_on_edge_is_on_without_an_option():
    g=np.zeros((9,9),np.int32)
    g[0,0]=1
    s=tss.GeniusPastimeSolver(9);s.set_board(g,1)
    c=s.get_parallel_candidates(1)
    assert c['planes'][8,0,4]
    assert 4 in s.get_parallel_candidates(1, True)['moves']
    with pytest.raises(TypeError):
        s.get_parallel_candidates(1, include_sleeping_twos=False)
    b=GomokuBoard(9);b.board=g.copy()
    f, m, _=KillerFeatureEncoder().encode(b)
    assert f[18,0,4] and f[20,0,4] and 4 in m

@pytest.mark.parametrize('rule', ['standard','renju'])
def test_non_freestyle_never_enters_freestyle_search(rule):
    b=GomokuBoard(9,rule=rule)
    with pytest.raises(ValueError,match='search_rules'):
        KillerFeatureEncoder().encode(b)
    with pytest.raises(ValueError,match='search_rules'):
        PureMCGS.search(object(),b)
    with pytest.raises(ValueError,match='search_rules'):
        PureMCGS.search_gumbel(object(),b)
    with pytest.raises(ValueError,match='search_rules'):
        KillerMCGS._search(object(),b,check_revision=lambda:True)

def test_gradients_monitor_uses_true_per_parameter_norms():
    m=torch.nn.ParameterDict({'cold':torch.nn.Parameter(torch.zeros(1)),
                              'hot':torch.nn.Parameter(torch.zeros(2))})
    m['cold'].grad=torch.tensor([0.0])
    m['hot'].grad=torch.tensor([3.0,4.0])
    out=GomokuTrainer._monitor_and_clip_gradients(SimpleNamespace(model=m))
    assert out == dict(total_grad_norm=5.0,min_grad_norm=0.0,max_grad_norm=5.0,
                       vanishing_count=1,vanishing_layers=['cold'])
    assert torch.linalg.vector_norm(m['hot'].grad).item()==pytest.approx(1.0)

def test_workers_consume_each_queue_seed_once():
    stop=threading.Event()
    q=queue.Queue()
    for i in range(61):q.put(i)
    received=[]
    def consume(*,stop_event,seed):
        assert stop_event is stop
        received.append(seed)
        if len(received)==61:stop.set()
        return 1
    x=SimpleNamespace(stop_event=stop,tactical_seed_queue=q,
                      killer_pool=SimpleNamespace(generate_single_game=consume),
                      grant_killer_samples=lambda n:None)
    workers=[threading.Thread(target=GomokuTrainer._async_killer_worker,args=(x,)) for _ in range(2)]
    for w in workers:w.start()
    for w in workers:w.join(1)
    stop.set()
    for w in workers:w.join()
    assert sorted(received)==list(range(61))

def test_exact_full_status_has_whole_position_horizon():
    g=np.zeros((5,5),np.int32)
    g[np.arange(5),[0,2,4,1,3]]=-1
    g[0,1]=g[1,0]=g[3,3]=g[4,2]=1
    s=tss.GeniusPastimeSolver(5); s.set_board(g,1)
    for name in ['solve','solve_play']:
        fn=getattr(s,name)
        s.node_budget=20000
        r=fn(1,100)
        assert r.status==tss.TSS_NONE and s.telemetry.exhaustive_plies==int(np.sum(g==0))
        s.node_budget=5
        for limit in (0,100):
            r=fn(1,limit)
            assert s.telemetry.total_nodes<=s.node_budget
            assert r.status==tss.TSS_TIMEOUT or s.telemetry.exhaustive_plies==int(np.sum(g==0))
