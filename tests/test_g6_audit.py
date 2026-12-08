import numpy as np
from engine import genius_tss_ext as t

def g6_board():
    b=np.zeros((9,9),dtype=np.int32)
    b.flat[[11,24,34,50,61,66,70]]=1
    b.flat[[0,6,14,19,27,41,57]]=-1
    return b

def test_full_dfpn_covers_the_quiet_g6_win_with_requested_bound():
    for budget_arg in ((),(-1,)):
        s=t.GeniusPastimeSolver(9)
        s.set_board(g6_board(),1)
        r=s.solve_dfpn(1,7,1000,*budget_arg)
        assert r.status==t.TSS_WIN and r.best_move==51 and r.depth==7 and r.proof
        s.set_board(g6_board(),1)
        a=s.solve_dfpn(1,5,1000,*budget_arg)
        assert a.status==t.TSS_NONE and s.telemetry.exhaustive_plies==5
    s=t.GeniusPastimeSolver(9)
    s.set_board(g6_board(),1)
    r=s.solve_dfpn(1,7,1000,2)
    assert r.status==t.TSS_NONE_TIMEOUT and not s.telemetry.exhaustive_plies

def test_full_play_last_move_draw_not_a_timeout():
    b=np.array([[1,-1,-1,1,1],[-1,1,-1,-1,-1],[1,1,0,1,-1],
                [-1,1,1,-1,1],[1,-1,-1,-1,1]],dtype=np.int32)
    s=t.GeniusPastimeSolver(5)
    s.set_board(b,1)
    r=s.solve_play(1,100)
    assert r.status==t.TSS_NONE and s.telemetry.exhaustive_plies==1
