import numpy as np
from engine import genius_tss_ext
from engine.gomoku_board import GomokuBoard
from model.killer_feature_encoder import KillerFeatureEncoder

def test_extended_candidate_mask_does_not_change_opening_detector():
    n=15
    b=np.zeros((n,n),dtype=np.int32)
    s=genius_tss_ext.GeniusPastimeSolver(n)
    for r,c in [(7,0),(7,4)]: b[r,c]=1
    s.set_board(b,1)
    a=s.get_parallel_candidates(1)
    c=s.get_parallel_candidates(1,include_sleeping_threes=True)
    assert a['moves']==[] and 7*n+2 in c['moves']
    np.testing.assert_array_equal(np.flatnonzero(c['planes'][10]),c['moves'])
    p=GomokuBoard(n)
    p.board[:]=b
    f,m,_=KillerFeatureEncoder().encode(p,s,n)
    assert m==c['moves']
    np.testing.assert_array_equal(f[20],c['planes'][10])
    s.set_board(np.zeros_like(b),1)
    assert s.get_parallel_candidates(1)['moves']==[]
    assert len(s.get_parallel_candidates(1,True)['moves'])==25

def test_extended_candidates_preserve_forced_replies():
    n=15
    b=np.zeros((n,n),dtype=np.int32)
    b[7,4]=1
    b[7,5:9]=-1
    b[2,2:4]=1
    s=genius_tss_ext.GeniusPastimeSolver(n)
    s.set_board(b,1)
    assert s.get_parallel_candidates(1,True)['moves']==[7*n+9]
