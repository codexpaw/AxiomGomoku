import numpy as np
import pytest
from engine.gomoku_board import GomokuBoard
from model.feature_encoder import GomokuFeatureEncoder
from training.replay_buffer import ReplayBuffer

def game(size, length, seed):
    rng=np.random.default_rng(seed)
    b=GomokuBoard(size)
    enc=GomokuFeatureEncoder()
    selected=rng.permutation(size*size)[:length]
    states=[]
    for i in selected:
        states.append(enc.encode(b))
        if not b.step(*divmod(int(i),size)) or b.is_game_over:
            break
    return states

def args(states,size):
    policy=[np.eye(size*size,dtype=np.float32)[i%(size*size)] for i in range(len(states))]
    own=[np.zeros((size,size),np.float32) for _ in states]
    return states,policy,[(-1.)**i for i in range(len(states))],own

@pytest.mark.parametrize("size",[5,9,15,19,25])
def test_next_shape_exact_against_per_position_boards(size):
    for seed in range(8):
        states=game(size,18,seed)
        expected=[]
        exact=[i%3==0 for i in range(len(states))]
        for i,s in enumerate(states):
            n=np.zeros(size*size,dtype=np.float32)
            mask=0.
            if i+2<len(states):
                color=-1 if s[6,0,0]>.5 else 1
                sb,sa=states[i+1:i+3]
                index=np.flatnonzero(((sa[0]+sa[1])>.5)&((sb[0]+sb[1])<=.5))
                assert len(index)==1
                b=GomokuBoard(size)
                b.board=((sb[0]>.5).astype(np.int8)-(sb[1]>.5).astype(np.int8))*color
                b.current_player=color
                n=b.get_next_shape_loc(*divmod(int(index[0]),size),next_player=color).reshape(-1)
                mask=float(exact[i+1])
            expected.append((n,mask))
        class Probe(ReplayBuffer):
            def _insert_sample(self,*a,**k):
                calls.append((k["next_shape_loc"],k["next_shape_mask"], k["state_hash"]))
        calls=[]
        Probe(capacity=256).push_game(*args(states,size),board_size=size,is_full_search=exact)
        assert len(calls)==len(states)
        for i,((a,ma,h),(b,mb)) in enumerate(zip(calls,expected)):
            assert a.tobytes()==b.tobytes()
            assert ma==mb and h==GomokuFeatureEncoder.state_hash(states[i])

def test_bad_chronology_rejected_before_insertion():
    b=ReplayBuffer(capacity=256)
    s=game(9,5,13)
    s[2]=s[1].copy()
    with pytest.raises(ValueError,match="exactly one"):
        b.push_game(*args(s,9),board_size=9)
    assert len(b)==0

def test_pad_width_mismatching_size_rejected_as_before():
    b=ReplayBuffer(capacity=256)
    states=[np.pad(s,((0,0),(1,1),(1,1))) for s in game(9,5,33)]
    with pytest.raises(RuntimeError,match="Board array shape mismatch"):
        b.push_game(*args(states,9),board_size=9)
    assert len(b)==0

def test_directional_product_and_sharpness():
    b=GomokuBoard(5)
    x=b.compute_directional_reachability_map(25,sharpness_power=1)
    y=b.compute_directional_reachability_map(25,sharpness_power=2)
    assert x.dtype==y.dtype==np.float32
    assert x[0,0]==0 and x[2,2]>0  # one axis has zero reach at corners
    np.testing.assert_allclose(x.sum(),1.,rtol=1e-6)
    np.testing.assert_allclose(y,x**2/(x**2).sum(),rtol=1e-6,atol=1e-8)
    z=b.compute_directional_reachability_map(1,sharpness_power=1)
    np.testing.assert_array_equal(z,np.full((5,5),1/25,np.float32))
