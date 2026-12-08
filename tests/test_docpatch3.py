import numpy as np
import pytest
import torch
from engine import genius_tss_ext
from model.killer_net import GomokuKillerNet
from training.curriculum_manager import CurriculumManager
from training.killer_replay_buffer import KillerReplayBuffer
@pytest.mark.parametrize('stem',['cnn','mlp'])
@pytest.mark.parametrize('old_c',[17,19])
def test_legacy_checkpoint_preserves_function(stem,old_c):
    kw=dict(hidden_size=32,num_layers=2,num_heads=4,stem_type=stem)
    old=GomokuKillerNet(old_c,**kw).eval()
    new=GomokuKillerNet(21,**kw).eval()
    new.load_checkpoint_state_dict(old.state_dict())
    x=torch.randn(1,old_c,9,9)
    y=torch.randn(1,21,9,9)
    y[:,:old_c-1]=x[:,:old_c-1];y[:,20]=x[:,old_c-1]
    mask=torch.ones((1,81),dtype=torch.bool)
    with torch.inference_mode():
        a=old(x,candidate_mask=mask);b=new(y,candidate_mask=mask)
    for k in a: torch.testing.assert_close(a[k],b[k],rtol=2e-5,atol=5e-6)
def test_soft_belief_is_validated_and_proof_one_hot():
    b=KillerReplayBuffer(20)
    x=np.zeros((19,9,9),np.float32)
    m=np.ones(81,bool)
    b.add_observation(x,0,m,belief=[6,2,2])
    np.testing.assert_allclose(b.win_buffer[0].belief,[.6,.2,.2])
    with pytest.raises(ValueError): b.add_observation(x,1,m,belief=[2,-1,1])
    b.add_observation(x,1,m,verified=True,belief=[1,0,0])
    np.testing.assert_array_equal(b.loss_buffer[0].belief,[0,1,0])
def test_both_stage_entrypoints_require_games_and_steps():
    c=CurriculumManager(min_games_per_stage=2,min_steps_per_stage=3)
    assert c.update_progress(0.1,10) is None
    assert c.check_progression(1.0,10) is None
    stage=c.get_status()["stage"]
    for _ in range(2): c.record_game(c.current_size,game_stage=stage)
    assert c.update_progress(0.1,2) is None
    assert c.check_progression(1.0,2) is None
    assert c.update_progress(0.1,3)==2
def test_two_sleeping_planes_and_cross_axis_candidates():
    s=genius_tss_ext.GeniusPastimeSolver(15)
    b=np.zeros((15,15),dtype=np.int32)
    b[7,6]=b[6,7]=1
    b[0,0]=b[0,4]=-1
    s.set_board(b,1)
    f=s.get_parallel_candidates(1,True)
    assert f["planes"].shape==(11,15,15)
    assert f["planes"][7,0,2] and f["planes"][8,7,7] and f["planes"][10,7,7]
    np.testing.assert_array_equal(np.flatnonzero(f["planes"][10]),f["moves"])
