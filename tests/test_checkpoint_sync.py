import pytest
import torch
from model.gomoku_transformer import KataGoGomokuNet
from training.persistence import checkpoint_round_state, model_sync_pairs

def test_champion_does_not_treat_absolute_step_as_round_progress():
    assert checkpoint_round_state(dict(step=5000,winrate=.6),1000)==(1000,0,False,False)
    assert checkpoint_round_state(dict(step=6000,round_total_steps=1000,round_curr_step=469),10)==(1000,469,False,True)
    assert checkpoint_round_state(dict(step=6000,round_total_steps=1000,round_curr_step=1000,is_training_completed=True),10)==(1000,1000,True,False)
    assert checkpoint_round_state(dict(step=6000,round_total_steps=1000,round_curr_step=1000),10)==(1000,1000,False,False)
    assert checkpoint_round_state(dict(step=6000,round_total_steps=1000,round_curr_step=2000),10)==(10,0,False,False)

@pytest.mark.parametrize("device", ["cpu","cuda"])
def test_identical_hot_sync_matches_checkpoint_loading(device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not present")
    opts=dict(hidden_size=32,num_layers=2,num_heads=4)
    src, dst, ref = [KataGoGomokuNet(**opts).to(device) for _ in range(3)]
    dst.eval(); ref.eval()
    pairs=model_sync_pairs(dst,src)
    original=tuple(x.data_ptr() for x,_ in pairs)
    prior=tuple(x._version for x,_ in pairs)
    dst.rope_2d.get_cos_sin_cached(9,torch.device(device),torch.float32)
    assert dst.rope_2d._cached_tables
    with torch.no_grad():
        for x,y in pairs: x.copy_(y)
        dst.rope_2d._cached_tables.clear()
    ref.load_state_dict(src.state_dict(),strict=True)
    assert original == tuple(x.data_ptr() for x,_ in pairs)
    assert all(x._version > b for (x,_),b in zip(pairs,prior))
    assert all(torch.equal(x,ref.state_dict()[name]) for name,x in dst.state_dict().items())
    a=dst.rope_2d.get_cos_sin_cached(9,torch.device(device),torch.float32)
    b=ref.rope_2d.get_cos_sin_cached(9,torch.device(device),torch.float32)
    assert all(torch.equal(x,y) for x,y in zip(a,b))

def test_state_sync_rejects_changed_shapes():
    with pytest.raises(ValueError,match="tensor mismatch"):
        model_sync_pairs(torch.nn.Linear(3,4),torch.nn.Linear(3,6))
