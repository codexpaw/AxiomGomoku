from math import isqrt
import pytest
import torch
from model.gomoku_transformer import KataGoGomokuNet
from model.killer_net import GomokuKillerNet
from training.packed_forward import make_packed_training_forward

@pytest.mark.parametrize("tactical",[False,True])
def test_top_left_crop_preserves_mixed_boards_and_input_gradient(tactical):
    torch.manual_seed(111)
    cls=GomokuKillerNet if tactical else KataGoGomokuNet
    net=cls(hidden_size=32,num_layers=2,num_heads=4).train()
    sizes=(5,9,15)
    x=torch.randn(sum(s*s for s in sizes),net.in_channels,requires_grad=True)
    with torch.no_grad():
        x[:,7]=1.
    y=torch.cat([torch.arange(s).repeat_interleave(s) for s in sizes])
    c=torch.cat([torch.arange(s).repeat(s) for s in sizes])
    lengths=torch.tensor([s*s for s in sizes],dtype=torch.int32)
    bounds=torch.cat((torch.zeros(1,dtype=torch.int32),lengths.cumsum(0,dtype=torch.int32)))
    ids=torch.arange(len(sizes)).repeat_interleave(lengths)
    limit=max(sizes)**2
    baseline=net.forward_packed(x,bounds,y,c,ids,limit)
    forward=make_packed_training_forward(net,torch.device("cpu"),False,tactical=tactical,top_left_readouts=True)
    got=forward(board_features=x,cu_seqlens=bounds,grid_y=y,grid_x=c,sample_indices=ids,max_seqlen=limit)
    for k in got:
        torch.testing.assert_close(got[k],baseline[k],atol=2e-5,rtol=2e-5)
    keys=("outcome_logits","policy_logits_packed") if tactical else ("wdl_logits","next_shape_loc_packed")
    ag,=torch.autograd.grad(sum(baseline[k].float().mean() for k in keys),x)
    bg,=torch.autograd.grad(sum(got[k].float().mean() for k in keys),x)
    torch.testing.assert_close(ag,bg,atol=2e-5,rtol=2e-5)
