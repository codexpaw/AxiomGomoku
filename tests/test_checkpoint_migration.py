import pytest
import torch
from torch import nn

from model.gomoku_transformer import KataGoGomokuNet
from model.killer_net import GomokuKillerNet


@pytest.mark.parametrize("cls,missing", [(KataGoGomokuNet, "q_readout_head.project.weight"),
                                        (GomokuKillerNet, "outcome_readout_head.qkv.weight")])
def test_native_strict_and_partial_semantics(cls,missing):
    model=cls(hidden_size=32,num_layers=1,num_heads=4)
    sd=model.state_dict()
    del sd[missing]
    with pytest.raises(RuntimeError,match=missing):
        model.load_state_dict(sd,strict=True)
    assert model.load_state_dict(sd,strict=False).missing_keys == [missing]
    assert missing in model.load_state_dict({"rope_2d.base_theta":sd["rope_2d.base_theta"]},
                                            strict=False).missing_keys
    with pytest.raises(RuntimeError,match=missing):
        model.load_checkpoint_state_dict(sd)


@pytest.mark.parametrize("cls",[KataGoGomokuNet,GomokuKillerNet])
def test_rope_nested_strict_assign_and_opt_in(cls):
    m=cls(hidden_size=32,num_layers=1,num_heads=4)
    wraps=nn.Sequential(m)
    sd=wraps.state_dict()
    del sd["0.rope_2d.head_cross"]
    with pytest.raises(RuntimeError,match="0.rope_2d.head_cross"):
        wraps.load_state_dict(sd,strict=True)
    assert wraps.load_state_dict(sd,strict=False).missing_keys == ["0.rope_2d.head_cross"]
    old={k.removeprefix("0."):v.detach().clone() for k,v in sd.items()}
    prefixed={"_orig_mod."+k:v for k,v in old.items()}
    with pytest.warns(RuntimeWarning,match="independent-axis RoPE"):
        m.load_checkpoint_state_dict(prefixed,assign=True)
    assert m.rope_2d.head_cross.count_nonzero() == 0
    assert m.token_stem.input_proj.weight.data_ptr() == old["token_stem.input_proj.weight"].data_ptr()
    with pytest.raises(RuntimeError,match="Ambiguous"):
        m.load_checkpoint_state_dict({**old,**prefixed})


def test_wdl_weight_bias_pair_is_atomic():
    model=KataGoGomokuNet(hidden_size=32,num_layers=1,num_heads=4)
    sd=model.state_dict()
    w,b="value_head.2.weight","value_head.2.bias"
    sd[w]=sd[w][:1]
    del sd[b]
    ptr = model.token_stem.input_proj.weight.data_ptr()
    with pytest.raises(RuntimeError,match=b):
        model.load_checkpoint_state_dict(sd)
    assert model.token_stem.input_proj.weight.data_ptr()==ptr
    sd[b]=torch.tensor([0.123])
    with pytest.warns(RuntimeWarning,match="value_head.2"):
        model.load_checkpoint_state_dict(sd)
    torch.testing.assert_close(model.state_dict()[b], torch.tensor([.0615,-2.,-.0615]))


def test_explicit_shared_heads_keep_source_and_do_not_alias_when_assigning():
    model=KataGoGomokuNet(hidden_size=32,num_layers=1,num_heads=4)
    sd=model.state_dict()
    shared={k:v.clone() for k,v in sd.items()
            if not k.startswith(("q_", "fill_readout_head.", "color_readout_head.",
                                 "terminal_readout_head.", "shape_readout_head."))}
    for k in ("auxiliary_head.2.weight","auxiliary_head.2.bias"):
        shared[k]=torch.cat((sd[k],sd[k]+1),dim=0)
    bad=dict(shared)
    del bad["auxiliary_head.2.bias"]
    with pytest.raises(RuntimeError,match="auxiliary_head.2.bias"):
        model.load_checkpoint_state_dict(bad)
    with pytest.warns(RuntimeWarning,match="shared→independent"):
        model.load_checkpoint_state_dict(shared,assign=True)
    old=shared["auxiliary_readout_head.project.weight"]
    aux=model.auxiliary_readout_head.project.weight
    q=model.q_readout_head.project.weight
    shape=model.shape_readout_head.project.weight
    torch.testing.assert_close(aux,old)
    torch.testing.assert_close(q,old)
    torch.testing.assert_close(shape,old)
    assert len({q.data_ptr(),aux.data_ptr(),shape.data_ptr()})==3
    torch.testing.assert_close(model.q_head[2].bias, shared["auxiliary_head.2.bias"][1:])
