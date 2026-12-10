import importlib.util
import copy
from pathlib import Path
import torch
import pytest
from model.board_stem import GomokuConvStem
from model.gomoku_transformer import KataGoGomokuNet
from model.killer_net import GomokuKillerNet
from training.muon import MuonWithAdamW
from training.persistence import optimizer_layout_matches

def legacy_class():
    baselines=Path(__file__).resolve().parent.parent/"muon-original.py"
    if baselines.is_file():
        spec=importlib.util.spec_from_file_location("muon_before",baselines)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.MuonWithAdamW
    return None

def observe(optimizer, model):
    by_id={id(v):k for k,v in model.named_parameters()}
    ans={}
    for kind, inner in (("muon", optimizer.muon_opt), ("adamw", optimizer.adamw_opt)):
        if inner is None:
            continue
        for group in inner.param_groups:
            for p in group["params"]:
                slot={k:(v.clone() if isinstance(v,torch.Tensor) else v) for k,v in inner.state.get(p,{}).items()}
                ans[by_id[id(p)]]=kind,slot
    return ans

def legacy_fixture(model):
    # Create a checkpoint using the invariant pre-fix registration order,
    # without requiring the original implementation at production test time.
    compiled=legacy_class()
    if compiled is not None:
        node=compiled(model)
        for k,p in enumerate(model.parameters()):
            p.grad=torch.full_like(p, .01+.001*k)
        node.step()
        return node.state_dict(),observe(node,model)
    # Reversed routing from a new optimizer with the same slot layouts.
    node=MuonWithAdamW(model)
    snapshot=node.state_dict()
    fixture={}
    named=dict(model.named_parameters())
    for kind,groups in node._legacy_partitions.items():
        state={}
        param_groups=[]
        i=0
        for g, names in enumerate(groups):
            group={n:v for n,v in snapshot[kind]["param_groups"][g].items() if n!="params"}
            group["params"]=[]
            for name in names:
                p=named[name]
                n=float(i)+0.125
                slot={"momentum_buffer":torch.ones_like(p).reshape(p.shape[0],-1)*n} if kind=="muon" else {
                    "step":torch.tensor(7.),"exp_avg":torch.full_like(p,n),"exp_avg_sq":torch.full_like(p,n*n)
                }
                state[i]=slot
                group["params"].append(i)
                fixture[name]=(kind,slot)
                i+=1
            param_groups.append(group)
        snapshot[kind]={"state":state,"param_groups":param_groups}
    snapshot.pop("gomoku_param_names")
    return snapshot, fixture

@pytest.mark.parametrize("which",["main","killer"])
def test_depthwise_routing_and_legacy_moments_for_current_gomoku_models(which):
    model=(KataGoGomokuNet(hidden_size=32,num_layers=2,num_heads=4) if which=="main" else
           GomokuKillerNet(hidden_size=32,num_layers=2))
    saved,before=legacy_fixture(model)
    new=MuonWithAdamW(model)
    stem=model.token_stem
    assert isinstance(stem,GomokuConvStem)
    assert {id(stem.line_kernel),id(stem.cross_kernel)} <= {id(p) for p in new.adamw_opt.param_groups[0]["params"]}
    assert {id(stem.mix.weight),id(stem.reduce.weight),id(stem.expand.weight)} <= {id(p) for p in new.muon_params}
    assert new.can_load_state_dict(saved)
    new.load_state_dict(saved)
    observed=observe(new,model)
    reset={"token_stem.line_kernel","token_stem.cross_kernel"}
    if which=="main":
        reset.update(("q_head.0.weight","q_head.2.weight"))
    for name,(kind,slot) in observed.items():
        before_kind,before_slot=before[name]
        if name in reset:
            assert before_kind=="muon" and "momentum_buffer" in before_slot
            assert kind=="adamw" and not slot
            continue
        assert kind==before_kind and len(before_slot)==len(slot)
        for k,v in slot.items():
            assert torch.equal(v,before_slot[k])
    assert "gomoku_param_names" not in saved
    for p in model.parameters():
        p.grad=torch.ones_like(p)
    new.step()
    params=dict(model.named_parameters())
    for name in reset:
        p=params[name]
        assert new.adamw_opt.state[p]["step"].item()==1.
        assert p not in new.muon_opt.state
    new_state=new.state_dict()
    assert new.can_load_state_dict(new_state)
    assert MuonWithAdamW(model).can_load_state_dict(new_state)
    corrupted=copy.deepcopy(new_state)
    names=corrupted["gomoku_param_names"]["muon"][0]
    corrupted["gomoku_param_names"]["muon"]=(tuple(reversed(names)),)
    assert not new.can_load_state_dict(corrupted)
    bad=copy.deepcopy(saved)
    key=bad["muon"]["param_groups"][0]["params"][0]
    bad["muon"]["state"][key]={"momentum_buffer":torch.zeros(9991)}
    assert not new.can_load_state_dict(bad)
    with pytest.raises(ValueError,match="Wrong muon slot shape"):
        new.load_state_dict(bad)

def test_equal_name_and_rank_are_not_sufficient_for_depthwise_routing():
    model=torch.nn.Module()
    model.line_kernel=torch.nn.Parameter(torch.zeros(4,9,4))
    model.cross_kernel=torch.nn.Parameter(torch.zeros(9,16))
    optimizer=MuonWithAdamW(model)
    assert {id(p) for p in model.parameters()}=={id(p) for p in optimizer.muon_params}
