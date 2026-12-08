from types import SimpleNamespace
import concurrent.futures
import numpy as np
import pytest
import torch
from training.persistence import load_checkpoint_data, save_torch
from training.precision_guard import skip_nonfinite_update

def test_weights_only_checkpoint_loader_accepts_optimizer_and_refuses_objects(tmp_path):
    model=torch.nn.Linear(2,1)
    optim=torch.optim.AdamW(model.parameters())
    model(torch.ones(2)).sum().backward()
    optim.step()
    path=tmp_path/"valid.pt"
    save_torch({"model":model.state_dict(),"optimizer":optim.state_dict(),"step":13},path)
    c=load_checkpoint_data(path)
    assert c["step"]==13 and c["optimizer"]["state"]
    torch.testing.assert_close(c["model"]["weight"],model.weight)
    save_torch({"not_allowed":SimpleNamespace(value=2)},path)
    with pytest.raises(Exception,match="(?i)weights only|unsupported global"):
        load_checkpoint_data(path)

@pytest.mark.parametrize("device",["cpu","cuda"])
@pytest.mark.parametrize("value",[float("inf"),1e20])
def test_grad_scaler_never_steps_on_nonfinite_gradient_norm(device,value):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    p=torch.nn.Parameter(torch.ones(4,device=device))
    opt=torch.optim.AdamW([p])
    calls=[]
    opt.register_step_pre_hook(lambda *a: calls.append(True))
    scaler=torch.amp.GradScaler(device,init_scale=8.)
    scaler.scale((p*value).sum()).backward()
    scaler.unscale_(opt)
    assert not torch.isfinite(p.grad.norm())
    skip_nonfinite_update(opt,scaler)
    assert not calls and torch.equal(p,torch.ones_like(p)) and p.grad is None
    assert scaler.get_scale()==4.

def test_snapshot_promotion_keeps_background_off_live_metadata(monkeypatch,tmp_path):
    from training import killer_trainer as kt
    class FakeMCGS:
        def __init__(self,*a,**k): pass
    def missing(*a,**k): raise FileNotFoundError
    monkeypatch.setattr(kt,"KillerMCGS",FakeMCGS)
    monkeypatch.setattr(kt,"HeuristicBot",missing)
    train=SimpleNamespace(save_dir=tmp_path,keep_champions=2,best_composite_acc=.74,
                          puzzle_pool={9:[(np.zeros((9,9),dtype=np.int8),1)]})
    snapshot=torch.nn.Linear(1,1)
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        data=pool.submit(kt.KillerTrainer.evaluate_tactical_suite,train,board_size=9,num_puzzles=1,num_duels=0,
                         snapshot=snapshot,snapshot_step=17).result()
    assert data["is_promoted"] and data["evaluated_step"]==17
    assert train.best_composite_acc==.74
    best=load_checkpoint_data(tmp_path/"killer_net_best.pt")
    assert best["step_count"]==17
    torch.testing.assert_close(best["model_state"]["weight"],snapshot.weight)
    kt.KillerTrainer.apply_tactical_result(train,data)
    assert train.best_composite_acc==data["cand_composite"]
