import inspect
import pytest
import torch
from model.gomoku_transformer import KataGoGomokuNet, RotaryPositionEmbedding2D
from model.killer_net import GomokuKillerNet
from run_train import http_bind_url
from training.train import GomokuTrainer

@pytest.mark.parametrize("kind,channels",[(KataGoGomokuNet,10),(GomokuKillerNet,21)])
@pytest.mark.parametrize("device",["cpu","cuda"])
def test_legacy_two_axis_rope_retains_geometry(kind,channels,device):
    if device=="cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    opts=dict(hidden_size=32,num_layers=2,num_heads=4)
    ref=kind(**opts).eval().to(device)
    loaded=kind(**opts).eval().to(device)
    full=ref.state_dict()
    assert full["rope_2d.head_cross"].abs().max() > 0
    loaded.load_state_dict(full,strict=True)
    assert torch.equal(full["rope_2d.head_cross"],loaded.rope_2d.head_cross)
    legacy={"_orig_mod."+k:v.clone() for k,v in full.items() if k!="rope_2d.head_cross"}
    ref.rope_2d.head_cross=None
    loaded.rope_2d.get_cos_sin_cached(9,torch.device(device),torch.float32)
    loaded.load_checkpoint_state_dict(legacy)
    assert not loaded.rope_2d._cached_tables
    assert torch.count_nonzero(loaded.rope_2d.head_cross)==0
    yy=torch.arange(9,device=device).repeat_interleave(9)
    xx=torch.arange(9,device=device).repeat(9)
    assert torch.equal(ref.rope_2d._phase(yy,xx,device),loaded.rope_2d._phase(yy,xx,device))
    f=torch.randn(2,channels,9,9,device=device)
    with torch.no_grad():
        a,b=ref(f),loaded(f)
    for key in a:
        if isinstance(a[key],torch.Tensor):
            torch.testing.assert_close(a[key],b[key],atol=0,rtol=0,equal_nan=True)

def test_shared_rope_old_module_import_remains_available():
    from model.rope2d import RotaryPositionEmbedding2D as moved
    assert RotaryPositionEmbedding2D is moved

def test_train_epoch_omitted_ratio_keeps_constructor_rate(monkeypatch,tmp_path):
    trainer=GomokuTrainer(save_dir=str(tmp_path),hidden_size=32,num_layers=2,num_heads=4,
                          device="cpu",steps_per_game=4,compile_enabled=False)
    import training.train as train_module
    rates=[]
    class ReachedConfiguration(Exception): pass
    def observe(*args,**kwargs):
        trainer.grant_training_credits(1)
        rates.append(trainer.training_step_credits)
        raise ReachedConfiguration
    monkeypatch.setattr(train_module,"make_packed_training_forward",observe)
    with pytest.raises(ReachedConfiguration): trainer.train_epoch()
    assert trainer.steps_per_game==4
    with pytest.raises(ReachedConfiguration): trainer.train_epoch(steps_per_game=3)
    assert rates==[4,7]

def test_http_bind_url_preserves_configured_address():
    assert http_bind_url("0.0.0.0",8899)=="http://0.0.0.0:8899"
    assert http_bind_url("::1",8899)=="http://[::1]:8899"
    assert http_bind_url("localhost",8899)=="http://localhost:8899"
