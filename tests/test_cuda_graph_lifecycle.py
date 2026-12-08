from pathlib import Path
import importlib.util
import sys
import threading
import unittest
from unittest.mock import patch

import torch
from torch import nn

here=Path(__file__).resolve().parents[1]
module_name="lifecycle_graph_inference"
if (here/"inference.original.py").exists():
    spec=importlib.util.spec_from_file_location(module_name,here/"mcgs/inference.py")
    inference=importlib.util.module_from_spec(spec);sys.modules[module_name]=inference
    spec.loader.exec_module(inference)
else:
    from mcgs import inference


class DummyRoPE(nn.Module):
    def _phase(self,y,x,device):
        return (x+y).to(torch.float32).reshape(-1,1,1)


class TinyKiller(nn.Module):
    def __init__(self):
        super().__init__()
        self.rope_2d=DummyRoPE()
        self.token_stem=nn.Identity()
        self.proj=nn.Linear(3,3)
        # This tensor is read directly, not via a BF16 linear/conv mirror.
        self.register_buffer("board_bias",torch.zeros(1))
        self.direct_score=nn.Parameter(torch.zeros(1))

    def forward(self,x,candidate_mask,*,search_only=False,inference_angles=None,replayable=False,stem_indices=None):
        b=x.shape[0]
        value=self.proj(x.mean(dim=(-1,-2))).float()+self.board_bias+self.direct_score
        policy=(x[:,0].flatten(1) + value[:,:1]*x[:,1].flatten(1)).masked_fill(~candidate_mask.reshape(b,-1),-1.e9)
        return {"policy_probs":policy.softmax(1).masked_fill(~candidate_mask.reshape(b,-1),0.),
                "outcome_probs":value}


@unittest.skipUnless(torch.cuda.is_available(),"requires a real CUDA device")
class GraphLifetimeTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model=TinyKiller().cuda().eval().requires_grad_(False)
        self.x=torch.randn(1,3,9,9,device="cuda")
        self.mask=(self.x[:,0].flatten(1)>-.75)
        self.streams=[torch.cuda.Stream() for _ in range(4)]
        torch.cuda.synchronize()

    def forward(self,v=0,host=False,bat=None):
        x=self.x+v if bat is None else bat
        mm=self.mask.expand(x.shape[0],-1)
        return inference.search_forward(self.model,x,mm,torch.bfloat16,tactical=True,to_host=host)

    def eager(self,v=0,bat=None):
        x=self.x+v if bat is None else bat
        return self.model(x,self.mask.expand(x.shape[0],-1),search_only=True)

    def test_seventh_same_size_key_replaces_lru_and_results_survive(self):
        held=[]
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            for iw,stream in enumerate(self.streams):
                for j,host in enumerate((False,True)):
                    with torch.cuda.stream(stream):
                        value=iw*3+j
                        expect=self.eager(value)
                        for _ in range(inference._GRAPH_WARMUPS):
                            got=self.forward(value,host)
                        cache=inference._CACHES[self.model]
                        self.assertEqual(len(cache.captures),min(iw*2+j+1,inference._GRAPH_CACHE_LIMIT))
                        self.assertEqual(next(reversed(cache.captures))[1],stream.cuda_stream)
                        held.append((got,expect,host))
                        for _ in range(2):
                            self.forward(value+100,host)
            torch.cuda.synchronize()
            cache=inference._CACHES[self.model]
            self.assertFalse(any(key[1]==self.streams[0].cuda_stream for key in cache.captures))
            self.assertEqual(len(cache.mirror_by_stream),3)
            for got,expect,host in held:
                for name in got:
                    self.assertEqual(got[name].device.type,"cpu" if host else "cuda")
                    torch.testing.assert_close(got[name].cpu(),expect[name].cpu(),rtol=0,atol=0)

    def test_pointer_swap_waits_out_reader_and_mirror_refresh(self):
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            stream=self.streams[0]
            with torch.cuda.stream(stream):
                for _ in range(inference._GRAPH_WARMUPS):
                    self.forward(0)
                cache=inference._CACHES[self.model]
                cap=next(iter(cache.captures.values()))
                old_expected=self.eager(1)
                # Queue the old replay and its output clone behind unrelated work.
                torch.cuda._sleep(25_000_000)
                old=self.forward(1)
            old_p,old_b=self.model.direct_score.data_ptr(),self.model.board_bias.data_ptr()
            self.assertIn(old_p,{t.data_ptr() for t in cap.storage_refs})
            self.assertIn(old_b,{t.data_ptr() for t in cap.storage_refs})
            self.model.direct_score.data=torch.ones_like(self.model.direct_score)
            self.model.board_bias=torch.ones_like(self.model.board_bias)*2
            self.assertNotEqual(self.model.direct_score.data_ptr(),old_p)
            self.assertNotEqual(self.model.board_bias.data_ptr(),old_b)
            other=self.streams[1]
            other.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(other):
                for _ in range(inference._GRAPH_WARMUPS):
                    new=self.forward(1)
                expected=self.eager(1)
                self.model.proj.weight.mul_(.5)
                refreshed=self.forward(2)
                eager_refreshed=self.eager(2)
            torch.cuda.synchronize()
            self.assertFalse(cap.pending)
            self.assertEqual(len(cache.captures),1)
            for actual,known in ((old,old_expected),(new,expected),(refreshed,eager_refreshed)):
                for name in actual:
                    torch.testing.assert_close(actual[name],known[name],rtol=0,atol=0)

    def test_partial_output_clone_failure_still_records_fence(self):
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            for _ in range(inference._GRAPH_WARMUPS):
                self.forward()
            cache=inference._CACHES[self.model]
            cap=next(iter(cache.captures.values()))
            cap.wait()
            self.assertFalse(cap.pending)
            target=cap.outputs["outcome_probs"].data_ptr()
            real_clone=torch.Tensor.clone
            def clone(t,*args,**kw):
                if t.data_ptr()==target:
                    raise RuntimeError("deliberate clone failure")
                return real_clone(t,*args,**kw)
            torch.cuda._sleep(25_000_000)
            with patch.object(torch.Tensor,"clone",clone):
                with self.assertRaisesRegex(RuntimeError,"deliberate clone failure"):
                    self.forward(3)
            self.assertTrue(cap.pending)
            cap.wait()
            self.assertTrue(cap.last_replay.query())

    def test_cold_key_history_is_bounded(self):
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            for _ in range(inference._GRAPH_KEY_HISTORY+9):
                stream=torch.cuda.Stream()
                with torch.cuda.stream(stream):
                    self.forward()
            torch.cuda.synchronize()
            cache=inference._CACHES[self.model]
            # PyTorch may reuse CUDA stream handles, so exact size is not fixed.
            self.assertLessEqual(len(cache.seen),inference._GRAPH_KEY_HISTORY)


if __name__=="__main__":
    unittest.main()
