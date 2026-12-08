from copy import copy, deepcopy
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from model import eval_grid_cache as shared
from model.gomoku_transformer import KataGoGomokuNet
from model.killer_net import GomokuKillerNet
from mcgs import inference


class EvalGridCacheTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(923)
        self.classes=(KataGoGomokuNet,GomokuKillerNet)

    def test_models_clone_pickle_and_move_reset_grid_cache(self):
        for cls in self.classes:
            net=cls(hidden_size=32,num_heads=4,num_layers=0).eval()
            grid=net._eval_grid_cache.get(1,9,9,torch.device("cpu"))
            self.assertEqual(len(net._eval_grid_cache),1)
            f=io.BytesIO()
            torch.save(net,f);f.seek(0)
            for child in (copy(net),deepcopy(net),torch.load(f,weights_only=False)):
                self.assertIsNot(child._eval_grid_cache,net._eval_grid_cache)
                self.assertEqual(len(child._eval_grid_cache),0)
                actual=child._eval_grid_cache.get(1,9,9,torch.device("cpu"))
                for a,b in zip(actual,grid):self.assertTrue(torch.equal(a,b))
            net.to(dtype=torch.float64)
            self.assertEqual(len(net._eval_grid_cache),0)

    def test_cpu_compiled_grid_does_not_trace_locks(self):
        cache=shared.DenseEvalGridCache()
        def compute(x):
            a,b,o=cache.get(x.shape[0], x.shape[-2], x.shape[-1], x.device)
            return a+b,o
        compiled=torch.compile(compute,backend="eager",fullgraph=True)
        x=torch.ones(2,1,7,11)
        coords,offsets=compiled(x)
        self.assertEqual(coords.shape,(154,))
        self.assertTrue(torch.equal(offsets,torch.tensor([0,77,154],dtype=torch.int32)))
        self.assertEqual(len(cache),0)

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_two_streams_read_live_models_after_delayed_grid_publication(self):
        device=torch.device("cuda",torch.cuda.current_device())
        first,second=torch.cuda.Stream(),torch.cuda.Stream()
        make=shared._make_grid
        cold_key=(1,9,9,device)
        for cls in self.classes:
            tactical=cls is GomokuKillerNet
            net=cls(hidden_size=32,num_heads=4,num_layers=0).eval().cuda()
            x=torch.randn((1,net.in_channels,9,9),device=device)
            x[:,9].fill_(1)
            mask=x[:,7].flatten(1)>0
            kwargs={"candidate_mask":mask} if tactical else {"legal_mask":mask,"assume_full_board":True}
            ref=net(x,search_only=True,**kwargs)
            net._eval_grid_cache.clear()
            torch.cuda.synchronize()
            def delayed(*args):
                torch.cuda._sleep(100_000_000)
                return make(*args)
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                with torch.cuda.stream(first),patch.object(shared,"_make_grid",side_effect=delayed) as build:
                    # Publish only indices before the long-delayed kernels
                    # complete; another stream must acquire their ready event.
                    grid=net._eval_grid_cache.get(*cold_key)
                build.assert_called_once()
                event=net._eval_grid_cache._entries[cold_key][2]
                self.assertFalse(event.query(), "producer unexpectedly completed before the consumer test")
                with torch.cuda.stream(second):
                    actual=net(x,search_only=True,**kwargs)
                # Exercise index-storage ownership if the cache is cleared
                # before queued consumers finish.
                del grid
                net._eval_grid_cache.clear()
                torch.cuda.synchronize()
                expected=net(x,search_only=True,**kwargs)
                for key,value in actual.items():
                    torch.testing.assert_close(value,expected[key],atol=0,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_native_capture_uses_its_own_warmup_and_retains_cache(self):
        device=torch.device("cuda",torch.cuda.current_device())
        for cls in self.classes:
            tactical=cls is GomokuKillerNet
            net=cls(hidden_size=32,num_heads=4,num_layers=0).eval().cuda()
            x=torch.randn((1,net.in_channels,9,9),device=device)
            x[:,9].fill_(1);mask=x[:,7].flatten(1)>0
            kwargs={"candidate_mask":mask} if tactical else {"legal_mask":mask,"assume_full_board":True}
            with torch.inference_mode(),torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
                expected=net(x,search_only=True,**kwargs)
                for _ in range(7):
                    actual=inference.search_forward(net,x,mask,torch.bfloat16,tactical=tactical)
                cache=inference._CACHES[net]
                self.assertTrue(cache.captures)
                cap=next(iter(cache.captures.values()))
                self.assertIsNot(cap.shadow._eval_grid_cache,net._eval_grid_cache)
                self.assertEqual(len(cap.shadow._eval_grid_cache),1)
                net._eval_grid_cache.clear()
                again=inference.search_forward(net,x,mask,torch.bfloat16,tactical=tactical)
                for key,value in actual.items():
                    torch.testing.assert_close(value,expected[key],atol=0,rtol=0)
                    torch.testing.assert_close(value,again[key],atol=0,rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_capture_missing_grid_never_publishes_graph_private_storage(self):
        cache=shared.DenseEvalGridCache()
        device=torch.device("cuda",torch.cuda.current_device())
        side=torch.cuda.Stream()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph,stream=side):
            y,x,offsets=cache.get(1,5,5,device)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(len(cache),0)
        self.assertTrue(torch.equal(offsets.cpu(),torch.tensor([0,25],dtype=torch.int32)))


if __name__=="__main__":
    unittest.main()
