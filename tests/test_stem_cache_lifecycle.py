from concurrent.futures import ThreadPoolExecutor
from copy import copy, deepcopy
import io
from pathlib import Path
import sys
import threading
import time
import unittest

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.board_stem import GomokuConvStem


def grid(n,device="cpu"):
    y,x=torch.meshgrid(torch.arange(n,device=device),torch.arange(n,device=device),indexing="ij")
    return y.flatten(),x.flatten()


def make_stem():
    return GomokuConvStem(10,32,nn.LayerNorm).eval()


class CountedStem(GomokuConvStem):
    def _uncached_dense_indices(self,*args,**kwargs):
        self.builds=getattr(self,"builds",0)+1
        time.sleep(.004)
        return super()._uncached_dense_indices(*args,**kwargs)


class StemCacheLifecycleTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(78)

    def test_same_key_has_single_builder_and_eviction_is_bounded(self):
        model=CountedStem(10,32,nn.LayerNorm).eval()
        args={n:(torch.randn(n*n,10),*grid(n),1,n,n) for n in range(5,17)}
        with torch.no_grad():
            expected={n:model.forward_dense(*a,frozen_indices=model.dense_indices(1,n,n,"cpu")) for n,a in args.items()}
        ready=threading.Barrier(12)
        def compute(n,sync=False):
            if sync:ready.wait(timeout=20)
            with torch.no_grad():
                return model.forward_dense(*args[n])
        # BLAS can differ by a few FP32 ulps between the calling thread and
        # pool threads. Cache construction and eviction still have exact checks.
        with ThreadPoolExecutor(max_workers=12) as pool:
            jobs=[pool.submit(compute,5,True) for _ in range(12)]
            for job in jobs:
                torch.testing.assert_close(job.result(),expected[5],rtol=2e-6,atol=1e-6)
            self.assertEqual(model.builds,1)
            order=tuple(args)*8
            jobs=[pool.submit(compute,n) for n in order]
            for n,job in zip(order,jobs):
                torch.testing.assert_close(job.result(),expected[n],rtol=2e-6,atol=1e-6)
        self.assertEqual(len(model._dense_indices),8)

    def test_copy_deepcopy_pickle_and_apply_own_empty_cache(self):
        model=make_stem()
        a=(torch.randn(81,10),*grid(9),1,9,9)
        with torch.no_grad():
            expected=model.forward_dense(*a)
        self.assertTrue(model._dense_indices)
        serialized=io.BytesIO();torch.save(model,serialized);serialized.seek(0)
        for child in (copy(model),deepcopy(model),torch.load(serialized,weights_only=False)):
            self.assertFalse(child._dense_indices)
            self.assertIsNot(model._dense_indices_lock,child._dense_indices_lock)
            with torch.no_grad():
                torch.testing.assert_close(child.forward_dense(*a),expected,rtol=0,atol=0)
            self.assertTrue(model._dense_indices)
        model.to(dtype=torch.float64)
        self.assertFalse(model._dense_indices)

    def test_torch_compile_does_not_trace_cache_or_lock(self):
        model=make_stem()
        a=(torch.randn(81,10),*grid(9),1,9,9)
        with torch.no_grad():
            expected=model.forward_dense(*a,frozen_indices=model.dense_indices(1,9,9,"cpu"))
            compiled=torch.compile(model.forward_dense,backend="eager",fullgraph=True)
            torch.testing.assert_close(compiled(*a),expected,rtol=0,atol=0)
        self.assertFalse(model._dense_indices)

    @unittest.skipUnless(torch.cuda.is_available(),"requires CUDA")
    def test_cross_stream_ready_and_frozen_graph(self):
        model=make_stem().cuda()
        raw=torch.randn(81,10,device="cuda")
        y,x=grid(9,"cuda")
        args=(raw,y,x,1,9,9)
        stream_a,stream_b=torch.cuda.Stream(),torch.cuda.Stream()
        frozen=model.dense_indices(1,9,9,raw.device)
        with torch.no_grad():
            expected=model.forward_dense(*args,frozen_indices=frozen)
            torch.cuda.synchronize()
            # Keep production of cached indexes in flight while a second stream
            # consumes the entry. Neither caller transfers/waits on the cache.
            with torch.cuda.stream(stream_a):
                torch.cuda._sleep(25_000_000)
                a=model.forward_dense(*args)
            with torch.cuda.stream(stream_b):
                b=model.forward_dense(*args)
            torch.cuda.synchronize()
            torch.testing.assert_close(a,expected,rtol=0,atol=0)
            torch.testing.assert_close(b,expected,rtol=0,atol=0)
            key=(1,9,9,raw.device)
            self.assertIsNotNone(model._dense_indices[key][2])
            initial_keys=tuple(model._dense_indices)
            graph=torch.cuda.CUDAGraph()
            shadow=copy(model)
            self.assertFalse(shadow._dense_indices)
            with torch.cuda.stream(stream_b):
                shadow.forward_dense(*args,frozen_indices=frozen)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph,stream=stream_b):
                c=shadow.forward_dense(*args,frozen_indices=frozen)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(c,expected,rtol=0,atol=0)
            self.assertFalse(shadow._dense_indices)
            self.assertEqual(tuple(model._dense_indices),initial_keys)


if __name__=="__main__":
    unittest.main()
