"""Inference-only pointwise fusions. Keep PyTorch's BF16 rounding boundaries."""
import threading
import torch
from torch.nn import functional as F
try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _silu_product(g, u, lut, dst, n: tl.constexpr, block: tl.constexpr):
        i = tl.program_id(0) * block + tl.arange(0, block)
        x = tl.load(g + i, i < n, 0)
        y = tl.load(u + i, i < n, 0)
        bit = x.to(tl.uint16, bitcast=True).to(tl.int32)
        activated = tl.load(lut + bit).to(tl.float32)
        res = activated * y.to(tl.float32)
        tl.store(dst + i, res.to(tl.bfloat16), i < n)

    @triton.jit
    def _rotate_bf16(x, cos, sin, dst, n: tl.constexpr, d: tl.constexpr,
                     quarter: tl.constexpr, block: tl.constexpr):
        i = tl.program_id(0) * block + tl.arange(0, block)
        col = i % d
        rotated_width: tl.constexpr = 4 * quarter
        within = col < rotated_width
        first_half = col % (2 * quarter) < quarter
        partner = i + tl.where(first_half, quarter, -quarter)
        base = i // d * rotated_width + col
        keep = i < n
        a = tl.load(x + i, keep, 0).to(tl.float32)
        b = tl.load(x + partner, keep & within, 0).to(tl.float32)
        c = tl.load(cos + base, keep & within, 0).to(tl.float32)
        s = tl.load(sin + base, keep & within, 0).to(tl.float32)
        # The eager formulation first rounds both multiplies independently.
        direct = (a * c).to(tl.bfloat16).to(tl.float32)
        shifted = (tl.where(first_half, -b, b) * s).to(tl.bfloat16).to(tl.float32)
        out = tl.where(within, direct + shifted, a)
        tl.store(dst + i, out.to(tl.bfloat16), keep)


_TABLE={}
_TABLE_LOCK=threading.Lock()


def silu_product(g, u):
    if (triton is None or not g.is_cuda or g.dtype != torch.bfloat16 or u.dtype != g.dtype
            or not g.is_contiguous() or not u.is_contiguous() or g.shape != u.shape or not g.numel()):
        return F.silu(g)*u
    table=_TABLE.get(g.device)
    if table is None:
        if torch.cuda.is_current_stream_capturing():
            return F.silu(g)*u
        with _TABLE_LOCK:
            table=_TABLE.get(g.device)
            if table is None:
                # Generate every possible input from the actual PyTorch kernel;
                # lookup preserves the activation's exact BF16 rounding.
                bits=torch.arange(65536,device=g.device,dtype=torch.int32).to(torch.int16)
                table=F.silu(bits.view(torch.bfloat16))
                torch.cuda.current_stream(g.device).synchronize()
                _TABLE[g.device]=table
    result=torch.empty_like(g)
    _silu_product[(triton.cdiv(g.numel(),256),)](g,u,table,result,g.numel(),256,
                                                 enable_fp_fusion=False, num_warps=4)
    return result


def rotate_bf16(x, cos, sin, quarter):
    if (triton is None or not x.is_cuda or x.dtype != torch.bfloat16 or
        cos.dtype != x.dtype or sin.dtype != x.dtype or not x.is_contiguous() or
        not cos.is_contiguous() or not sin.is_contiguous() or not x.numel() or
        x.shape[:-1]!=cos.shape[:-1] or sin.shape != cos.shape or cos.shape[-1]!=quarter*4):
        return None
    result=torch.empty_like(x)
    _rotate_bf16[(triton.cdiv(x.numel(),256),)](x,cos,sin,result,x.numel(),x.shape[-1],quarter,256,
                                                enable_fp_fusion=False,num_warps=4)
    return result
