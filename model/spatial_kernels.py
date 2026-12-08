"""Optional fused CUDA inference for the packed depthwise stem."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit(do_not_specialize=["tokens"])
    def _packed_depthwise(features, neighbors, kernel, output, tokens,
                          width: tl.constexpr, groups: tl.constexpr, block: tl.constexpr):
        pos = tl.program_id(0) * block + tl.arange(0, block)
        t = pos // width
        channel = pos % width
        group = channel // (width // groups)
        within = channel % (width // groups)
        scalar = features.dtype.element_ty
        accum = tl.full((block,), 0.0, dtype=tl.float32)
        for i in tl.static_range(9):
            target = tl.load(neighbors + (t * groups + group) * 9 + i, t < tokens, other=tokens)
            x = tl.load(features + target * width + channel, target < tokens, other=0)
            weight = tl.load(kernel + (group * 9 + i) * (width // groups) + within).to(scalar)
            product = (x.to(tl.float32) * weight.to(tl.float32)).to(scalar)
            accum += product.to(tl.float32)
        tl.store(output + pos, accum, t < tokens)


    def depthwise_cuda(features, neighbors, kernel, groups):
        tokens, width = features.shape
        out = torch.empty_like(features)
        _packed_depthwise[(triton.cdiv(tokens * width, 256),)](
            features, neighbors, kernel, out, tokens, width, groups, 256,
            enable_fp_fusion=False,
        )
        return out
else:
    depthwise_cuda = None
