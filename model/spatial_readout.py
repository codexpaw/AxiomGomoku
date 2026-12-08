"""Heads consume only learned trunk tokens. Locations set tensor geometry, not logits."""
import torch
from torch import nn
from torch.nn import functional as F


def packed_readout_layout(y, x, sample, offsets, height=25, width=25, *, readout_axis=None):
    """Reuse grid addressing across heads; training may supply a trusted top-left extent.

    The compiled trainer passes a 1-D shape carrier rather than converting a
    symbolic token-count scalar to a square root. Arbitrary direct callers
    keep their original geometry by leaving the extent absent.
    """
    if readout_axis is not None:
        height = width = readout_axis.shape[0]
    batch = offsets.numel() - 1
    return sample * (height * width) + y * width + x, batch, height, width


class BoardReadout(nn.Module):
    def __init__(self, width: int, channels: int = 48):
        super().__init__()
        self.project = nn.Linear(width, channels)
        self.spatial = nn.Conv2d(channels, channels, 3, padding=1)

    def dense_cells(self, tokens, height, width):
        batch = tokens.shape[0]
        p = self.project(tokens).reshape(batch, height, width, -1).permute(0, 3, 1, 2)
        return F.silu(p + self.spatial(p)).flatten(2).transpose(1, 2)

    def dense(self, tokens, height, width):
        local = self.dense_cells(tokens,height,width)
        stable = local.float()
        return local, torch.cat((stable.mean(1), stable.amax(1)), dim=-1)

    def packed_cells(self, tokens, offsets, y, x, sample, height=25, width=25, *, layout=None):
        point, batch, height, width = (packed_readout_layout(y, x, sample, offsets, height, width)
                                      if layout is None else layout)
        p = self.project(tokens)
        grid = p.new_zeros((batch * height * width, p.shape[-1])).index_copy(0, point, p)
        grid = grid.reshape(batch, height, width, p.shape[-1]).permute(0, 3, 1, 2)
        activated = F.silu(grid + self.spatial(grid))
        shape = activated.shape[1]
        return activated.permute(0, 2, 3, 1).reshape(-1, shape)[point]

    def packed(self, tokens, offsets, y, x, sample, height=25, width=25, *, layout=None):
        local = self.packed_cells(tokens,offsets,y,x,sample,height,width,layout=layout)
        stable = local.float()
        return local, torch.cat((
            torch.segment_reduce(stable, "mean", offsets=offsets),
            torch.segment_reduce(stable, "max", offsets=offsets),
        ), dim=-1)

    @staticmethod
    def _padded_attention_input(local, point, batch, height, width):
        n = height * width
        memory = local.new_zeros(batch*n, local.shape[-1]).index_copy(0, point, local).reshape(batch, n, -1)
        valid = torch.zeros(batch*n, device=local.device, dtype=torch.bool).index_fill(0, point, True).reshape(batch,n)
        return memory, valid


def global_head(outputs: int):
    return nn.Sequential(nn.Linear(96, 64), nn.SiLU(), nn.Linear(64, outputs))


def occupancy_and_color_loss(fill_logits, color_logits, target, empty):
    """Factorize P(own), P(opp), P(empty) without aliasing empty and uncertain.

    Occupied squares cannot change in freestyle; train the short horizons on
    the genuinely unknown cells. Ignore non-discrete legacy map targets.
    """
    exact = (target == -1) | (target == 0) | (target == 1)
    valid = exact & empty.bool().unsqueeze(-1)
    filled = (target != 0) & valid
    fill = F.binary_cross_entropy_with_logits(fill_logits.float(), filled.float(), reduction="none")
    color = F.binary_cross_entropy_with_logits(color_logits.float(), (target > 0).float(), reduction="none")
    return (fill * valid).sum() / valid.sum().clamp_min(1) + (color * filled).sum() / valid.sum().clamp_min(1)


def future_outputs(fill_logits, color_logits, terminal_logits):
    fill = fill_logits.float().sigmoid()
    own = fill * color_logits.float().sigmoid()
    opp = fill - own
    future = own - opp
    signed = torch.cat((future, torch.tanh(terminal_logits.float() * .5)), -1)
    # Stable signed scalar for existing callers; training consumes the factor logits.
    compat = torch.logit(((signed + 1) * .5).clamp(1e-6, 1.0 - 1e-6))
    return signed, compat, torch.stack((1 - fill, own, opp), dim=-1)



class QueryBoardReadout(BoardReadout):
    """All board cells query and update, followed by learned weighted pooling."""
    def __init__(self, width, channels=48):
        super().__init__(width, channels)
        self.qkv = nn.Linear(channels, channels * 3)
        self.gate = nn.Linear(channels, 3)
        self.mix = nn.Sequential(nn.Linear(channels * 3, 96), nn.SiLU(), nn.Linear(96, 96))
        nn.init.normal_(self.mix[-1].weight,std=.002)
        nn.init.zeros_(self.mix[-1].bias)

    def _summarize(self, grid, active=None):
        q,k,v=self.qkv(grid).chunk(3,dim=-1)
        mask=None if active is None else active[:,None,None,:]
        context=F.scaled_dot_product_attention(q[:,None],k[:,None],v[:,None],attn_mask=mask).squeeze(1)
        updated=grid+context
        weights=self.gate(updated).transpose(1,2)
        if active is not None:
            weights=weights.masked_fill(~active[:,None], float('-inf'))
        summary=weights.float().softmax(-1).to(updated.dtype) @ updated
        return self.mix(summary.flatten(1))

    def dense(self, tokens, height, width):
        local,pool=super().dense(tokens,height,width)
        return local,pool+self._summarize(local)

    def packed(self, tokens, offsets, y, x, sample, height=25, width=25, *, layout=None):
        if layout is None:
            layout = packed_readout_layout(y,x,sample,offsets,height,width)
        local,pool=super().packed(tokens,offsets,y,x,sample,height,width,layout=layout)
        point,batch,height,width=layout
        memory, valid = self._padded_attention_input(local,point,batch,height,width)
        return local,pool+self._summarize(memory,valid)


class KillerQueryBoardReadout(BoardReadout):
    """Board-only readout: local transform, every cell queries, then learned reduction."""
    def __init__(self, width: int, channels=48, branches=4, attn_heads=2, head_dim=16):
        super().__init__(width, channels)
        self.attn_heads = attn_heads
        self.head_dim = head_dim
        inner = attn_heads * head_dim
        self.qkv = nn.Linear(channels, 3 * inner, bias=False)
        self.mix = nn.Linear(inner, channels, bias=False)
        self.gates = nn.Linear(channels, branches)
        self.decode = nn.Sequential(nn.LayerNorm(channels * branches), nn.Linear(channels*branches, 48),
                                    nn.SiLU(), nn.Linear(48, 3))
        nn.init.zeros_(self.decode[-1].weight)
        nn.init.zeros_(self.decode[-1].bias)

    def _query(self, local, valid=None):
        b, n, c = local.shape
        # Each occupied or empty board cell emits its own query from learned trunk features.
        q,k,v = self.qkv(local).view(b, n, 3, self.attn_heads, self.head_dim).permute(2,0,3,1,4).unbind(0)
        mask = valid[:, None, None, :] if valid is not None else None
        context = F.scaled_dot_product_attention(q,k,v,attn_mask=mask).transpose(1,2).reshape(b,n,-1)
        h = F.silu(local + self.mix(context))
        scores = self.gates(h)
        if valid is not None:
            scores = scores.masked_fill(~valid[..., None], float("-inf"))
        weights = scores.float().softmax(dim=1).to(h.dtype)
        return self.decode((weights.transpose(1, 2) @ h).flatten(1).float())

    def dense(self, tokens, height, width):
        local, pool = super().dense(tokens, height, width)
        return local, pool, self._query(local)

    def packed(self, tokens, offsets, y, x, sample, height=25, width=25, *, layout=None):
        if layout is None:
            layout = packed_readout_layout(y,x,sample,offsets,height,width)
        local,pool=super().packed(tokens,offsets,y,x,sample,height,width,layout=layout)
        point,batch,height,width=layout
        memory, valid = self._padded_attention_input(local,point,batch,height,width)
        return local,pool,self._query(memory,valid)
