"""Rule-derived local inputs for the main network's WDL head."""

import torch
from torch import nn
from torch.nn import functional as F


class ValueGeometry(nn.Module):
    """Count unblocked five-windows and open threats, from each side's view."""

    def __init__(self):
        super().__init__()
        axis = torch.arange(25)
        y, x = torch.meshgrid(axis, axis, indexing="ij")
        step = torch.arange(6)
        offsets = torch.tensor(((0, 1), (1, 0), (1, 1), (1, -1)))
        rows = y[:, :, None, None] + offsets[:, 0, None] * step
        cols = x[:, :, None, None] + offsets[:, 1, None] * step
        valid = (rows >= 0) & (rows < 25) & (cols >= 0) & (cols < 25)
        self.register_buffer("windows", torch.where(valid, rows * 25 + cols, 625), persistent=False)
        self.readout = nn.Linear(10, 3, bias=False)
        nn.init.zeros_(self.readout.weight)

    def counts(self, planes):
        _, _, height, width = planes.shape
        padded = F.pad(planes, (0, 25 - width, 0, 25 - height)).flatten(2)
        fields = F.pad(padded, (0, 1))[:, :, self.windows[:height, :width]]
        five_fields = fields[..., :5].sum(-1).flatten(2, 3)
        six_fields = (five_fields + fields[..., 5].flatten(2, 3))
        inside = five_fields - fields[..., 0].flatten(2, 3)
        own = five_fields[:, :2]
        five = (five_fields[:, 2:3] == 5) & (own.flip((1,)) == 0)
        six = (six_fields[:, 2:3] == 6) & (six_fields[:, :2].flip((1,)) == 0)
        open_ends = six & (six_fields[:, :2] == inside[:, :2])
        counts = torch.stack((
            (five & (own == 3)).sum((-1, -2)),
            (five & (own == 4)).sum((-1, -2)),
            (five & (own == 5)).sum((-1, -2)),
            (open_ends & (inside[:, :2] == 3)).sum((-1, -2)),
            (open_ends & (inside[:, :2] == 4)).sum((-1, -2)),
        ), dim=-1)
        return counts.float().flatten(1).log1p()

    def packed_planes(self, raw, sample, y, x, batch, size):
        keys = sample * (size * size) + y * size + x
        local = torch.cat((raw[:, :2], raw[:, 9:10]), dim=1)
        plane = local.new_zeros((batch * size * size, 3)).index_copy(0, keys, local)
        return plane.reshape(batch, size, size, 3).permute(0, 3, 1, 2)

    def forward(self, planes):
        return self.readout(self.counts(planes))
