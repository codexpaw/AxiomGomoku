"""Main-network plane layout shared by replay, model and the Python encoder."""

import torch.nn.functional as F


LEGACY_MAIN_CHANNELS = 10
MAIN_LIVE_COLUMNS = (0, 1, 6, 7, 8, 9)
MAIN_LIVE_COUNT = len(MAIN_LIVE_COLUMNS)


def main_tail_offset(channels):
    """Offset of (turn, legality, local density, active bounds)."""
    if channels == MAIN_LIVE_COUNT:
        return 2
    if channels >= LEGACY_MAIN_CHANNELS:
        return 6
    raise ValueError(f"Unsupported main board channel count: {channels}")


def compact_main_planes(state):
    if state.shape[0] == MAIN_LIVE_COUNT:
        return state
    if state.shape[0] == LEGACY_MAIN_CHANNELS:
        return state[list(MAIN_LIVE_COLUMNS)]
    raise ValueError(f"Unsupported replay channel count: {state.shape[0]}")


def live_main_linear(layer, x, live_columns):
    if x.shape[-1] == MAIN_LIVE_COUNT and layer.in_features == LEGACY_MAIN_CHANNELS:
        # Preserve full Parameter/optimizer identity, including decay and
        # historical nonzero planes for callers providing the old layout.
        return F.linear(x, layer.weight.index_select(1, live_columns), layer.bias)
    return layer(x)
