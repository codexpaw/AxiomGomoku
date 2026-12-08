"""Compile the packed CUDA forward with a stable per-run batch shape."""

import math

import torch

from model.gomoku_transformer import HAS_FLASH_ATTN


def _sequence_limit(value: torch.Tensor) -> int:
    # FlashAttention accepts a symbolic integer. A CPU scalar keeps its value
    # out of Dynamo's Python guards and avoids requesting a CUDA synchronization.
    limit = value.item()
    torch._check(limit >= 25)
    torch._check(limit <= 625)
    return limit


def make_packed_training_forward(model, device: torch.device, compile_enabled: bool,
                                 batch_size=None, *, tactical=False, top_left_readouts=False):
    def readout_axis(features, limit):
        if not top_left_readouts or features.ndim != 2:
            return None
        side = math.isqrt(limit)
        if side < 5 or side > 25 or side*side != limit:
            return None
        return torch.empty(side, dtype=torch.uint8, device="cpu")

    if not compile_enabled or device.type != "cuda":
        if not top_left_readouts:
            return model.forward_packed

        def eager(board_features, cu_seqlens, grid_y, grid_x, sample_indices, max_seqlen, **policy_args):
            return model.forward_packed(
                board_features, cu_seqlens, grid_y, grid_x, sample_indices, max_seqlen,
                readout_axis=readout_axis(board_features, max_seqlen), **policy_args,
            )
        return eager
    if not HAS_FLASH_ATTN:
        raise RuntimeError("Compiled Gomoku training requires FlashAttention 2 on CUDA")

    # Inductor's masked attention lowering creates extent-alignment guards
    # for a dynamic H×W. Keep its static canvas to avoid graph-break/recompile
    # during curriculum changes. Eager training retains the crop above.
    def main_forward(features, offsets, y, x, sample_ids, limit):
        return model.forward_packed(features, offsets, y, x, sample_ids, _sequence_limit(limit))

    def tactical_forward(features, offsets, y, x, sample_ids, limit, candidate_mask_packed):
        return model.forward_packed(
            features, offsets, y, x, sample_ids, _sequence_limit(limit),
            candidate_mask_packed=candidate_mask_packed,
        )

    compiled = torch.compile(
        tactical_forward if tactical else main_forward, backend="inductor", dynamic=True, fullgraph=True,
        # These heuristics otherwise select kernels by the first token count
        # and guard the graph to one side of their workload thresholds.
        options={"shape_padding": False, "triton.mix_order_reduction": False},
    )
    capacity = max(2, batch_size) if batch_size is not None else None

    def forward(board_features, cu_seqlens, grid_y, grid_x, sample_indices, max_seqlen, **policy_args):
        samples = cu_seqlens.numel() - 1
        tokens = board_features.shape[0]
        # The production entry points supply the configured minibatch size.
        # Standalone callers may grow the capacity when changing configuration.
        nonlocal capacity
        if capacity is None or (batch_size is None and samples > capacity):
            capacity = max(2, samples)
        missing = capacity - samples
        if missing < 0:
            raise ValueError(f"Packed batch contains {samples} boards; configured capacity is {capacity}")
        if missing:
            # One isolated token per missing sample. These never attend to
            # real positions and are discarded before computing any loss.
            board_features = torch.cat((board_features, board_features.new_zeros((missing, board_features.shape[1]))))
            extra_offsets = torch.arange(1, missing + 1, dtype=cu_seqlens.dtype, device=cu_seqlens.device)
            cu_seqlens = torch.cat((cu_seqlens, cu_seqlens[-1:] + extra_offsets))
            grid_y = torch.cat((grid_y, grid_y.new_zeros(missing)))
            grid_x = torch.cat((grid_x, grid_x.new_zeros(missing)))
            dummy_ids = torch.arange(samples, capacity, dtype=sample_indices.dtype, device=sample_indices.device)
            sample_indices = torch.cat((sample_indices, dummy_ids))
            policy_args = {
                key: torch.cat((value, value.new_zeros(missing))) for key, value in policy_args.items()
            }

        # Token count changes even when the number of packed sequences is fixed.
        for tensor in (board_features, grid_y, grid_x, sample_indices, *policy_args.values()):
            torch._dynamo.mark_dynamic(tensor, 0)
        torch._dynamo.mark_static(cu_seqlens, 0)
        outputs = compiled(
            board_features, cu_seqlens, grid_y, grid_x, sample_indices,
            torch.tensor(max_seqlen, dtype=torch.int64, device="cpu"), **policy_args,
        )
        if missing:
            return {key: value[:tokens if key.endswith("_packed") else samples] for key, value in outputs.items()}
        return outputs

    return forward


def warm_packed_training_forward(forward, model, device, dtype, batch_size, *, tactical=False):
    """Compile forward and backward before any self-play workers enter CUDA."""
    sides = [9 if i % 2 == 0 else 15 for i in range(batch_size)]
    lengths = [side * side for side in sides]
    counts = torch.tensor(lengths, device=device, dtype=torch.int32)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    position = torch.cat([torch.arange(length, device=device) for length in lengths])
    widths = torch.repeat_interleave(torch.tensor(sides, device=device), counts, output_size=sum(lengths))
    ids = torch.repeat_interleave(torch.arange(batch_size, device=device), counts, output_size=sum(lengths))
    channels = getattr(model, "live_input_channels", model.in_channels)
    features = torch.zeros((sum(lengths), channels), device=device, dtype=torch.float32)
    legal = 3 if channels == 6 else 7
    features[:, legal] = 1
    features[:, legal+2] = 1
    policy_args = {"candidate_mask_packed": torch.ones_like(ids, dtype=torch.bool)} if tactical else {}
    if tactical:
        loss_heads = ("policy_logits_packed", "outcome_logits")
    else:
        loss_heads = ("policy_logits_packed", "wdl_logits", "future_ownership_logits_packed",
                      "next_shape_loc_packed", "moves_left_fraction", "search_value",
                      "future_fill_logits_packed", "future_color_logits_packed", "terminal_ownership_logits_packed")
    model.train()
    model.zero_grad(set_to_none=True)
    try:
        with torch.autocast("cuda", dtype=dtype):
            outputs = forward(
                features, offsets, position // widths, position % widths, ids, max(lengths), **policy_args,
            )
            loss = sum(outputs[name].float().square().mean() for name in loss_heads)
        loss.backward()
        torch.cuda.synchronize(device)
    finally:
        model.zero_grad(set_to_none=True)
