"""Check eager parity and fail on any recompile after each model's first update."""

import argparse
from contextlib import nullcontext
from pathlib import Path
import os
import sys
from unittest.mock import patch

os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

import torch
from torch._dynamo.backends.registry import lookup_backend
from torch._inductor.compile_fx import compile_fx

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model.gomoku_transformer import KataGoGomokuNet
from model.killer_net import GomokuKillerNet
from model.killer_feature_encoder import KillerFeatureEncoder
from training.packed_forward import make_packed_training_forward


def packed_inputs(sides, channels, device):
    lengths = [side * side for side in sides]
    counts = torch.tensor(lengths, dtype=torch.int32, device=device)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0, dtype=torch.int32)))
    local = torch.cat([torch.arange(length, device=device) for length in lengths])
    widths = torch.repeat_interleave(torch.tensor(sides, device=device), counts)
    tokens = torch.randn(sum(lengths), 10 if channels == 6 else channels, device=device) * 0.2
    stones = torch.randint(0, 3, (sum(lengths),), device=device)
    tokens[:, 0] = stones == 1
    tokens[:, 1] = stones == 2
    tokens[:, 7] = stones == 0
    tokens[:, 9] = 1
    if channels == 6:
        tokens = tokens[:, (0, 1, 6, 7, 8, 9)]
    return (tokens, offsets, local // widths, local % widths,
            torch.repeat_interleave(torch.arange(len(sides), device=device), counts), max(lengths))


def loss_for(result, tactical):
    if tactical:
        return result["policy_logits_packed"].float().softmax(dim=0).square().mean() + result["outcome_logits"].float().square().mean()
    return (result["policy_logits_packed"].float().softmax(dim=0).square().mean()
            + result["wdl_logits"].float().square().mean()
            + result["future_ownership_logits_packed"].float().square().mean()
            + result["next_shape_loc_packed"].float().square().mean()
            + result["moves_left_fraction"].float().mean()
            + result["search_value"].float().square().mean())


def check(model_class, batch_size, full_size, backend, local_stem=False):
    device = torch.device("cuda")
    config = {} if full_size else {"hidden_size": 32, "num_heads": 4, "num_layers": 2}
    if model_class is KataGoGomokuNet and local_stem:
        config["local_stem"] = True
    model = model_class(**config).to(device).train()
    tactical = isinstance(model, GomokuKillerNet)
    channels = getattr(model, "live_input_channels", model.in_channels)
    if tactical:
        assert channels == KillerFeatureEncoder.TOTAL_CHANNELS
    real_compile = torch.compile
    compile_count = 0

    def compile_with_counter(fn, **options):
        config_patches = options.pop("options", {})

        def count_graph(graph, inputs):
            nonlocal compile_count
            compile_count += 1
            if backend == "inductor":
                return compile_fx(graph, inputs, config_patches=config_patches)
            return lookup_backend(backend)(graph, inputs)

        return real_compile(fn, **(options | {"backend": count_graph}))

    with patch.object(torch, "compile", side_effect=compile_with_counter):
        run = make_packed_training_forward(model, device, True, batch_size, tactical=tactical)

    def fill(pattern):
        return tuple(pattern[i % len(pattern)] for i in range(batch_size))

    cases = [fill((9, 15)), fill((11, 19)), fill((19,)), (9,), (16,),
             fill((5, 7, 15)), fill((19, 10, 13, 9)), fill((9, 15))]
    if not full_size:
        cases.insert(-1, fill((20, 25)))

    for index, sides in enumerate(cases):
        data = packed_inputs(sides, channels, device)
        mask = {"candidate_mask_packed": data[0][:, 7].bool()} if tactical else {}
        with torch.autocast("cuda", dtype=torch.bfloat16):
            eager = model.forward_packed(*data, **mask)
            eager_loss = loss_for(eager, tactical)
        eager_loss.backward()
        reference = [param.grad.detach().clone() if param.grad is not None else None
                     for param in model.parameters()]
        model.zero_grad(set_to_none=True)
        stance = nullcontext() if index == 0 else torch.compiler.set_stance("fail_on_recompile")
        with stance:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                compiled = run(*data, **mask)
                compiled_loss = loss_for(compiled, tactical)
            compiled_loss.backward()
            torch.cuda.synchronize()

        assert compiled.keys() == eager.keys()
        for key in eager:
            torch.testing.assert_close(compiled[key], eager[key], rtol=0.06, atol=0.045)
        for param, expected in zip(model.parameters(), reference):
            if expected is not None:
                torch.testing.assert_close(param.grad, expected, rtol=0.15, atol=0.006)
        if index == 0:
            warmup_graphs = compile_count
            assert warmup_graphs > 0
        assert compile_count == warmup_graphs
        with torch.no_grad():
            for param in model.parameters():
                if param.grad is not None:
                    param.add_(param.grad, alpha=-1e-4)
        model.zero_grad(set_to_none=True)
        print(f"{model_class.__name__}: samples={len(sides)} sizes={sorted(set(sides))}, "
              f"warmup_graphs={warmup_graphs}, recompiles_after_warmup=0", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--full-size", action="store_true")
    parser.add_argument("--backend", default="inductor")
    parser.add_argument("--local-stem", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_bf16_supported():
        parser.error("requires a CUDA device with BF16")
    torch.manual_seed(17)
    for cls in (KataGoGomokuNet, GomokuKillerNet):
        check(cls, args.batch_size, args.full_size, args.backend, args.local_stem)


if __name__ == "__main__":
    main()
