"""Export board-size-specific policy and WDL inference for the native engine."""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch
from torch import nn

from model.gomoku_transformer import KataGoGomokuNet
from model.board_stem import GomokuConvStem


def rms(x, eps):
    return x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)


def norm(layer, x):
    return rms(x, layer.eps or 1e-5) * layer.weight


class BoardExport(nn.Module):
    def __init__(self, model, size):
        super().__init__()
        self.model = model
        self.size = size
        self.cells = size * size
        coords = torch.arange(size)
        r, c = torch.meshgrid(coords, coords, indexing="ij")
        with torch.no_grad():
            phase = model.rope_2d._phase(r.flatten(), c.flatten(), coords.device)
        self.register_buffer("rows", r.flatten(), persistent=False)
        self.register_buffer("cols", c.flatten(), persistent=False)
        self.register_buffer("cosine", phase.cos())
        self.register_buffer("sine", phase.sin())

    def rotate(self, q):
        axis = 2 * self.model.rope_2d.quarter_dim
        left, right, tail = q.split((axis, axis, q.shape[-1] - 2 * axis), dim=-1)
        rotated = torch.cat((self.model.rope_2d._rotate_half(left),
                             self.model.rope_2d._rotate_half(right)), dim=-1)
        return torch.cat((q[..., :2 * axis] * self.cosine + rotated * self.sine, tail), dim=-1)

    def trunk(self, features):
        raw = features.flatten(2).transpose(1, 2)
        stem = self.model.token_stem
        if isinstance(stem, GomokuConvStem):
            batch = raw.shape[0]
            groups = torch.arange(batch, device=raw.device)[:, None].expand(-1, self.cells).reshape(-1)
            projected = stem.project_packed(raw.flatten(0, 1), self.rows.repeat(batch), self.cols.repeat(batch),
                                            groups, batch).reshape(batch, self.cells, self.model.hidden_size)
            x = norm(stem.input_norm, torch.nn.functional.silu(projected))
        else:
            projected = stem.input_proj(raw)
            if stem.local_projection is not None:
                batch = raw.shape[0]
                group = torch.arange(batch, device=raw.device)[:, None].expand(-1, self.cells).reshape(-1)
                local = stem._local(raw.flatten(0, 1), self.rows.repeat(batch), self.cols.repeat(batch), group, batch)
                projected = projected + local.reshape_as(projected)
            x = norm(stem.input_norm, torch.nn.functional.silu(projected))
            x = x + stem.ffn1(norm(stem.norm1, x))
            x = x + stem.ffn2(norm(stem.norm2, x))
        for layer in self.model.layers:
            h = norm(layer.norm1, x)
            a = layer.attn
            shape = (-1, self.cells, a.num_heads, a.head_dim)
            q = rms(a.q_proj(h).reshape(shape), 1e-5) * (0.55 * a.q_head_gain * a.q_head_log_scale.exp()[:, None])
            k = rms(a.k_proj(h).reshape(shape), 1e-5) * (0.55 * a.k_head_gain)
            v = a.v_proj(h).reshape(shape)
            if a.use_rope:
                q, k = self.rotate(q), self.rotate(k)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            attention = ((q @ k.transpose(-2, -1)) * (a.head_dim ** -0.5)).softmax(dim=-1)
            mixed = (attention @ v).transpose(1, 2).reshape(-1, self.cells, a.hidden_size)
            x = x + a.out_proj(mixed * a.attn_gate(h).sigmoid())
            x = x + layer.ffn(norm(layer.norm2, x))
        return norm(self.model.final_norm, x)

    def forward(self, features):
        x = self.trunk(features)
        legal = features[:, 7].flatten(1) > 0.5
        policy = self.model.policy_head(x).squeeze(-1).masked_fill(~legal, -1e9).softmax(dim=-1)
        _, value_pool = self.model.value_readout_head.dense(x, self.size, self.size)
        _, wdl, _ = self.model._wdl(value_pool)
        return policy.masked_fill(~legal, 0), wdl


def quantize_onnx(source, target):
    # ORT saves temporary external tensor data through ONNX, which asks
    # libuuid for a time-based UUID. That call can hang on WSL. Only the
    # isolated quantizer needs the random UUID used for these filenames.
    subprocess.run(
        [sys.executable, "-c", """
import sys
import uuid

from onnxruntime.quantization import QuantType, quantize_dynamic

uuid.uuid1 = uuid.uuid4
quantize_dynamic(sys.argv[1], sys.argv[2], weight_type=QuantType.QInt8,
                 per_channel=True, op_types_to_quantize=["MatMul", "Gemm"])
""", str(source), str(target)],
        check=True,
    )


def export_checkpoint(checkpoint, output, size, quantize=False):
    import onnx
    import onnxruntime as ort

    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = state.get("model_state_dict", state)
    state = {key.removeprefix("_orig_mod."): value for key, value in state.items()}
    layers = {int(key.split(".")[1]) for key in state if key.startswith("layers.")}
    model = KataGoGomokuNet(hidden_size=state["token_stem.input_proj.weight"].shape[0],
                            num_layers=len(layers), num_heads=state["layers.0.attn.q_head_gain"].shape[0]).eval()
    model.load_checkpoint_state_dict(state)
    wrapper = BoardExport(model, size).eval()
    from engine.gomoku_board import GomokuBoard
    from model.feature_encoder import GomokuFeatureEncoder

    board = GomokuBoard(size)
    encoder = GomokuFeatureEncoder()
    probes = [encoder.encode(board)]
    for r, c in ((size // 2, size // 2), (size // 2 - 1, size // 2), (1, 2)):
        board.step(r, c)
    probes.append(encoder.encode(board))
    sample = torch.from_numpy(np.stack(probes))
    with torch.inference_mode():
        expected = model(sample, assume_full_board=True)
        policy, wdl = wrapper(sample)
        torch.testing.assert_close(policy, expected["policy_probs"], atol=1e-5, rtol=1e-4)
        torch.testing.assert_close(wdl, expected["wdl_probs"], atol=1e-5, rtol=1e-4)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as directory:
        float_path = Path(directory) / "float.onnx"
        torch.onnx.export(wrapper, sample, float_path, dynamo=False, opset_version=18,
                          input_names=["features"], output_names=["policy", "wdl"],
                          dynamic_axes={name: {0: "batch"} for name in ("features", "policy", "wdl")})
        artifact = float_path
        if quantize:
            artifact = Path(directory) / "int8.onnx"
            quantize_onnx(float_path, artifact)
        onnx.checker.check_model(artifact)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        session = ort.InferenceSession(str(artifact), sess_options=options, providers=["CPUExecutionProvider"])
        for batch in (sample[:1], sample):
            got_policy, got_wdl = session.run(None, {"features": batch.numpy()})
            tolerance = 0.04 if quantize else 1e-5
            np.testing.assert_allclose(got_policy, policy[:len(batch)].detach().numpy(), atol=tolerance, rtol=1e-4)
            np.testing.assert_allclose(got_wdl, wdl[:len(batch)].detach().numpy(), atol=tolerance, rtol=1e-4)
            assert np.all(got_policy[batch[:, 7].numpy().reshape(len(batch), -1) == 0] == 0)
        artifact.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--size", type=int, default=15, choices=range(5, 26))
    parser.add_argument("--int8", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    export_checkpoint(args.checkpoint, args.output, args.size, args.int8)


if __name__ == "__main__":
    main()
