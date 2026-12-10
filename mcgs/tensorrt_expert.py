"""Private TensorRT adapter for a frozen KillerNet (never loads training weights)."""
import hashlib
import importlib
import sys
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from model.board_stem import GomokuConvStem
from model.export_onnx import BoardExport, norm, rms
from training.persistence import atomic_file

MAX_BATCH = 8


MIN_SIDE, MAX_SIDE = 9, 19
BOARD_SIZES = tuple(range(MIN_SIDE, MAX_SIDE + 1))


class KillerExport(BoardExport):
    """One graph, native-resolution tokens, no padded inference."""

    def __init__(self, net):
        super().__init__(net, MAX_SIDE)
        stem = net.token_stem
        if not isinstance(stem, GomokuConvStem):
            raise ValueError("Dynamic Killer export requires the production CNN stem")

        def table(offsets, stride):
            # A small integer table, indexed by the runtime side. Positions
            # outside the *real* board map to its zero sentinel, n*n.
            entries = []
            for size in BOARD_SIZES:
                coords = torch.arange(size)
                y, x = (v.flatten()[:, None] for v in torch.meshgrid(coords, coords, indexing="ij"))
                yy, xx = y + offsets[:, 0], x + offsets[:, 1]
                valid = (yy >= 0) & (yy < size) & (xx >= 0) & (xx < size)
                idx = torch.where(valid, yy * stride(size) + xx, size * size)
                entries.append(F.pad(idx, (0, 0, 0, MAX_SIDE**2 - size**2)))
            return torch.stack(entries)

        self.register_buffer("rope_positions", table(torch.zeros((1, 2), dtype=torch.long),
                                                     lambda _: MAX_SIDE).squeeze(-1))
        self.register_buffer("lines", table(stem.line_offsets, lambda n: n).reshape(
            len(BOARD_SIZES), MAX_SIDE**2, 4, 9))
        self.register_buffer("crosses", table(stem.cross_offsets, lambda n: n))

    @staticmethod
    def pick(table, side, cells):
        return table.index_select(0, (side - MIN_SIDE).reshape(1)).squeeze(0)[:cells]

    def forward(self, features):
        net = self.model
        raw = features.flatten(2).transpose(1, 2)
        b, cells, _ = raw.shape
        height, width = features.shape[-2:]
        side = torch._shape_as_tensor(features)[-1].to(features.device)
        stem = net.token_stem
        lines = self.pick(self.lines, side, cells)
        crosses = self.pick(self.crosses, side, cells)
        center = stem.input_proj(raw)
        low = F.silu(stem.reduce(raw))

        def neighbors(value, index):
            padded = torch.cat((value, torch.zeros_like(value[:, :1])), dim=1)
            return padded.index_select(1, index.flatten()).reshape(b, cells, 9, value.shape[-1])

        along = torch.cat(tuple(
            (neighbors(part, lines[:, direction]) * stem.line_kernel[direction]).sum(dim=2)
            for direction, part in enumerate(low.chunk(4, dim=-1))
        ), dim=-1)
        mixed = F.silu(stem.mix(low + F.silu(along)))
        cross = (neighbors(mixed, crosses) * stem.cross_kernel).sum(dim=2)
        x = norm(stem.input_norm, F.silu(center + stem.expand(mixed + F.silu(cross))))
        positions = self.pick(self.rope_positions, side, cells)
        cos, sin = self.cosine.index_select(0, positions), self.sine.index_select(0, positions)

        def rotate(q):
            rope = net.rope_2d
            axis = 2 * rope.quarter_dim
            left, right, tail = q.split((axis, axis, q.shape[-1] - 2 * axis), dim=-1)
            rotated = torch.cat((rope._rotate_half(left), rope._rotate_half(right)), dim=-1)
            return torch.cat((q[..., :2 * axis] * cos + rotated * sin, tail), dim=-1)

        for layer in net.layers:
            h = norm(layer.norm1, x)
            a = layer.attn
            shape = (b, cells, a.num_heads, a.head_dim)
            q = rms(a.q_proj(h).reshape(shape), 1e-5) * (0.55 * a.q_head_gain * a.q_head_log_scale.exp()[:, None])
            k = rms(a.k_proj(h).reshape(shape), 1e-5) * (0.55 * a.k_head_gain)
            v = a.v_proj(h).reshape(shape)
            if a.use_rope:
                q, k = rotate(q), rotate(k)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            attention = ((q @ k.transpose(-2, -1)) * (a.head_dim ** -0.5)).softmax(dim=-1)
            mixed = (attention @ v).transpose(1, 2).reshape(b, cells, a.hidden_size)
            x = x + a.out_proj(mixed * a.attn_gate(h).sigmoid())
            x = x + layer.ffn(norm(layer.norm2, x))
        x = norm(net.final_norm, x)
        legal = features[:, 7].flatten(1) > 0.5
        logits = net.policy_head(x).squeeze(-1).float()
        _, pooled, query = net.outcome_readout_head.dense(x, height, width)
        outcome = (net.outcome_head(pooled) + query).float()
        return F.softmax(logits.masked_fill(~legal, -1e4), -1).masked_fill(~legal, 0), outcome.softmax(-1)


def export_graph(net, probes, path):
    wrapper = KillerExport(net).eval()
    with torch.no_grad():
        for sample in probes.values():
            eager = net(sample, sample[:, 7] > 0.5, search_only=True)
            for actual, key in zip(wrapper(sample), ("policy_probs", "outcome_probs"), strict=True):
                torch.testing.assert_close(actual, eager[key], atol=3e-4, rtol=1e-3)
        torch.onnx.export(wrapper, probes[15][:2], path, dynamo=False, opset_version=18,
                          input_names=["features"], output_names=["policy", "outcome"],
                          dynamic_axes={"features": {0: "batch", 2: "side", 3: "side"},
                                        "policy": {0: "batch", 1: "cells"}, "outcome": {0: "batch"}})


def cache_fingerprint():
    # Tie cached engines to the actual export/model implementation rather than
    # reusing old serialized graphs after a source upgrade.
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256(Path(__file__).read_bytes())
    for p in sorted((root / "model").glob("*.py")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()


class TensorRTTeacher:
    def __init__(self, net, revision, device, directory):
        local_runtime = Path(__file__).resolve().parents[1] / "build" / "tensorrt-runtime"
        if local_runtime.is_dir() and str(local_runtime) not in sys.path:
            sys.path.append(str(local_runtime))
        try:
            trt = importlib.import_module("tensorrt")
            self.rtx = False
        except (ImportError, OSError):
            trt = importlib.import_module("tensorrt_rtx")
            self.rtx = True
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        self.runtime = trt.Runtime(self.logger)
        self.net = net
        self.device = device
        self.directory = Path(directory)
        self.stream = torch.cuda.Stream(device=device)
        props = torch.cuda.get_device_properties(device)
        fingerprint = (revision, cache_fingerprint(), trt.__name__, trt.__version__, torch.version.cuda,
                       props.name, props.major, props.minor)
        self.key = hashlib.sha256(repr(fingerprint).encode()).hexdigest()
        self.engine = None

    def supports(self, size):
        return self.engine is not None and size in BOARD_SIZES

    def _load(self, data):
        engine = self.runtime.deserialize_cuda_engine(data)
        if engine is None:
            raise RuntimeError("Cannot deserialize TensorRT engine")
        context = engine.create_execution_context()
        if context is None:
            raise RuntimeError("Cannot create TensorRT execution context")
        return engine, context

    def prepare(self, probes):
        if set(probes) != set(BOARD_SIZES):
            raise ValueError("Validation probes must cover every dynamic board size")
        trt = self.trt
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{self.key}-dynamic-{MIN_SIDE}-{MAX_SIDE}.plan"
        if path.is_file():
            try:
                self.engine = self._load(path.read_bytes())
                self._verify(probes)
                return
            except Exception:
                self.engine = None

        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            onnx_path = str(Path(tmp) / "killer.onnx")
            export_graph(self.net, probes, onnx_path)
            builder = trt.Builder(self.logger)
            if self.rtx:
                # TensorRT-RTX uses strong typing. Keep the runtime boundary
                # FP32 and make mixed precision explicit inside the graph.
                import onnx
                from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST, convert_float_to_float16
                graph = onnx.load(onnx_path)
                # Reductions and the square feeding RMSNorm stay FP32.
                producers = {out: node for node in graph.graph.node for out in node.output}
                square_nodes = [producers[node.input[0]].name for node in graph.graph.node
                                if node.op_type == "ReduceMean" and node.input[0] in producers
                                and producers[node.input[0]].op_type in {"Mul", "Pow"}]
                # Keep the two final probability normalizers in FP32. RTX
                # otherwise rounds individual probabilities through FP16.
                output_softmax = []
                for output in graph.graph.output:
                    node = producers[output.name]
                    while node.op_type in {"Where", "Cast", "Identity"}:
                        node = producers[node.input[2 if node.op_type == "Where" else 0]]
                    if node.op_type != "Softmax":
                        raise RuntimeError("Unexpected Killer probability output graph")
                    output_softmax.append(node.name)
                graph = convert_float_to_float16(
                    graph, keep_io_types=True, node_block_list=[*square_nodes, *output_softmax],
                    op_block_list=[*DEFAULT_OP_BLOCK_LIST, "ReduceMean", "Pow", "LayerNormalization"],
                )
                onnx.save_model(graph, onnx_path)
                flags = 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
                network = builder.create_network(flags)
            else:
                network = builder.create_network()
            parser = trt.OnnxParser(network, self.logger)
            if not parser.parse_from_file(onnx_path):
                raise RuntimeError("; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
            config = builder.create_builder_config()
            if hasattr(trt.MemoryPoolType, "WORKSPACE"):
                config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 256 << 20)
            if hasattr(trt.BuilderFlag, "TF32"):
                config.clear_flag(trt.BuilderFlag.TF32)
            if not self.rtx and builder.platform_has_fast_fp16:
                config.set_flag(trt.BuilderFlag.FP16)
            profile = builder.create_optimization_profile()
            if profile.set_shape("features", (1, 21, MIN_SIDE, MIN_SIDE), (4, 21, 15, 15),
                                 (MAX_BATCH, 21, MAX_SIDE, MAX_SIDE)) is False:
                raise RuntimeError("TensorRT rejected KillerNet batch profile")
            if config.add_optimization_profile(profile) < 0:
                raise RuntimeError("Could not register TensorRT batch profile")
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("KillerNet TensorRT build failed")
            data = bytes(serialized)
        self.engine = self._load(data)
        try:
            self._verify(probes)
            with atomic_file(path, "wb") as out:
                out.write(data)
        except Exception:
            self.engine = None
            raise

    @torch.inference_mode()
    def _verify(self, probes):
        for size, positions in probes.items():
            counts = (1, 3, MAX_BATCH) if size in (MIN_SIDE, 15, MAX_SIDE) else (len(positions),)
            self._verify_size(positions, counts)

    def _verify_size(self, probes, counts):
        for count in counts:
            sample = probes[torch.arange(count, device=probes.device) % len(probes)]
            expected = self.net(sample, sample[:, 7] > 0.5, search_only=True)
            got = self.infer(sample)
            for actual, key in zip(got, ("policy_probs", "outcome_probs"), strict=True):
                torch.testing.assert_close(actual, expected[key].float(), atol=0.006, rtol=0.02)
            if torch.count_nonzero(got[0][sample[:, 7].flatten(1) <= 0.5]):
                raise RuntimeError("TensorRT policy has nonzero probability for an illegal action")

    @torch.inference_mode()
    def infer(self, features):
        if features.ndim != 4:
            raise ValueError("Expected a four-dimensional Killer feature batch")
        size = features.shape[-1]
        if (not self.supports(size) or features.shape[1:3] != (21, size)
                or not 1 <= len(features) <= MAX_BATCH):
            raise ValueError("Expected a prepared engine and (1–8, 21, side, side) input")
        _, context = self.engine
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            x = features.to(self.device, dtype=torch.float32).contiguous()
            if not context.set_input_shape("features", tuple(x.shape)):
                raise RuntimeError("TensorRT input shape outside profile")
            policy_shape, outcome_shape = (len(x), size * size), (len(x), 3)
            if (tuple(context.get_tensor_shape("policy")) != policy_shape or
                    tuple(context.get_tensor_shape("outcome")) != outcome_shape):
                raise RuntimeError("TensorRT output dimensions differ from the active board")
            policy = torch.empty(policy_shape, device=self.device, dtype=torch.float32)
            outcome = torch.empty(outcome_shape, device=self.device, dtype=torch.float32)
            for name, tensor in (("features", x), ("policy", policy), ("outcome", outcome)):
                if not context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"TensorRT rejected address: {name}")
            stream = torch.cuda.current_stream(self.device)
            if not context.execute_async_v3(stream.cuda_stream):
                stream.synchronize()
                raise RuntimeError("TensorRT execution failed")
            # Maintain the probability contract also on standard TensorRT;
            # an all-illegal policy remains all-zero, not NaN.
            policy_mass = policy.sum(-1, keepdim=True)
            policy = policy / torch.where(policy_mass > 0, policy_mass, 1)
            outcome = outcome / outcome.sum(-1, keepdim=True)
            merged = torch.cat((policy, outcome), dim=-1).cpu()
            return merged[:, :-3], merged[:, -3:]
