"""Private TensorRT adapter for a frozen KillerNet (never loads training weights)."""
import hashlib
import importlib
import sys
from pathlib import Path
import tempfile

import torch
from torch.nn import functional as F

from model.export_onnx import BoardExport
from training.persistence import atomic_file

MAX_BATCH = 8


class KillerExport(BoardExport):
    def forward(self, features):
        net = self.model
        x = self.trunk(features)
        legal = features[:, 7].flatten(1) > 0.5
        logits = net.policy_head(x).squeeze(-1).float()
        _, pooled, query = net.outcome_readout_head.dense(x, self.size, self.size)
        outcome = (net.outcome_head(pooled) + query).float()
        return F.softmax(logits.masked_fill(~legal, -1e4), -1).masked_fill(~legal, 0), outcome.softmax(-1)


def export_graph(net, size, sample, path):
    wrapper = KillerExport(net, size).eval()
    with torch.no_grad():
        eager = net(sample, sample[:, 7] > 0.5, search_only=True)
        expected = (eager["policy_probs"], eager["outcome_probs"])
        for actual, wanted in zip(wrapper(sample), expected, strict=True):
            torch.testing.assert_close(actual, wanted, atol=3e-4, rtol=1e-3)
        torch.onnx.export(wrapper, sample, path, dynamo=False, opset_version=18,
                          input_names=["features"], output_names=["policy", "outcome"],
                          dynamic_axes={k: {0: "batch"} for k in ("features", "policy", "outcome")})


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
        self.engines = {}

    def _load(self, data):
        engine = self.runtime.deserialize_cuda_engine(data)
        if engine is None:
            raise RuntimeError("Cannot deserialize TensorRT engine")
        context = engine.create_execution_context()
        if context is None:
            raise RuntimeError("Cannot create TensorRT execution context")
        return engine, context

    def prepare(self, size, probes):
        trt = self.trt
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"{self.key}-{size}.plan"
        if path.is_file():
            try:
                self.engines[size] = self._load(path.read_bytes())
                self._verify(size, probes)
                return
            except Exception:
                self.engines.pop(size, None)

        with tempfile.TemporaryDirectory(dir=self.directory) as tmp:
            onnx_path = str(Path(tmp) / "killer.onnx")
            export_graph(self.net, size, probes[:2], onnx_path)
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
                graph = convert_float_to_float16(
                    graph, keep_io_types=True, node_block_list=square_nodes,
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
            shape = (21, size, size)
            if profile.set_shape("features", (1, *shape), (4, *shape), (MAX_BATCH, *shape)) is False:
                raise RuntimeError("TensorRT rejected KillerNet batch profile")
            if config.add_optimization_profile(profile) < 0:
                raise RuntimeError("Could not register TensorRT batch profile")
            serialized = builder.build_serialized_network(network, config)
            if serialized is None:
                raise RuntimeError("KillerNet TensorRT build failed")
            data = bytes(serialized)
        self.engines[size] = self._load(data)
        try:
            self._verify(size, probes)
            with atomic_file(path, "wb") as out:
                out.write(data)
        except Exception:
            self.engines.pop(size, None)
            raise

    @torch.inference_mode()
    def _verify(self, size, probes):
        for count in (1, 3, MAX_BATCH):
            sample = probes[torch.arange(count, device=probes.device) % len(probes)]
            expected = self.net(sample, sample[:, 7] > 0.5, search_only=True)
            got = self.infer(sample)
            for actual, key in zip(got, ("policy_probs", "outcome_probs"), strict=True):
                torch.testing.assert_close(actual, expected[key].float(), atol=0.006, rtol=0.02)
            if torch.count_nonzero(got[0][sample[:, 7].flatten(1) <= 0.5]):
                raise RuntimeError("TensorRT policy has nonzero probability for an illegal action")

    @torch.inference_mode()
    def infer(self, features):
        size = features.shape[-1]
        _, context = self.engines[size]
        with torch.cuda.device(self.device), torch.cuda.stream(self.stream):
            x = features.to(self.device, dtype=torch.float32).contiguous()
            policy = torch.empty((len(x), size * size), device=self.device, dtype=torch.float32)
            outcome = torch.empty((len(x), 3), device=self.device, dtype=torch.float32)
            if not context.set_input_shape("features", tuple(x.shape)):
                raise RuntimeError("TensorRT input shape outside profile")
            for name, tensor in (("features", x), ("policy", policy), ("outcome", outcome)):
                if not context.set_tensor_address(name, tensor.data_ptr()):
                    raise RuntimeError(f"TensorRT rejected address: {name}")
            stream = torch.cuda.current_stream(self.device)
            if not context.execute_async_v3(stream.cuda_stream):
                stream.synchronize()
                raise RuntimeError("TensorRT execution failed")
            merged = torch.cat((policy, outcome), dim=-1).cpu()
            return merged[:, :-3], merged[:, -3:]
