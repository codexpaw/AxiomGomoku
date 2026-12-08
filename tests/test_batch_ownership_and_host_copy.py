import threading
from concurrent.futures import Future
from unittest.mock import patch

import pytest
import torch

from engine.gomoku_board import GomokuBoard
from mcgs.inference import BatchInferenceServer, _CACHES, pack_cuda_search_outputs, search_forward
from mcgs.pure_mcgs import PureMCGS
from model.feature_encoder import GomokuFeatureEncoder
from model.gomoku_transformer import KataGoGomokuNet


def _net():
    torch.manual_seed(2026)
    return KataGoGomokuNet(hidden_size=32, num_layers=2, num_heads=4).eval()


def _positions(target=9):
    encoder = GomokuFeatureEncoder()
    rows = []
    for moves in (((4, 4), (5, 6)), ((6, 3), (4, 6), (5, 4)), ((1, 4), (5, 3), (3, 4), (3, 6))):
        board = GomokuBoard(9)
        for move in moves:
            board.step(*move)
        rows.append(torch.from_numpy(encoder.encode(board, target)).float())
    x = torch.stack(rows)
    return x, x[:, 7].flatten(1).bool()


@pytest.mark.parametrize("target", [9, 11])
def test_eager_ownership_returns_every_requested_row(target):
    net = _net()
    x, mask = _positions(target)
    with torch.inference_mode():
        ref = net(x, legal_mask=mask, assume_full_board=target == 9)["ownership"]
        out = search_forward(net, x, mask, torch.float32, full_board=target == 9,
                             ownership=True, to_host=True)
    actual = out["ownership"]
    assert actual.dtype == torch.float32
    assert actual.shape == (len(x), target * target)
    assert not torch.equal(actual[0], actual[1])
    torch.testing.assert_close(actual, ref, atol=0, rtol=0)


def test_already_cpu_search_outputs_are_returned_without_repacking():
    result = {"policy_probs": torch.rand(4, 6)[:, :3], "ownership": torch.rand(4, 8)[:, :4]}
    with patch("torch.cat", side_effect=AssertionError("must avoid CPU repack")):
        assert pack_cuda_search_outputs(result) is result


def test_inference_dispatch_slices_ownership_by_request():
    # Model calls are mocked to isolate graph-output ownership dispatch, but
    # both requests use real encoded boards and futures.
    x, mask = _positions()
    out = {"policy_probs": torch.rand(3, 100)[:, :81],
           "ownership": torch.arange(300, dtype=torch.float32).reshape(3, 100)[:, :81]}
    server = BatchInferenceServer(_net(), "cpu", torch.float32, threading.Lock())
    a, b = Future(), Future()
    with patch("mcgs.inference.search_forward", return_value=out):
        server._dispatch([(x[:1], mask[:1], True, True, a),
                          (x[1:], mask[1:], True, True, b)])
    assert a.result()["ownership"].shape == (1, 81)
    assert b.result()["ownership"].shape == (2, 81)
    assert b.result()["ownership"].stride() == out["ownership"].stride()
    torch.testing.assert_close(a.result()["ownership"], out["ownership"][:1])
    torch.testing.assert_close(b.result()["ownership"], out["ownership"][1:])


def _cuda_precision():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    if torch.cuda.mem_get_info()[0] < 768 * 1024**2:
        pytest.skip("insufficient free CUDA memory")
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


@pytest.mark.parametrize("to_host", [False, True])
def test_cuda_graph_ownership_slices_active_batch_and_matches_eager(monkeypatch, to_host):
    dtype = _cuda_precision()
    x, mask = _positions()
    x, mask = x.cuda(), mask.cuda()
    net = _net().cuda()
    # B=3 is captured in bucket 4. Compare against the same kernel size to
    # remove numerical differences that can arise from a different GEMM batch.
    x4 = torch.cat([x, x[-1:]])
    mask4 = torch.cat([mask, mask[-1:]])
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        monkeypatch.setenv("GOMOKU_CUDA_GRAPH", "0")
        eager = search_forward(net, x4, mask4, dtype, ownership=True)
        monkeypatch.setenv("GOMOKU_CUDA_GRAPH", "1")
        for _ in range(7):
            got = search_forward(net, x, mask, dtype, ownership=True, to_host=to_host)
        assert len(_CACHES[net].captures) == 1
        graph = next(iter(_CACHES[net].captures.values()))
        assert got["ownership"].shape == (3, 81)
        assert got["ownership"].dtype == torch.float32
        if to_host:
            assert got["ownership"].device.type == "cpu"
            assert got["ownership"].untyped_storage().data_ptr() == got["policy_probs"].untyped_storage().data_ptr()
            assert any(n == "ownership" for n,*_ in graph.host_layout)
        for name, val in got.items():
            ref = eager[name][:3].float() if to_host else eager[name][:3]
            torch.testing.assert_close(val, ref.to(val.device), rtol=0, atol=0)
        # A different actual batch using the same bucket must not expose
        # padded rows; previously bucket-sized ownership could leak out.
        previous = got["ownership"].clone()
        got2 = search_forward(net, x[1:], mask[1:], dtype, ownership=True, to_host=to_host)
        assert got2["ownership"].shape == (2, 81)
        assert next(iter(_CACHES[net].captures.values())) is graph
        torch.testing.assert_close(got["ownership"], previous, rtol=0, atol=0)


def test_cuda_eager_fallback_and_graph_capture_buffer_are_both_used_under_lock(monkeypatch):
    dtype = _cuda_precision()
    x, mask = _positions()
    net = _net().cuda()
    server = BatchInferenceServer(net, "cuda", dtype, threading.Lock())
    def request():
        fut = Future()
        server._dispatch([(x, mask, True, True, fut)])
        return fut.result()
    monkeypatch.setenv("GOMOKU_CUDA_GRAPH", "0")
    with patch("mcgs.inference.pack_cuda_search_outputs", wraps=pack_cuda_search_outputs) as transfer:
        fallback = request()
        assert transfer.call_count == 1
    assert all(v.device.type == "cpu" for v in fallback.values())
    assert fallback["ownership"].shape == (3, 81)
    monkeypatch.setenv("GOMOKU_CUDA_GRAPH", "1")
    for _ in range(7):
        request()
    with patch("mcgs.inference.pack_cuda_search_outputs", side_effect=AssertionError("unexpected CPU repack")):
        captured = request()
    assert captured["ownership"].shape == (3, 81)
    assert captured["ownership"].dtype == torch.float32
    assert captured["ownership"].untyped_storage().data_ptr() == captured["policy_probs"].untyped_storage().data_ptr()

    # The direct PureMCGS path also accepts captured host views without repacking.
    engine = PureMCGS(net, GomokuFeatureEncoder(), "cuda", root_proof_ms=0)
    board = GomokuBoard(9)
    callback, *_ = engine._make_eval_callback(board, None, 9)
    for _ in range(7):
        callback(x, mask)
    with patch("mcgs.pure_mcgs.pack_cuda_search_outputs", side_effect=AssertionError("unexpected CPU repack")):
        pol, q = callback(x, mask)
    assert pol.shape == (3, 81) and q.shape == (3,)
