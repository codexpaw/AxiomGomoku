from fastapi.testclient import TestClient


def test_web_killer_uses_current_features_without_rapfi(monkeypatch, tmp_path):
    monkeypatch.setenv("GOMOKU_DEVICE", "cpu")
    monkeypatch.setenv("GOMOKU_CHECKPOINT_DIR", str(tmp_path))
    monkeypatch.setenv("GOMOKU_RAPFI_EXE", str(tmp_path / "missing-rapfi"))
    from server import app as web
    from model.killer_feature_encoder import KillerFeatureEncoder

    monkeypatch.setattr(web, "heuristic_bot", None)
    monkeypatch.setattr(web, "CHECKPOINT_DIR", tmp_path)
    assert web.killer_model.in_channels == KillerFeatureEncoder.TOTAL_CHANNELS
    search = web.killer_mcgs.search

    def short_search(board, **kwargs):
        return search(board, num_simulations=2, batch_k=1)

    monkeypatch.setattr(web.killer_mcgs, "search", short_search)
    with TestClient(web.app) as client:
        assert client.post("/api/reset", json={"size": 5}).status_code == 200
        response = client.post("/api/killer_solve")
        assert response.status_code == 200, response.text
        payload = response.json()
        assert payload["best_move"] is not None
        assert abs(sum(payload["outcome_probs"].values()) - 1) < 0.001


def test_web_analysis_reports_graph_proof_in_black_perspective(monkeypatch, tmp_path):
    monkeypatch.setenv("GOMOKU_DEVICE", "cpu")
    monkeypatch.setenv("GOMOKU_CHECKPOINT_DIR", str(tmp_path))
    from server import app as web

    monkeypatch.setattr(web, "CHECKPOINT_DIR", tmp_path)
    moves = [(4, 3), (0, 0), (4, 4), (0, 1), (4, 5), (1, 0)]
    with TestClient(web.app) as client:
        result = client.post("/api/analysis", json={"size": 9, "moves": moves, "simulations": 1})
    assert result.status_code == 200, result.text
    analysis = result.json()
    assert analysis["status"] == "PROVEN_WIN"
    assert analysis["endInPly"] == 3
    assert analysis["search_value_black"] == analysis["winrate"] == 1.0
    assert analysis["wdl_black"] == {"win": 1.0, "draw": 0.0, "loss": 0.0}


def test_export_wrapper_uses_current_policy_and_wdl_readout():
    import torch
    from engine.gomoku_board import GomokuBoard
    from model.export_onnx import BoardExport
    from model.feature_encoder import GomokuFeatureEncoder
    from model.gomoku_transformer import KataGoGomokuNet

    size = 9
    board = GomokuBoard(size)
    encoder = GomokuFeatureEncoder()
    empty = torch.from_numpy(encoder.encode(board))
    board.step(4, 3)
    board.step(5, 4)
    played = torch.from_numpy(encoder.encode(board))
    features = torch.stack((empty, played))
    model = KataGoGomokuNet(hidden_size=64, num_layers=2, num_heads=8).eval()
    wrapper = BoardExport(model, size).eval()

    with torch.inference_mode():
        expected = model(features, assume_full_board=True, search_only=True)
        policy, wdl = wrapper(features)

    torch.testing.assert_close(policy, expected["policy_probs"], atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(wdl, expected["wdl_probs"], atol=1e-5, rtol=1e-4)
    assert torch.count_nonzero(policy[features[:, 7].flatten(1) == 0]) == 0
