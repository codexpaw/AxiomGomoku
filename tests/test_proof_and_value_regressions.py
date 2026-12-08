import pytest
import numpy as np
import torch

from engine.gomoku_cpp import FastBoard, FastMCGSEngine, genius_tss_ext
from model.gomoku_transformer import KataGoGomokuNet
from training.train import value_targets


def test_root_win_certificate_survives_a_graph_reset():
    grid = np.zeros((9, 9), dtype=np.int32)
    grid[4, 3:6] = 1
    grid[0, :3] = -1
    board = FastBoard(9)
    board.set_board(grid, 1)
    engine = FastMCGSEngine(root_proof_ms=100)

    def no_inference(*_):
        raise AssertionError("exact proof should not invoke the network")

    def search():
        return engine.search(board, 1400, 0, False, 0.3, 0, 9, no_inference, -1, 0.75, 16)

    _, q, move, *_ = search()
    assert q == 1 and engine.stats()["proof_available"]
    grid.flat[move] = 1
    grid[0, 8] = -1
    board.set_board(grid, 1)
    engine.reset(keep_proofs=True)
    _, q, response, *_ = search()
    assert q == 1 and engine.stats()["proof_carried"]
    assert response in board.get_instant_win_points(1)
    grid[4, 4] = 0
    board.set_board(grid, 1)
    assert engine.follow_win(board) == -1


def test_exact_graph_win_has_a_replayable_certificate_without_deep_root_solver():
    grid = np.zeros((9, 9), dtype=np.int32)
    grid[4, 3:6] = 1
    board = FastBoard(9)
    board.set_board(grid, 1)
    engine = FastMCGSEngine()
    candidate = (grid == 0).astype(np.uint8).ravel()
    policy = candidate.astype(np.float32)
    probs, q, move = engine.search_subspace(board, 1400, 0, candidate, policy)
    assert probs[move] == 1 and q == 1 and engine.stats()["proof_available"]
    grid.flat[move] = 1
    grid[0, 8] = -1
    board.set_board(grid, 1)
    engine.reset(keep_proofs=True)
    assert engine.follow_win(board) in board.get_instant_win_points(1)


def test_wdl_reads_spatial_trunk_and_ignores_legacy_geometry():
    torch.manual_seed(48)
    net = KataGoGomokuNet(hidden_size=32, num_layers=1, num_heads=4).eval()
    state = torch.zeros(2, 10, 9, 9)
    state[:, 0, 4, 3:6] = 1
    state[0, 1, 0, :2] = 1
    state[1, 1, 4, [2, 6]] = 1
    state[:, 7] = 1 - state[:, :2].sum(1)
    state[:, 9] = 1
    ids = torch.arange(2).repeat_interleave(81)
    span = torch.arange(81).repeat(2)
    bounds = torch.tensor([0, 81, 162], dtype=torch.int32)
    with torch.no_grad():
        expected = net(state)
        assert not torch.equal(expected["wdl_probs"][0], expected["wdl_probs"][1])
        state_dict = net.state_dict()
        state_dict["value_geometry.readout.weight"] = torch.full((3, 10), 100.)
        with pytest.raises(RuntimeError, match="Unexpected key"):
            net.load_state_dict(state_dict, strict=True)
        result = net.load_state_dict(state_dict, strict=False)
        assert result.unexpected_keys == ["value_geometry.readout.weight"]
        assert not result.missing_keys
        assert "value_geometry.readout.weight" not in net.state_dict()
        assert torch.equal(net(state)["wdl_probs"], expected["wdl_probs"])
        packed = state.permute(0, 2, 3, 1).reshape(-1, 10)
        got = net.forward_packed(packed, bounds, span // 9, span % 9, ids, 81)
        for k in ("wdl_probs", "moves_left_fraction", "search_value"):
            torch.testing.assert_close(got[k], expected[k], atol=1e-5, rtol=1e-5)
        probs = got["future_occupancy_probs_packed"]
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[..., 0]))
        torch.testing.assert_close(probs[..., 1]-probs[..., 2], got["future_ownership_packed"][:, :3])


def test_future_supervision_distinguishes_empty_and_balanced_color():
    from model.spatial_readout import future_outputs, occupancy_and_color_loss
    fill = torch.zeros(4, 3, requires_grad=True)
    color = torch.zeros(4, 3, requires_grad=True)
    target = torch.tensor([[0.,0.,0.],[1.,1.,1.],[-1.,-1.,-1.],[1.,1.,1.]])
    loss = occupancy_and_color_loss(fill, color, target, torch.tensor([1,1,1,0]))
    loss.backward()
    assert (fill.grad[0] > 0).all() and (fill.grad[1:3] < 0).all()
    assert (color.grad[0] == 0).all() and (color.grad[1] < 0).all() and (color.grad[2] > 0).all()
    assert (fill.grad[3] == 0).all() and (color.grad[3] == 0).all()
    p = future_outputs(torch.tensor([[10.],[-10.]]), torch.zeros(2,1), torch.zeros(2,1))
    assert (p[0] == 0).all()
    assert p[2][0,0,0] < .001 and p[2][1,0,0] > .999


def test_full_search_q_preserves_draw_mass_and_solved_targets():
    wdl = torch.tensor([[1., 0., 0.], [0., 1., 0.], [1., 0., 0.], [0., 0., 1.]])
    q = torch.tensor([-0.5, 0.5, -0.5, -1.0])
    mixed = value_targets(wdl, q, torch.tensor([True, True, False, True]))
    torch.testing.assert_close(mixed[0], torch.tensor([0.8125, 0., 0.1875]))
    assert torch.equal(mixed[1:], wdl[1:])


def test_gumbel_spends_single_and_odd_simulation_budgets():
    def evaluate(features, legal):
        return legal.float().contiguous(), torch.zeros(len(features), dtype=torch.float32)

    board = FastBoard(9)
    for budget in (1, 3, 5, 17, 20):
        search = FastMCGSEngine()
        probabilities, _, move = search.search_gumbel(
            board, budget, 16, 9, evaluate, 50.0, 0.1, 1.0, 16
        )
        stats = search.stats()
        assert 0 <= move < 81 and np.isclose(np.sum(probabilities), 1.0)
        assert stats["root_visits"] == budget + 1
        assert stats["in_flight"] == 0
