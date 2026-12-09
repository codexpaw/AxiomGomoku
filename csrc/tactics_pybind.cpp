#include "gomoku_tactics.h"
#include "gomoku_rules.h"
#include "native_search.h"

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <atomic>
#include <cstring>

namespace py = pybind11;
using namespace gomoku;

namespace {

using ProofBoard = py::array_t<int, py::array::c_style | py::array::forcecast>;

int load_proof_board(const ProofBoard& input, int8_t board[25][25]) {
    const auto n = input.ndim() == 2 ? input.shape(0) : 0;
    if (n < 5 || n > 25 || input.shape(1) != n) throw py::value_error("invalid proof board size");
    for (int r = 0; r < n; ++r) for (int c = 0; c < n; ++c) {
        const int value = input.data()[r * n + c];
        if (value < -1 || value > 1) throw py::value_error("invalid proof board cell");
        board[r][c] = int8_t(value);
    }
    return int(n);
}

// Python can release the GIL around a search, but the mutable board, arena
// and telemetry still belong to one operation at a time.
struct PythonSolver : GeniusPastimeSolver {
    using GeniusPastimeSolver::GeniusPastimeSolver;
    std::atomic_flag busy{};

    struct Operation {
        PythonSolver& solver;
        explicit Operation(PythonSolver& s) : solver(s) {
            if (solver.busy.test_and_set(std::memory_order_acquire))
                throw std::runtime_error("A tactical solver is already in use; use one solver per worker");
        }
        ~Operation() { solver.busy.clear(std::memory_order_release); }
        Operation(const Operation&) = delete;
    };
};

py::dict mapped_proof_dict(const std::shared_ptr<ProofNode>& proof, int size,
                           std::vector<ProofSwap>& swaps) {
    if (!proof) return {};
    py::dict out, replies;
    for (const auto& [move, child] : proof->responses)
        replies[py::int_(proof_move_on_board(move, swaps))] = mapped_proof_dict(child, size, swaps);
    for (const auto& alias : proof->aliases) {
        const int move = proof_move_on_board(alias.move, swaps);
        const auto& [representative, child] = proof->responses[alias.response_index];
        swaps.emplace_back(representative, alias.move);
        replies[py::int_(move)] = mapped_proof_dict(child, size, swaps);
        swaps.pop_back();
    }
    const int move = proof_move_on_board(proof->my_move, swaps);
    out["my_move"] = move;
    out["coord"] = py::make_tuple(move / size, move % size);
    out["default_killer_move"] = proof_move_on_board(proof->default_killer_move, swaps);
    out["depth"] = proof->depth;
    out["tag"] = proof->tag;
    out["responses"] = replies;
    return out;
}

py::dict proof_dict(const std::shared_ptr<ProofNode>& proof, int size) {
    std::vector<ProofSwap> swaps;
    return mapped_proof_dict(proof, size, swaps);
}

}  // namespace

PYBIND11_MODULE(genius_tss_ext, m) {
    auto load_rules = [](gomoku::RuleBoard& board,
                         py::array_t<int8_t, py::array::c_style | py::array::forcecast> input) {
        if (input.ndim() != 2 || input.shape(0) != board.size() || input.shape(1) != board.size())
            throw std::invalid_argument("invalid rule board size");
        board.load({input.data(), size_t(input.size())});
    };
    py::enum_<gomoku::Rule>(m, "Rule")
        .value("FREESTYLE", gomoku::Rule::Freestyle)
        .value("STANDARD", gomoku::Rule::Standard)
        .value("RENJU", gomoku::Rule::Renju);
    py::enum_<gomoku::MoveResult>(m, "RuleMove")
        .value("ILLEGAL", gomoku::MoveResult::Illegal)
        .value("FORBIDDEN", gomoku::MoveResult::Forbidden)
        .value("PLAY", gomoku::MoveResult::Play)
        .value("WIN", gomoku::MoveResult::Win);
    py::class_<gomoku::RuleBoard>(m, "RuleBoard")
        .def(py::init<int, gomoku::Rule>())
        .def("load", load_rules)
        .def("judge", &gomoku::RuleBoard::judge)
        .def("legal", &gomoku::RuleBoard::legal);
    m.def("search_rules", [](gomoku::RuleBoard board, int side, int simulations, double ms,
                             const py::function& evaluate) {
        if ((side != 1 && side != -1) || simulations <= 0 || !std::isfinite(ms) || ms < 0 || ms > 60000)
            throw std::invalid_argument("invalid rule search options");
        gomoku::NativeSearch search("");
        const auto result = search.search(board, side, int(ms), simulations, 1, [&](std::span<const float> features) {
            py::array_t<float> input({1, 10, board.size(), board.size()});
            std::copy(features.begin(), features.end(), input.mutable_data());
            return evaluate(std::move(input)).cast<std::pair<std::vector<float>, float>>();
        });
        py::list actions;
        for (const auto& action : result.actions)
            actions.append(py::make_tuple(action.move, action.visits, action.prior, action.value));
        return py::make_tuple(result.move, result.value, actions);
    });
    py::enum_<TSSStatus>(m, "TSSStatus", py::module_local())
        .value("TSS_NONE", TSS_NONE)
        .value("TSS_WIN", TSS_WIN)
        .value("TSS_LOSS", TSS_LOSS)
        .value("TSS_TIMEOUT", TSS_TIMEOUT)
        .value("TSS_NONE_TIMEOUT", TSS_NONE_TIMEOUT)
        .value("TSS_DRAW", TSS_DRAW)
        .export_values();

    py::class_<WinningContinuation>(m, "WinningContinuation", py::module_local())
        .def(py::init<>())
        .def("clear", &WinningContinuation::clear)
        .def("remember", [](WinningContinuation& cursor, const ProofBoard& input, int player, const TSSResult& result) {
            int8_t board[25][25]{};
            const int size = load_proof_board(input, board);
            cursor.remember(board, size, player, result);
        })
        .def("resume", [](WinningContinuation& cursor, const ProofBoard& input, int player) {
            int8_t board[25][25]{};
            const int size = load_proof_board(input, board);
            return cursor.resume(board, size, player);
        });

    py::class_<ProofNode, std::shared_ptr<ProofNode>>(m, "ProofNode", py::module_local())
        .def_readonly("my_move", &ProofNode::my_move)
        .def_readonly("default_killer_move", &ProofNode::default_killer_move)
        .def_readonly("depth", &ProofNode::depth)
        .def_readonly("tag", &ProofNode::tag)
        .def("branches", [](const ProofNode& node) {
            py::list aliases;
            for (const auto& alias : node.aliases)
                aliases.append(py::make_tuple(alias.move, alias.response_index));
            return py::make_tuple(node.responses, std::move(aliases));
        })
        .def("to_dict", &proof_dict, py::arg("board_size") = 15);

    py::class_<TSSResult>(m, "TSSResult", py::module_local())
        .def_readonly("status", &TSSResult::status)
        .def_readonly("best_move", &TSSResult::best_move)
        .def_readonly("depth", &TSSResult::depth)
        .def_readonly("path", &TSSResult::path)
        .def_readonly("is_unsolvable_loss", &TSSResult::is_unsolvable_loss)
        .def_readonly("proof", &TSSResult::proof)
        .def("get_proof_dict", [](const TSSResult& result, int size) { return proof_dict(result.proof, size); },
             py::arg("board_size") = 15);

    py::class_<SolverTelemetry>(m, "SolverTelemetry", py::module_local())
        .def_readonly("total_nodes", &SolverTelemetry::total_nodes)
        .def_readonly("max_depth_reached", &SolverTelemetry::max_depth_reached)
        .def_readonly("eval_threat_count", &SolverTelemetry::eval_threat_count)
        .def_readonly("place_count", &SolverTelemetry::place_count)
        .def_readonly("undo_count", &SolverTelemetry::undo_count)
        .def_readonly("tt_lookups", &SolverTelemetry::tt_lookups)
        .def_readonly("tt_hits_win_loss", &SolverTelemetry::tt_hits_win_loss)
        .def_readonly("tt_depth_hits", &SolverTelemetry::tt_depth_hits)
        .def_readonly("skipped_defenses", &SolverTelemetry::skipped_defenses)
        .def_readonly("window_cut_prunes", &SolverTelemetry::window_cut_prunes)
        .def_readonly("horizon_prunes", &SolverTelemetry::horizon_prunes)
        .def_readonly("quiet_orbit_prunes", &SolverTelemetry::quiet_orbit_prunes)
        .def_readonly("local_lemma_lookups", &SolverTelemetry::local_lemma_lookups)
        .def_readonly("local_lemma_learned", &SolverTelemetry::local_lemma_learned)
        .def_readonly("local_lemma_hits", &SolverTelemetry::local_lemma_hits)
        .def_readonly("local_lemma_rejected", &SolverTelemetry::local_lemma_rejected)
        .def_readonly("local_disproof_lookups", &SolverTelemetry::local_disproof_lookups)
        .def_readonly("local_disproof_learned", &SolverTelemetry::local_disproof_learned)
        .def_readonly("local_disproof_hits", &SolverTelemetry::local_disproof_hits)
        .def_readonly("dfpn_nodes", &SolverTelemetry::dfpn_nodes)
        .def_readonly("extract_misses", &SolverTelemetry::extract_misses)
        .def_readonly("raw_roots", &SolverTelemetry::raw_roots)
        .def_readonly("dfpn_returned_credit", &SolverTelemetry::dfpn_returned_credit)
        .def_readonly("dfpn_probe_skips", &SolverTelemetry::dfpn_probe_skips)
        .def_readonly("dfpn_shared_refreshes", &SolverTelemetry::dfpn_shared_refreshes)
        .def_readonly("dfpn_yields", &SolverTelemetry::dfpn_yields)
        .def_readonly("dfpn_forced_steps", &SolverTelemetry::dfpn_forced_steps)
        .def_readonly("dfpn_symmetric_proofs", &SolverTelemetry::dfpn_symmetric_proofs)
        .def_readonly("dfpn_parallel_certificates", &SolverTelemetry::dfpn_parallel_certificates)
        .def_readonly("dfpn_speculations", &SolverTelemetry::dfpn_speculations)
        .def_readonly("dfpn_shared_reservations", &SolverTelemetry::dfpn_shared_reservations)
        .def_readonly("dfpn_shared_writes", &SolverTelemetry::dfpn_shared_writes)
        .def_readonly("dfpn_shared_hits", &SolverTelemetry::dfpn_shared_hits)
        .def_readonly("dfpn_shared_reads", &SolverTelemetry::dfpn_shared_reads)
        .def_readonly("dfpn_proofs", &SolverTelemetry::dfpn_proofs)
        .def_readonly("dfpn_root_wins", &SolverTelemetry::dfpn_root_wins)
        .def_readonly("exact_proof_hits", &SolverTelemetry::exact_proof_hits)
        .def_readonly("potential_prunes", &SolverTelemetry::potential_prunes)
        .def_readonly("weighted_defense_prunes", &SolverTelemetry::weighted_defense_prunes)
        .def_readonly("incidence_cache_hits", &SolverTelemetry::incidence_cache_hits)
        .def_readonly("three_gap_count_prunes", &SolverTelemetry::three_gap_count_prunes)
        .def_readonly("vcf_transfer_hits", &SolverTelemetry::vcf_transfer_hits)
        .def_readonly("dominance_prunes", &SolverTelemetry::dominance_prunes)
        .def_readonly("component_prunes", &SolverTelemetry::component_prunes)
        .def_readonly("pairing_prunes", &SolverTelemetry::pairing_prunes)
        .def_readonly("exact_pairing_prunes", &SolverTelemetry::exact_pairing_prunes)
        .def_readonly("cut_gift_prunes", &SolverTelemetry::cut_gift_prunes)
        .def_readonly("semantic_cache_hits", &SolverTelemetry::semantic_cache_hits)
        .def_readonly("small_kernel_solves", &SolverTelemetry::small_kernel_solves)
        .def_readonly("rank_three_prunes", &SolverTelemetry::rank_three_prunes)
        .def_readonly("dominated_defenses", &SolverTelemetry::dominated_defenses)
        .def_readonly("short_proof_defenses", &SolverTelemetry::short_proof_defenses)
        .def_readonly("rank_three_gains_pruned", &SolverTelemetry::rank_three_gains_pruned)
        .def_readonly("rank_four_gains_pruned", &SolverTelemetry::rank_four_gains_pruned)
        .def_readonly("rank_five_gains_pruned", &SolverTelemetry::rank_five_gains_pruned)
        .def_readonly("goal_search_nodes", &SolverTelemetry::goal_search_nodes)
        .def_readonly("four_goal_cache_hits", &SolverTelemetry::four_goal_cache_hits)
        .def_readonly("goal_search_holds", &SolverTelemetry::goal_search_holds)
        .def_readonly("goal_component_splits", &SolverTelemetry::goal_component_splits)
        .def_readonly("goal_support_skips", &SolverTelemetry::goal_support_skips)
        .def_readonly("three_goal_cache_hits", &SolverTelemetry::three_goal_cache_hits)
        .def_readonly("opp_fork_prunes", &SolverTelemetry::opp_fork_prunes)
        .def_readonly("def_double_four_prunes", &SolverTelemetry::def_double_four_prunes)
        .def_readonly("def_double_three_prunes", &SolverTelemetry::def_double_three_prunes)
        .def_readonly("es_component_gains_pruned", &SolverTelemetry::es_component_gains_pruned)
        .def_readonly("or_cand_cache_lookups", &SolverTelemetry::or_cand_cache_lookups)
        .def_readonly("or_cand_cache_hits", &SolverTelemetry::or_cand_cache_hits)
        .def_readonly("vct_transfer_hits", &SolverTelemetry::vct_transfer_hits)
        .def_readonly("dead_cell_prunes", &SolverTelemetry::dead_cell_prunes)
        .def_readonly("double_three_axiom_wins", &SolverTelemetry::double_three_axiom_wins)
        .def_readonly("support_probe_calls", &SolverTelemetry::support_probe_calls)
        .def_readonly("support_probe_nodes", &SolverTelemetry::support_probe_nodes)
        .def_readonly("support_probe_us", &SolverTelemetry::support_probe_us)
        .def_readonly("retroactive_support_hits", &SolverTelemetry::retroactive_support_hits)
        .def_readonly("retroactive_replies_pruned", &SolverTelemetry::retroactive_replies_pruned)
        .def_readonly("unilateral_dead_prunes", &SolverTelemetry::unilateral_dead_prunes)
        .def_readonly("root_symmetry_prunes", &SolverTelemetry::root_symmetry_prunes)
        .def_readonly("horizon_free_pairing_prunes", &SolverTelemetry::horizon_free_pairing_prunes)
        .def_readonly("es_horizon_free_prunes", &SolverTelemetry::es_horizon_free_prunes)
        .def_readonly("component_potential_prunes", &SolverTelemetry::component_potential_prunes)
        .def_readonly("component_gains_pruned", &SolverTelemetry::component_gains_pruned)
        .def_readonly("vcf_zone_extensions", &SolverTelemetry::vcf_zone_extensions)
        .def_readonly("parallel_setup_us", &SolverTelemetry::parallel_setup_us)
        .def_readonly("workspace_reuses", &SolverTelemetry::workspace_reuses)
        .def_readonly("workspace_delta_syncs", &SolverTelemetry::workspace_delta_syncs)
        .def_readonly("pruner_skips", &SolverTelemetry::pruner_skips)
        .def_readonly("d4_tt_lookups", &SolverTelemetry::d4_tt_lookups)
        .def_readonly("d4_tt_hits", &SolverTelemetry::d4_tt_hits)
        .def_readonly("exhaustive_plies", &SolverTelemetry::exhaustive_plies);

    py::class_<PythonSolver>(m, "GeniusPastimeSolver", py::module_local())
        .def(py::init<int>(), py::arg("size") = 15)
        .def("set_board", [](PythonSolver& self,
              py::array_t<int, py::array::c_style | py::array::forcecast> input, int player) {
            const int size = self.size();
            if (input.ndim() != 2 || input.shape(0) != size || input.shape(1) != size)
                throw py::value_error("board shape must match the tactical solver size");
            if (player != 1 && player != -1) throw py::value_error("player must be 1 or -1");
            int8_t board[25][25]{};
            const int* data = input.data();
            for (int r = 0; r < size; ++r) {
                for (int c = 0; c < size; ++c) {
                    const int value = data[r * size + c];
                    if (value < -1 || value > 1) throw py::value_error("board cells must be -1, 0 or 1");
                    board[r][c] = int8_t(value);
                }
            }
            PythonSolver::Operation operation(self);
            self.set_board_fast(board, size);
        }, py::arg("py_board"), py::arg("current_player") = 1)
        .def("solve", [](PythonSolver& solver, int player, double ms) {
            PythonSolver::Operation operation(solver);
            py::gil_scoped_release release;
            return solver.solve(player, ms);
        }, py::arg("current_player") = 1, py::arg("limit_ms") = 200.0)
        .def("solve_play", [](PythonSolver& solver, int player, double ms, bool prove_loss) {
            PythonSolver::Operation operation(solver);
            py::gil_scoped_release release;
            return solver.solve_play(player, ms, prove_loss);
        }, py::arg("current_player") = 1, py::arg("limit_ms") = 200.0,
           py::arg("prove_loss") = false)
        .def("solve_bounded", [](PythonSolver& solver, int player, int plies, double ms) {
            PythonSolver::Operation operation(solver);
            py::gil_scoped_release release;
            return solver.solve_bounded(player, plies, ms);
        }, py::arg("current_player"), py::arg("max_plies"), py::arg("limit_ms") = 200.0)
        .def("solve_dfpn", [](PythonSolver& solver, int player, int plies, double ms, int defenses) {
            PythonSolver::Operation operation(solver);
            py::gil_scoped_release release;
            return solver.solve_dfpn(player, plies, ms, defenses);
        }, py::arg("current_player"), py::arg("max_plies"), py::arg("limit_ms") = 200.0,
           py::arg("defense_moves") = -1)
        .def("solve_dfpn_guided", [](PythonSolver& solver, int player, int plies,
                                     double ms, int defenses, int calls, const py::function& guide) {
            PythonSolver::Operation operation(solver);
            py::gil_scoped_release release;
            return solver.solve_dfpn_guided(player, plies, ms, defenses,
                [&](std::span<const int8_t> grid, int side) {
                    py::gil_scoped_acquire acquire;
                    const int size = solver.size();
                    py::array_t<int8_t> input({size, size});
                    std::copy(grid.begin(), grid.end(), input.mutable_data());
                    const auto output = guide(std::move(input), side).cast<py::tuple>();
                    if (output.size() != 2) throw std::invalid_argument("guide must return policy and win probability");
                    return gomoku::ProofGuidance{output[0].cast<std::vector<float>>(), output[1].cast<float>()};
                }, calls);
        }, py::arg("current_player"), py::arg("max_plies"), py::arg("limit_ms"),
           py::arg("defense_moves"), py::arg("evaluations"), py::arg("guide"))
        .def_property("node_budget", [](PythonSolver& self) {
            PythonSolver::Operation operation(self); return self.node_budget;
        }, [](PythonSolver& self, int budget) {
            PythonSolver::Operation operation(self); self.node_budget = budget;
        })
        .def_property("dfpn_tt_capacity", [](PythonSolver& self) {
            PythonSolver::Operation operation(self); return self.dfpn_tt_capacity();
        }, [](PythonSolver& self, int slots) {
            PythonSolver::Operation operation(self); self.set_dfpn_tt_capacity(size_t(slots));
        })
        .def("clear_cache", [](PythonSolver& self) {
            PythonSolver::Operation operation(self); self.clear_cache();
        })
        .def("has_proven_win", [](PythonSolver& self) {
            PythonSolver::Operation operation(self); return self.has_proven_win();
        })
        .def("get_active_proof_dict", [](PythonSolver& self) {
            PythonSolver::Operation operation(self);
            const auto active = self.proof_swaps();
            std::vector<ProofSwap> swaps(active.begin(), active.end());
            return mapped_proof_dict(self.active_proof, self.size(), swaps);
        })
        .def("query_proof_move", [](PythonSolver& self, int move) {
            PythonSolver::Operation operation(self); return self.query_proof_move(move);
        }, py::arg("opp_response_move"))
        .def("reset_proof_tree", [](PythonSolver& self) {
            PythonSolver::Operation operation(self); self.reset_proof_tree();
        })
        .def("node_count", [](PythonSolver& self) {
            PythonSolver::Operation operation(self); return self.telemetry.total_nodes;
        })
        .def("get_telemetry", [](PythonSolver& self) {
            PythonSolver::Operation operation(self); return self.telemetry;
        })
        .def_property_readonly("telemetry", [](PythonSolver& self) {
            PythonSolver::Operation operation(self); return self.telemetry;
        })
        .def("get_threat_list", [](PythonSolver& self, int player, int category) {
            PythonSolver::Operation operation(self); return self.get_threat_list(player, category);
        })
        .def("get_parallel_candidates", [](PythonSolver& self, int player, bool include_sleeping_threes) {
            const auto c = [&] {
                PythonSolver::Operation operation(self);
                py::gil_scoped_release release;
                return self.get_parallel_candidate_threats(player, include_sleeping_threes);
            }();
            const int n = self.size();
            py::dict d;
            d["step1_fives"] = c.step1_fives;
            d["step2_opp_double_fives"] = c.step2_opp_double_fives;
            d["step2_opp_single_five"] = c.step2_opp_single_five;
            d["step2_forced_blocks"] = c.step2_forced_blocks;
            d["step3_my_multi_fours"] = c.step3_my_multi_fours;
            d["step3_my_single_rush_fours"] = c.step3_my_single_rush_fours;
            d["step3_rush_fours"] = c.step3_rush_fours;
            d["step4_opp_multi_fours"] = c.step4_opp_multi_fours;
            d["step4_opp_single_multi_four_cross"] = c.step4_opp_single_multi_four_cross;
            d["step4_opp_live_fours"] = c.step4_opp_live_fours;
            d["step4_opp_rush_fours"] = c.step4_opp_rush_fours;
            d["step4_four_blocks"] = c.step4_four_blocks;
            d["step5_my_multi_threes"] = c.step5_my_multi_threes;
            d["step5_my_single_threes"] = c.step5_my_single_threes;
            d["step5_threes"] = c.step5_threes;
            d["step6_opp_multi_threes"] = c.step6_opp_multi_threes;
            d["step6_opp_single_threes"] = c.step6_opp_single_threes;
            d["step6_three_blocks"] = c.step6_three_blocks;
            d["moves"] = c.candidate_moves;
            d["is_immediate_win"] = c.is_immediate_win;
            d["immediate_win_move"] = c.immediate_win_move;
            d["immediate_win_depth"] = c.immediate_win_depth;
            d["is_immediate_loss"] = c.is_immediate_loss;
            d["immediate_loss_move"] = c.immediate_loss_move;
            d["immediate_loss_depth"] = c.immediate_loss_depth;
            py::array_t<float> planes({11, n, n});
            std::memcpy(planes.mutable_data(), c.feature_planes.data(), 11 * n * n * sizeof(float));
            d["planes"] = std::move(planes);
            py::array_t<float> auxiliary({4, n, n});
            std::memcpy(auxiliary.mutable_data(), c.auxiliary_planes.data(), 4 * n * n * sizeof(float));
            d["auxiliary_planes"] = std::move(auxiliary);
            return d;
        }, py::arg("player") = 1, py::arg("include_sleeping_threes") = false)
        .def("tt_stats", [](PythonSolver& self) {
            PythonSolver::Operation operation(self);
            const auto stats = self.tt_stats();
            py::dict d;
            d["total"] = stats[0];
            d["occupied"] = stats[1];
            d["win"] = stats[2];
            d["none"] = stats[3];
            d["entry_bytes"] = stats[4];
            return d;
        });
}
