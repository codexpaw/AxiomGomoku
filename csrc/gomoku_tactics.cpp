#include "tactics_impl.h"
#include "gomoku_rules.h"

namespace gomoku {
namespace {

TSSResult verify_terminal_gain(const int8_t board[25][25], int size, int player, int move) {
    if (move < 0 || move >= size * size || board[move / size][move % size]) return {};
    std::array<int8_t, MaxCells> packed;
    for (int r = 0; r < size; ++r) std::copy_n(board[r], size, packed.begin() + r * size);
    // WinningContinuation is for the Freestyle solver. The moved-to
    // square must actually win, and an already ended game has no reply.
    RuleBoard rules(size, Rule::Freestyle);
    rules.load(std::span(packed.data(), size * size));
    if (rules.winner() || rules.judge(move, player) != MoveResult::Win) return {};
    auto witness = std::make_shared<ProofNode>();
    witness->my_move = move;
    witness->depth = 1;
    witness->tag = "five";
    return {TSS_WIN, move, 1, {move}, false, std::move(witness)};
}

}  // namespace

void WinningContinuation::clear() {
    for (auto& track : tracks) track = {};
}

void WinningContinuation::remember(const int8_t board[25][25], int size, int player,
                                   const TSSResult& proof) {
    if (size < 5 || size > MaxSize) throw std::invalid_argument("invalid proof board size");
    auto& track = tracks[side(player)];
    if (proof.status != TSS_WIN || !proof.proof || proof.depth != proof.proof->depth ||
        proof.best_move != proof.proof->my_move || proof.best_move < 0 || proof.best_move >= size * size ||
        board[proof.best_move / size][proof.best_move % size]) return;
    track = {.size = size, .move = proof.best_move, .node = proof.proof, .swaps = {}, .after_own_move = {}};
    track.after_own_move.reserve(size * size);
    for (int r = 0; r < size; ++r) track.after_own_move.insert(track.after_own_move.end(), board[r], board[r] + size);
    track.after_own_move[track.move] = int8_t(player);
}

TSSResult WinningContinuation::resume(const int8_t board[25][25], int size, int player) {
    auto& track = tracks[side(player)];
    if (!track.node) return {};
    if (size != track.size) { track = {}; return {}; }
    int defense = -1;
    bool own_present = true;
    for (int m = 0; m < size * size; ++m) {
        const auto now = board[m / size][m % size], prior = track.after_own_move[m];
        if (now == prior) continue;
        if (m == track.move && !now) { own_present = false; continue; }
        if (prior || now != -player || defense >= 0) { track = {}; return {}; }
        defense = m;
    }
    if (!own_present && defense < 0) {
        if (track.node->depth == 1) {
            const int move = track.move;
            track = {};
            return verify_terminal_gain(board, size, player, move);
        }
        return {TSS_WIN, track.move, track.node->depth, {}, false, {}};
    }
    if (!own_present || defense < 0 || track.node->depth < 3) { track = {}; return {}; }

    const auto parent = track.node;
    const int max_depth = parent->depth - 2;
    for (const auto swap : track.swaps) defense = swap_proof_move(defense, swap);
    std::shared_ptr<ProofNode> child;
    auto swaps = track.swaps;
    for (const auto& [reply, proof] : parent->responses)
        if (reply == defense) { child = proof; break; }
    if (!child) for (const auto& alias : parent->aliases) {
        if (alias.move != defense || alias.response_index >= parent->responses.size()) continue;
        const auto& [representative, proof] = parent->responses[alias.response_index];
        child = proof;
        swaps.emplace_back(representative, defense);
        break;
    }
    if (child && child->depth > 0 && child->depth <= max_depth) {
        const int move = proof_move_on_board(child->my_move, swaps);
        if (child->depth == 1) {
            if (auto terminal = verify_terminal_gain(board, size, player, move);
                terminal.status == TSS_WIN) {
                track = {};
                return terminal;
            }
        } else if (move >= 0 && move < size * size && !board[move / size][move % size]) {
            track.move = move;
            track.node = std::move(child);
            track.swaps = std::move(swaps);
            for (int r = 0; r < size; ++r) std::copy_n(board[r], size, track.after_own_move.begin() + r * size);
            track.after_own_move[move] = int8_t(player);
            return {TSS_WIN, move, track.node->depth, {}, false, {}};
        }
    }
    // A compressed certificate can omit replies to an immediate five or
    // fork. Recheck the actual board rather than trusting a representative.
    GeniusPastimeSolver geometry(size);
    geometry.set_board_fast(board, size);
    const auto proof = geometry.shallow_win(player, max_depth);
    track = {};
    remember(board, size, player, proof);
    return proof;
}

GeniusPastimeSolver::GeniusPastimeSolver(int size) {
    if (size < 5 || size > MaxSize) throw std::invalid_argument("tactical board size must be in [5, 25]");
    impl = std::make_unique<Impl>(size, telemetry);
    const int8_t empty[25][25]{};
    impl->load(empty);
}

GeniusPastimeSolver::~GeniusPastimeSolver() = default;

int GeniusPastimeSolver::size() const { return impl->size; }

void GeniusPastimeSolver::set_board_fast(const int8_t input[25][25], int size) {
    if (size != impl->size) throw std::invalid_argument("unexpected tactical board size");
    impl->load_neighbor(input);
    reset_proof_tree();
}

size_t GeniusPastimeSolver::dfpn_tt_capacity() const { return impl->dfpn_slot_mask + 1; }

void GeniusPastimeSolver::set_dfpn_tt_capacity(size_t slots) {
    if (slots < DfpnMinEntries || slots > DfpnMaxEntries || !std::has_single_bit(slots))
        throw std::invalid_argument("DFPN TT capacity must be a power of two in [4096, 524288] slots");
    if (slots == dfpn_tt_capacity()) return;
    std::vector<DfpnEntry>().swap(impl->dfpn_table);
    std::vector<uint64_t>().swap(impl->dfpn_identities);
    impl->dfpn_slot_mask = slots - 1;
}

void GeniusPastimeSolver::clear_cache() {
    impl->table.clear();
    impl->exact.clear();
    impl->dfpn_table.clear();
    impl->dfpn_identities.clear();
    if (impl->cold_root) *impl->cold_root = {};
    impl->dfpn_window_scratch = {};
    impl->has_lemmas = false;
    impl->vcf_disproof_bank.clear();
    impl->has_vcf_disproofs = false;
    impl->vct_disproof_bank.clear();
    impl->has_vct_disproofs = false;
    impl->shared_vct_disproofs = nullptr;
    impl->has_semantic_cache = false;
    impl->three_goal_memo.clear();
    impl->four_goal_memo.clear();
}

std::vector<uint64_t> GeniusPastimeSolver::tt_stats() const {
    uint64_t used = 0, wins = 0;
    for (const auto& entry : impl->table) {
        if (!entry.valid) continue;
        ++used;
        wins += entry.winning_move >= 0;
    }
    return {TableSize, used, wins, used - wins, sizeof(Memo)};
}

void GeniusPastimeSolver::reset_proof_tree() {
    active_proof.reset();
    active_proof_swaps.clear();
    active_proof_visited.clear();
}

int GeniusPastimeSolver::query_proof_move(int response) {
    if (!active_proof || active_proof->depth <= 1) { reset_proof_tree(); return -1; }
    const int prior=proof_move_on_board(active_proof->my_move,active_proof_swaps);
    active_proof_visited.push_back(prior);
    if (response<0 || response>=impl->cells || !impl->legal.has(response) ||
        std::find(active_proof_visited.begin(),active_proof_visited.end(),response)!=active_proof_visited.end()) {
        reset_proof_tree();
        return -1;
    }
    active_proof_visited.push_back(response);
    for (const auto swap : active_proof_swaps) response = swap_proof_move(response, swap);
    for (const auto& [move, child] : active_proof->responses) {
        if (move == response) {
            auto next = child;
            active_proof = std::move(next);
            return proof_move_on_board(active_proof->my_move, active_proof_swaps);
        }
    }
    for (const auto& alias : active_proof->aliases) {
        if (alias.move == response && alias.response_index < active_proof->responses.size()) {
            const auto& [representative, child] = active_proof->responses[alias.response_index];
            active_proof_swaps.emplace_back(representative, response);
            auto next = child;
            active_proof = std::move(next);
            return proof_move_on_board(active_proof->my_move, active_proof_swaps);
        }
    }
    if (active_proof->default_killer_move>=0 && active_proof->default_killer_move!=response) {
        const int gain=proof_move_on_board(active_proof->default_killer_move,active_proof_swaps);
        if (gain>=0 && gain<impl->cells && impl->legal.has(gain) &&
            std::find(active_proof_visited.begin(),active_proof_visited.end(),gain)==active_proof_visited.end()) {
            active_proof=Impl::make_proof(active_proof->default_killer_move,1,"five");
            return gain;
        }
    }
    reset_proof_tree();
    return -1;
}

TSSResult GeniusPastimeSolver::solve(int player, double limit_ms) {
    const int p = side(player);
    const int opp = 1 - p;
    if (!std::isfinite(limit_ms) || limit_ms < 0 || limit_ms > 3600000)
        throw std::invalid_argument("invalid tactical time budget");
    if (node_budget < 1) throw std::invalid_argument("tactical node budget must be positive");
    telemetry = {};
    reset_proof_tree();
    auto& b = *impl;
    if (b.completed[p] && b.completed[opp]) return {};
    if (b.completed[p]) return {TSS_WIN, -1, 0, {}, false, {}};
    if (b.completed[opp]) return {TSS_LOSS, -1, 0, {}, true, {}};

    const int five = b.moves[p][2].first();
    if (five >= 0) {
        active_proof = Impl::make_proof(five, 1, "five");
        return {TSS_WIN, five, 1, {five}, false, active_proof};
    }
    const auto opposing_fives = b.moves[opp][2];
    const int forced = opposing_fives.first();
    if (opposing_fives.multiple()) {
        auto reply = opposing_fives;
        reply.clear(forced);
        return {TSS_LOSS, forced, 2, {forced, reply.first()}, true, {}};
    }
    const int legal_count = b.legal.count();
    if (legal_count == 0) return {};

    const bool sharp = forced >= 0 || !b.moves[p][1].empty() || !b.moves[p][0].empty() ||
                       !b.moves[opp][1].empty() || !b.moves[opp][0].empty();

    if (b.table.empty()) b.table.resize(TableSize);
    const auto now = Clock::now();
    const auto duration = std::chrono::microseconds(int64_t(limit_ms * 1000));
    b.hard_deadline = now + duration;
    const bool reuse = dfpn_adaptive_config() && duration >= Impl::MinAdaptiveSearchTime;
    auto solved = [&](bool fresh = true) {
        if (reuse && fresh && Clock::now() + std::chrono::microseconds(250) < b.hard_deadline)
            b.remember_root_certificate(p, legal_count, active_proof);
        return TSSResult{TSS_WIN, active_proof->my_move, active_proof->depth,
                         Impl::principal(active_proof), false, active_proof};
    };
    if (reuse && (active_proof = b.find_root_certificate(p, legal_count, legal_count))) {
        ++telemetry.dfpn_symmetric_proofs;
        return solved(false);
    }
    b.total_node_budget = uint64_t(node_budget);
    b.lemma_attempts_remaining = 64;

    // Reuse entries across compatible phases, never across solve calls.
    b.next_dfpn_epoch();
    auto allocate_adaptive = [&](double node_share, double rem_time_share, double reserve_total_share) -> bool {
        const auto cur = Clock::now();
        const auto reserve_dl = b.hard_deadline - std::chrono::duration_cast<Clock::duration>(duration * reserve_total_share);
        if (cur >= reserve_dl || telemetry.total_nodes >= b.total_node_budget) return false;
        const auto available = reserve_dl - cur;
        const uint64_t rem = (telemetry.total_nodes < b.total_node_budget)
            ? (b.total_node_budget - telemetry.total_nodes) : 0;
        const uint64_t slice = std::max<uint64_t>(512, uint64_t(rem * node_share));
        b.phase_node_limit = std::min(b.total_node_budget, telemetry.total_nodes + slice);
        b.deadline = std::min(reserve_dl, cur + std::chrono::duration_cast<Clock::duration>(available * rem_time_share));
        b.stopped = false;
        return true;
    };

    // -------------------------------------------------------------------------
    // Phase 1: Ultra-Fast VCF (adaptive slice; unused time rolls forward)
    // -------------------------------------------------------------------------
    const bool opp_has_fork = b.forks(opp, b.moves[opp][1]).first_fork >= 0;
    const bool attacker_initiative = forced < 0 && !opp_has_fork &&
                                     (!b.moves[p][1].empty() || !b.moves[p][0].empty());

    const double vcf_time_share = limit_ms <= 30.0 ? 0.19 : 0.14;
    if (sharp && allocate_adaptive(0.15, vcf_time_share, 0.25)) {
        b.root_cap = legal_count;
        active_proof = b.attack(p, b.root_cap, AttackMode::Vcf, true);
        if (active_proof) {
            if (Clock::now() < b.hard_deadline) b.remember_lemma(active_proof, p);
            return solved();
        }
    }

    int completed_shallow_vct = 0;
    if (sharp && forced < 0 && !opp_has_fork && allocate_adaptive(0.08, 0.10, 0.25)) {
        for (const int depth : {5, 9}) {
            b.root_cap = std::min(depth, legal_count);
            active_proof = b.attack(p, b.root_cap, AttackMode::Vct);
            if (active_proof)
                return solved();
            if (b.stopped) break;
            completed_shallow_vct = b.root_cap;
            if (b.root_cap == legal_count) break;
        }
    }

    auto run_loss_probe = [&]() -> std::optional<TSSResult> {
        if (!sharp || !allocate_adaptive(0.15, 0.22, 0.25)) return std::nullopt;
        if (forced >= 0) {
            Impl::ScopedMove block(b, forced, p);
            if (auto loss = b.run_dfpn(opp, b.legal.count(), AttackMode::Vct)) {
                auto path = Impl::principal(loss);
                path.insert(path.begin(), forced);
                return TSSResult{TSS_LOSS, forced, 1 + loss->depth, std::move(path), true, {}};
            }
        } else if (!b.moves[opp][1].empty() || !b.moves[opp][0].empty()) {
            // Step 2a: Null-move opponent VCT proof
            if (auto opp_null_win = b.run_dfpn(opp, b.legal.count(), AttackMode::Vct)) {
                Moves defense_zone = b.legal;
                Moves priority;
                Proof zone_proof;
                const auto opp_forks = b.forks(opp, b.moves[opp][1]);
                if (opp_forks.first_fork >= 0) {
                    defense_zone = opp_forks.proof_responses;
                    defense_zone.add(b.moves[p][1]);
                    defense_zone.intersect(b.legal);
                } else {
                    zone_proof = b.certified_vct_zone(opp_null_win,opp,legal_count,defense_zone);
                    if (zone_proof) ++telemetry.vct_transfer_hits;
                    else b.vct_footprint(opp_null_win, opp, priority);
                }

                bool all_lost = true;
                int best_resist_move = -1;
                int max_loss_depth = -1;
                std::vector<int> best_loss_path;
                auto omitted = b.legal;
                omitted.remove(defense_zone);
                if (const int reply = omitted.first(); reply >= 0) {
                    best_resist_move = reply;
                    if (zone_proof) {
                        max_loss_depth = zone_proof->depth;
                        best_loss_path = Impl::principal(zone_proof);
                        best_loss_path.insert(best_loss_path.begin(),reply);
                    } else {
                        Impl::ScopedMove block(b, reply, p);
                        const int fork = b.forks(opp, b.moves[opp][1]).first_fork;
                        if (fork < 0) return std::nullopt;
                        const auto [one,two] = b.endpoints(opp,fork);
                        max_loss_depth=3;
                        best_loss_path={reply,fork,one,two};
                    }
                }
                auto reply_order = b.ordered(defense_zone, p, true);
                if (!priority.empty())
                    std::stable_partition(reply_order.begin(), reply_order.end(),
                                          [&](int m) { return priority.has(m); });
                for (int r : reply_order) {
                    if (b.stopped || Clock::now() >= b.deadline || telemetry.total_nodes >= b.phase_node_limit) {
                        all_lost = false;
                        break;
                    }
                    Impl::ScopedMove block(b, r, p);
                    auto refutation = b.replay_vct(opp_null_win, opp, b.legal.count());
                    if (!refutation && !b.stopped) {
                        b.root_cap = 9;
                        refutation = b.attack(opp, b.root_cap, AttackMode::Full);
                    }
                    if (!refutation && !b.stopped)
                        refutation = b.run_dfpn(opp, b.legal.count(), AttackMode::Vct, /*def_budget=*/0, /*bump_epoch=*/false);
                    if (!refutation) {
                        all_lost = false;
                        break;
                    }
                    if (refutation->depth > max_loss_depth) {
                        max_loss_depth = refutation->depth;
                        best_resist_move = r;
                        best_loss_path = Impl::principal(refutation);
                        best_loss_path.insert(best_loss_path.begin(), r);
                    }
                }
                if (all_lost && best_resist_move >= 0) {
                    return TSSResult{TSS_LOSS, best_resist_move, 1 + max_loss_depth,
                                     std::move(best_loss_path), true, {}};
                }
            }
        }
        return std::nullopt;
    };

    // Under forced defense or opposing fork, probe loss immediately; otherwise test attacker VCT first.
    bool loss_probed = false;
    if (!attacker_initiative) {
        loss_probed = true;
        if (auto loss = run_loss_probe()) return *loss;
    }

    // -------------------------------------------------------------------------
    // Iterative direct proofs often reach forcing lines before df-pn can
    // resolve its wider frontier. Reserve time for defensive and full passes.
    // -------------------------------------------------------------------------
    if (sharp) {
        struct Pass {
            AttackMode mode;
            int depth;
            int defense_moves;  // -1 for direct search
            double rem_time_share;
            double reserve_share;
        };
        const Pass passes[]{
            {AttackMode::Vct, 5, -1, 0.08, 0.25},
            {AttackMode::Vct, 9, -1, 0.10, 0.25},
            {AttackMode::Vct, 15, -1, 0.16, 0.25},
            {AttackMode::Vct, 21, -1, 0.18, 0.25},
            {AttackMode::Vct, 29, -1, 0.18, 0.25},
            {AttackMode::Vct, legal_count, 1, 0.42, 0.25},
            {AttackMode::Hidden, 9, -1, 0.14, 0.25},
            {AttackMode::Hidden, 15, -1, 0.18, 0.25},
            {AttackMode::Hidden, 25, -1, 0.24, 0.25},
            {AttackMode::Hidden, 39, -1, 0.30, 0.25},
            {AttackMode::Hidden, legal_count, UnlimitedDefense, 1.00, 0.25},
        };
        const bool short_budget = limit_ms <= 120.0;
        bool vct_direct_timed_out = false;
        bool hidden_direct_timed_out = false;
        for (const auto& pass : passes) {
            if (!loss_probed && pass.mode == AttackMode::Hidden) {
                loss_probed = true;
                if (auto loss = run_loss_probe()) return *loss;
            }
            if (pass.mode == AttackMode::Vct && pass.depth <= completed_shallow_vct) continue;
            if (pass.defense_moves < 0) {
                if (pass.mode == AttackMode::Vct && (vct_direct_timed_out || (short_budget && (pass.depth == 15 || pass.depth == 29)))) continue;
                if (pass.mode == AttackMode::Hidden && (hidden_direct_timed_out || (short_budget && (pass.depth == 15 || pass.depth == 39)))) continue;
            }
            if (opp_has_fork && pass.defense_moves < 0 &&
                ((pass.mode == AttackMode::Vct && pass.depth > 9) ||
                 (pass.mode == AttackMode::Hidden && pass.depth < 25))) continue;
            if (!allocate_adaptive(pass.mode == AttackMode::Vct ? 0.60 : 0.75,
                                   pass.rem_time_share, pass.reserve_share)) continue;
            b.root_cap = std::min(pass.depth, legal_count);
            active_proof = pass.defense_moves < 0 ? b.attack(
                p, b.root_cap, pass.mode, false, nullptr, nullptr, pass.mode == AttackMode::Hidden && pass.depth >= 25)
                                                : b.run_dfpn(p, b.root_cap, pass.mode, pass.defense_moves);
            if (pass.defense_moves < 0 && b.stopped) {
                if (pass.mode == AttackMode::Vct) vct_direct_timed_out = true;
                else if (pass.mode == AttackMode::Hidden) hidden_direct_timed_out = true;
            }
            if (active_proof) {
                telemetry.dfpn_root_wins += pass.defense_moves >= 0;
                return solved();
            }
        }
    }

    // -------------------------------------------------------------------------
    // Phase 5: shallow Full probes, followed by a full-board-horizon DFPN.
    // -------------------------------------------------------------------------
    if (Clock::now() < b.hard_deadline && telemetry.total_nodes < b.total_node_budget) {
        b.phase_node_limit = b.total_node_budget;
        b.deadline = b.hard_deadline;
        {
            Impl::ScopedGoalIndex goal_index(b);
            for (const int depth : {5, 7}) {
                if (Clock::now() >= b.deadline || telemetry.total_nodes >= b.total_node_budget) {
                    b.stopped = true;
                    break;
                }
                b.stopped = false;
                b.root_cap = std::min(depth, legal_count);
                active_proof = b.attack(p, b.root_cap, AttackMode::Full);
                if (active_proof || b.stopped) break;
                telemetry.exhaustive_plies = b.root_cap;
                if (b.root_cap == legal_count) break;
            }
        }
        if (!active_proof && !b.stopped && telemetry.exhaustive_plies < legal_count) {
            const auto rem_time = b.hard_deadline - Clock::now();
            const uint64_t rem_nodes = telemetry.total_nodes < b.total_node_budget
                ? b.total_node_budget - telemetry.total_nodes : 0;
            if (rem_time >= std::chrono::milliseconds(5) && rem_nodes >= 2048) {
                // Preserve the established tactical search in a short tail.
                // Full-play starts with its own budget and can adapt earlier.
                const bool allow_adaptive = rem_time >= Impl::MinAdaptiveTailTime;
                b.deadline = b.hard_deadline - b.certificate_budget(rem_time, allow_adaptive);
                const uint64_t cert_nodes = std::min<uint64_t>(1024, rem_nodes / 16);
                b.phase_node_limit = b.total_node_budget - cert_nodes;
                b.root_cap = legal_count;
                b.full_probe_time = rem_time / 16;
                b.full_probe_nodes = std::min<uint64_t>(4096, rem_nodes / 16);
                b.full_probe_tried.fill(0);
                b.lemma_attempts_remaining = 0;
                b.next_dfpn_epoch();
                b.delta_full_play = true;
                if (!b.active_two_valid) b.build_two();
                struct ClearDelta { Impl& b; ~ClearDelta() {
                    b.delta_full_play = false;
                    for (auto& x : b.three_delta) x.reset();
                } } clear_delta{b};
                Impl::ProofLedger ledger;
                struct ClearLedger { Impl& b; ~ClearLedger() { b.ledger = nullptr; } } clear{b};
                b.ledger = &ledger;
                bool root_disproved = false;
                active_proof = b.run_full_dfpn_parallel(p, legal_count, dfpn_worker_count(),
                                                        &root_disproved, allow_adaptive);
                if (active_proof) ++telemetry.dfpn_root_wins;
                else if (root_disproved && !telemetry.extract_misses) {
                    telemetry.exhaustive_plies = legal_count;
                    b.stopped = false;
                } else b.stopped = true;
            } else {
                Impl::ScopedGoalIndex goal_index(b);
                for (int depth = 9;; depth += 2) {
                    if (Clock::now() >= b.deadline || telemetry.total_nodes >= b.total_node_budget) {
                        b.stopped = true;
                        break;
                    }
                    b.stopped = false;
                    b.root_cap = std::min(depth, legal_count);
                    active_proof = b.attack(p, b.root_cap, AttackMode::Full);
                    if (active_proof || b.stopped) break;
                    telemetry.exhaustive_plies = b.root_cap;
                    if (b.root_cap == legal_count) break;
                }
            }
        }
    } else {
        b.stopped = true;
    }

    if (active_proof) {
        return solved();
    }
    return {b.stopped ? TSS_TIMEOUT : TSS_NONE, forced, 0, {}, false, {}};
}

TSSResult GeniusPastimeSolver::solve_play(int player, double limit_ms) {
    return solve_play(player, limit_ms, false);
}

TSSResult GeniusPastimeSolver::solve_play(int player, double limit_ms, bool prove_loss) {
    const int p = side(player);
    const int opp = 1 - p;
    if (!std::isfinite(limit_ms) || limit_ms < 0 || limit_ms > 3600000)
        throw std::invalid_argument("invalid tactical time budget");
    if (node_budget < 1) throw std::invalid_argument("tactical node budget must be positive");
    telemetry = {};
    reset_proof_tree();
    auto& b = *impl;
    if (b.completed[p] && b.completed[opp]) return {};
    if (b.completed[p]) return {TSS_WIN, -1, 0, {}, false, {}};
    if (b.completed[opp]) return {TSS_LOSS, -1, 0, {}, true, {}};

    const int five = b.moves[p][2].first();
    if (five >= 0) {
        active_proof = Impl::make_proof(five, 1, "five");
        return {TSS_WIN, five, 1, {five}, false, active_proof};
    }
    const auto opposing_fives = b.moves[opp][2];
    const int forced = opposing_fives.first();
    if (opposing_fives.multiple()) {
        auto reply = opposing_fives;
        reply.clear(forced);
        return {TSS_LOSS, forced, 2, {forced, reply.first()}, true, {}};
    }
    const int legal_count = b.legal.count();
    if (legal_count == 0)
        return {prove_loss ? TSS_DRAW : TSS_NONE, -1, 0, {}, false, {}};
    // At most two empty cells means this side has at most one move.
    // Immediate wins and opposing dual fives were handled above.
    if (legal_count <= 2) {
        telemetry.exhaustive_plies = legal_count;
        // The legal blocker (if any) prevents the other side's only
        // possible win. Both sides have at most one move left.
        return {prove_loss ? TSS_DRAW : TSS_NONE,
                prove_loss && forced < 0 ? b.legal.first() : forced, 0, {}, false, {}};
    }
    if (prove_loss && b.live_windows[p] == 0 && b.live_windows[opp] == 0) {
        telemetry.exhaustive_plies = legal_count;
        return {TSS_DRAW, b.legal.first(), 0, {}, false, {}};
    }

    const auto now = Clock::now();
    const auto duration = std::chrono::microseconds(int64_t(limit_ms * 1000));
    b.hard_deadline = now + duration;
    const bool reuse = dfpn_adaptive_config() && duration >= Impl::MinAdaptiveSearchTime;
    auto solved = [&](bool fresh = true) {
        if (reuse && fresh && Clock::now() + std::chrono::microseconds(250) < b.hard_deadline)
            b.remember_root_certificate(p, legal_count, active_proof);
        return TSSResult{TSS_WIN, active_proof->my_move, active_proof->depth,
                         Impl::principal(active_proof), false, active_proof};
    };
    if (reuse && (active_proof = b.find_root_certificate(p, legal_count, legal_count))) {
        ++telemetry.dfpn_symmetric_proofs;
        return solved(false);
    }
    if (prove_loss) {
        const auto global_deadline = b.hard_deadline;
        const uint64_t global_nodes = uint64_t(node_budget);
        b.total_node_budget = global_nodes;
        b.lemma_attempts_remaining = 0;
        b.delta_full_play = true;
        if (!b.active_two_valid) b.build_two();
        Impl::ProofLedger ledger;
        auto* const previous_ledger = b.ledger;
        b.ledger = &ledger;
        struct RestorePlayState {
            Impl& b;
            Impl::ProofLedger* ledger;
            Clock::time_point deadline;
            uint64_t nodes;
            ~RestorePlayState() {
                b.ledger = ledger;
                b.hard_deadline = b.deadline = deadline;
                b.total_node_budget = b.phase_node_limit = nodes;
                b.delta_full_play = false;
                for (auto& x : b.three_delta) x.reset();
            }
        } restore{b, previous_ledger, global_deadline, global_nodes};

        auto run = [&](int attacker, Clock::time_point cutoff, uint64_t cap,
                       bool root, bool& disproved) -> Proof {
            disproved = false;
            const auto started = Clock::now();
            if (started >= cutoff || telemetry.total_nodes >= cap) return {};
            const auto slice = cutoff - started;
            const auto available = cap - telemetry.total_nodes;
            const auto cert_nodes = std::min<uint64_t>(1024, available / 16);
            b.hard_deadline = cutoff;
            b.deadline = cutoff - b.certificate_budget(slice);
            b.total_node_budget = cap;
            b.phase_node_limit = cap - cert_nodes;
            b.root_cap = b.legal.count();
            b.full_probe_time = slice / 16;
            b.full_probe_nodes = std::min<uint64_t>(4096, available / 16);
            b.full_probe_tried.fill(0);
            b.dfpn_urgent = false;
            b.next_dfpn_epoch();
            const auto prior_misses = telemetry.extract_misses;
            auto proof = root ? b.run_full_dfpn_parallel(attacker, b.root_cap,
                                                          dfpn_worker_count(), &disproved)
                              : b.run_dfpn(attacker, b.root_cap, AttackMode::Full, 0,
                                           false, &disproved);
            disproved &= !proof && telemetry.extract_misses == prior_misses;
            b.hard_deadline = global_deadline;
            b.total_node_budget = global_nodes;
            return proof;
        };

        // Keep a real reserve for the opposite question. The reserve is part
        // of, not additional to, the caller's single absolute budget.
        bool no_win = b.live_windows[p] == 0;
        if (!no_win) {
            const uint64_t root_cap = std::max<uint64_t>(1, global_nodes - global_nodes/3);
            active_proof = run(p, now + duration - duration/3, root_cap, true, no_win);
            if (active_proof) {
                ++telemetry.dfpn_root_wins;
                return solved();
            }
        }

        // With one immediate threat, every move but its blocker loses on
        // the next ply. Otherwise keep EVERY legal move, including quiet ones.
        auto replies = b.legal;
        if (forced >= 0) {
            replies = {};
            replies.set(forced);
        } else {
            replies = b.distinct_attacks(replies); // Full-board D4 orbit representatives only.
        }
        auto undecided = b.ordered(replies, p, true);
        int best_resist_move = -1, best_loss_depth = -1;
        std::vector<int> best_loss_path;
        auto exhausted = [&] {
            return Clock::now() >= global_deadline || telemetry.total_nodes >= global_nodes;
        };
        // A fair first sweep prevents one hard defense from starving easy
        // refutations or a quick draw witness. Unresolved defenses get a
        // second sweep with the remaining allowance, never false losses.
        for (int pass = 0; pass < 2 && !undecided.empty() && !exhausted(); ++pass) {
            std::vector<int> retry;
            retry.reserve(undecided.size());
            for (size_t i = 0; i < undecided.size(); ++i) {
                if (exhausted()) {
                    retry.insert(retry.end(), undecided.begin()+i, undecided.end());
                    break;
                }
                const int move = undecided[i];
                bool opponent_no_win = false;
                Proof loss;
                {
                    Impl::ScopedMove play(b, move, p);
                    if (const int reply = b.moves[opp][2].first(); reply >= 0)
                        loss = Impl::make_proof(reply, 1, "five");
                    else if (b.legal.count() <= 2 || b.live_windows[opp] == 0)
                        opponent_no_win = true;
                    else {
                        const auto cur = Clock::now();
                        const auto divisor = int64_t(pass ? undecided.size()-i : 2*(undecided.size()-i));
                        const auto volume = std::max<uint64_t>(1, (global_nodes-telemetry.total_nodes)/divisor);
                        const auto cutoff = std::min(global_deadline, cur + (global_deadline-cur)/divisor);
                        loss = run(opp, cutoff, telemetry.total_nodes + volume, false, opponent_no_win);
                    }
                }
                if (opponent_no_win) {
                    // A single move that denies the opponent any win gives a
                    // non-loss, not necessarily a draw. To report a draw we
                    // must also deny our own forced win from the actual root.
                    if (!no_win && !exhausted()) {
                        active_proof = run(p, global_deadline, global_nodes, true, no_win);
                        if (active_proof) {
                            ++telemetry.dfpn_root_wins;
                            return solved();
                        }
                    }
                    if (!no_win) return {TSS_TIMEOUT, move, 0, {}, false, {}};
                    telemetry.exhaustive_plies = legal_count;
                    return {TSS_DRAW, move, 0, {}, false, {}};
                }
                if (!loss) {
                    retry.push_back(move);
                    continue;
                }
                if (loss->depth > best_loss_depth) {
                    best_loss_depth = loss->depth;
                    best_resist_move = move;
                    best_loss_path = Impl::principal(loss);
                    best_loss_path.insert(best_loss_path.begin(), move);
                }
            }
            undecided = std::move(retry);
        }
        if (undecided.empty() && best_resist_move >= 0) {
            telemetry.exhaustive_plies = legal_count;
            return {TSS_LOSS, best_resist_move, 1 + best_loss_depth,
                    std::move(best_loss_path), true, {}};
        }
        if (no_win) telemetry.exhaustive_plies = legal_count;
        return {TSS_TIMEOUT, forced, 0, {}, false, {}};
    }

    // One clock for every search node. Leave a small tail only to validate
    // and materialize the already found certificate, never for another search phase.
    b.deadline = b.hard_deadline -
        b.certificate_budget(duration);
    b.total_node_budget = uint64_t(node_budget);
    // Reserve time and nodes inside the caller's cap for producing a complete witness.
    const auto certificate_nodes = std::min<uint64_t>(1024, b.total_node_budget/16);
    b.phase_node_limit = b.total_node_budget-certificate_nodes;
    b.root_cap = legal_count;
    b.full_probe_time=duration/16;
    b.full_probe_nodes=std::min<uint64_t>(4096,b.total_node_budget/16);
    b.full_probe_tried.fill(0);
    b.lemma_attempts_remaining = 0;
    b.next_dfpn_epoch();
    b.delta_full_play=true;
    if(!b.active_two_valid)b.build_two();
    struct ClearDelta { Impl& b; ~ClearDelta() {
        b.delta_full_play=false;

        for (auto& x:b.three_delta) x.reset();
    } } clear_delta{b};
    Impl::ProofLedger ledger;
    struct ClearLedger { Impl& b; ~ClearLedger(){ b.ledger = nullptr; } } clear{b};
    b.ledger = &ledger;
    bool root_disproved = false;
    if (Clock::now() < b.deadline)
        active_proof = b.run_full_dfpn_parallel(p, legal_count, dfpn_worker_count(), &root_disproved);
    if(active_proof) {
        ++telemetry.dfpn_root_wins;
        return solved();
    }
    if (root_disproved && !telemetry.extract_misses) {
        telemetry.exhaustive_plies = legal_count;
        return {TSS_NONE, forced, 0, {}, false, {}};
    }
    // A missing witness, resource cutoff, or table loss is not a proved defeat.
    return {TSS_TIMEOUT, forced, 0, {}, false, {}};
}

TSSResult GeniusPastimeSolver::solve_bounded(int player, int max_plies, double limit_ms) {
    const int p = side(player);
    if (max_plies < 0 || max_plies > MaxCells)
        throw std::invalid_argument("tactical depth must be in [0, 625]");
    if (!std::isfinite(limit_ms) || limit_ms < 0 || limit_ms > 3600000)
        throw std::invalid_argument("invalid tactical time budget");
    if (node_budget < 1) throw std::invalid_argument("tactical node budget must be positive");
    telemetry = {};
    reset_proof_tree();
    auto& b = *impl;
    if (b.completed[p] && b.completed[1 - p]) return {};
    if (b.completed[p]) return {TSS_WIN, -1, 0, {}, false, {}};
    if (b.completed[1 - p]) return {TSS_LOSS, -1, 0, {}, true, {}};
    const int free = b.legal.count();
    b.root_cap = std::min(max_plies, free);
    if (b.root_cap == 0) return {};
    if (dfpn_adaptive_config() && limit_ms >= 9 &&
        (active_proof = b.find_root_certificate(p, b.root_cap, free))) {
        ++telemetry.dfpn_symmetric_proofs;
        return {TSS_WIN, active_proof->my_move, active_proof->depth,
                Impl::principal(active_proof), false, active_proof};
    }
    if (b.table.empty()) b.table.resize(TableSize);
    b.deadline = Clock::now() + std::chrono::microseconds(int64_t(limit_ms * 1000));
    b.hard_deadline = b.deadline;
    b.total_node_budget = uint64_t(node_budget);
    b.phase_node_limit = b.total_node_budget;
    b.stopped = false;
    Impl::ScopedGoalIndex goal_index(b);
    active_proof = b.attack(p, b.root_cap, AttackMode::Full);
    if (active_proof)
        return {TSS_WIN, active_proof->my_move, active_proof->depth, Impl::principal(active_proof), false, active_proof};
    if (b.stopped) return {TSS_TIMEOUT, -1, 0, {}, false, {}};
    telemetry.exhaustive_plies = b.root_cap;
    return {};
}

TSSResult GeniusPastimeSolver::solve_dfpn(int player, int max_plies, double limit_ms, int defense_moves) {
    const int p = side(player);
    if (max_plies < 1 || max_plies > 63 || defense_moves < -1 || defense_moves >= UnlimitedDefense)
        throw std::invalid_argument("invalid df-pn depth or defense budget");
    if (!std::isfinite(limit_ms) || limit_ms < 0 || limit_ms > 3600000 || node_budget < 1)
        throw std::invalid_argument("invalid tactical search budget");
    telemetry = {};
    reset_proof_tree();
    auto& b = *impl;
    if (b.completed[p] && b.completed[1 - p]) return {};
    if (b.completed[p]) return {TSS_WIN, -1, 0, {}, false, {}};
    if (b.completed[1 - p]) return {TSS_LOSS, -1, 0, {}, true, {}};
    if (b.legal.empty()) return {};
    if (b.table.empty()) b.table.resize(TableSize);
    b.root_cap = std::min(max_plies, b.legal.count());
    b.hard_deadline = b.deadline = Clock::now() + std::chrono::microseconds(int64_t(limit_ms * 1000));
    b.total_node_budget = b.phase_node_limit = uint64_t(node_budget);
    b.lemma_attempts_remaining = 64;
    b.next_dfpn_epoch();
    // An unconstrained request must not inherit Hidden's hard exclusions
    // of quiet attacks. Explicit nonnegative budgets remain selective.
    const bool full = defense_moves == -1;
    bool root_disproved = false;
    active_proof = b.run_dfpn(p, b.root_cap, full ? AttackMode::Full : AttackMode::Hidden,
                             full ? 0 : defense_moves, false, &root_disproved);
    if (!active_proof && root_disproved && !telemetry.extract_misses) {
        telemetry.exhaustive_plies = b.root_cap;
        return {TSS_NONE, -1, 0, {}, false, {}};
    }
    if (active_proof) {
        telemetry.dfpn_root_wins = 1;
    } else if (full && Clock::now() < b.hard_deadline &&
               telemetry.total_nodes < b.total_node_budget) {
        // Full df-pn may stop without a materialized witness. Recheck with
        // the direct bounded solver if there is budget left, within the
        // original deadline and node budget (not a new search allowance).
        b.stopped = false;
        b.deadline = b.hard_deadline;
        b.phase_node_limit = b.total_node_budget;
        Impl::ScopedGoalIndex goal_index(b);
        active_proof = b.attack(p, b.root_cap, AttackMode::Full);
        if (!active_proof && !b.stopped) {
            telemetry.exhaustive_plies = b.root_cap;
            return {};
        }
    }
    if (!active_proof)
        return {b.stopped || telemetry.extract_misses != 0 || Clock::now() >= b.deadline
                    ? TSS_TIMEOUT
                    : (full ? TSS_TIMEOUT : TSS_NONE_TIMEOUT),
                -1, 0, {}, false, {}};
    return {TSS_WIN, active_proof->my_move, active_proof->depth, Impl::principal(active_proof), false, active_proof};
}

TSSResult GeniusPastimeSolver::solve_dfpn_guided(
        int player, int max_plies, double limit_ms, int defense_moves, ProofGuide guide, int evaluations) {
    if (!guide || evaluations < 1 || evaluations > 32 || impl->proof_guide)
        throw std::invalid_argument("invalid or recursive proof guidance");
    struct Reset {
        Impl& board;
        ~Reset() { board.proof_guide = {}; board.guide_evaluations = 0; }
    } reset{*impl};
    impl->proof_guide = std::move(guide);
    impl->guide_evaluations = evaluations;
    return solve_dfpn(player, max_plies, limit_ms, defense_moves);
}

RootTactics GeniusPastimeSolver::root_tactics(int player) {
    const int p = side(player), opp = 1 - p;
    auto& b = *impl;
    const auto& mine = b.moves[p];
    const auto& theirs = b.moves[opp];
    if (b.completed[p] || b.completed[opp]) return {};
    if (!mine[2].empty()) return {{}, TSS_WIN, mine[2].first(), 1, true};
    if (theirs[2].multiple()) return {{}, TSS_LOSS, theirs[2].first(), 2, true};
    if (!theirs[2].empty()) {
        return {.required_replies = theirs[2].list(), .sharp = true};
    }
    if (!b.double_fours[p].empty()) return {{}, TSS_WIN, b.double_fours[p].first(), 3, true};

    const auto forks = b.forks(opp, theirs[1]);
    if (forks.first_fork >= 0) {
        auto replies = forks.proof_responses;
        replies.add(mine[1]);
        if (replies.empty()) return {{}, TSS_LOSS, forks.first_fork, 4, true};
        return {.required_replies = replies.list(), .sharp = true};
    }
    return {.sharp = !mine[1].empty() || !theirs[1].empty() ||
                     !b.fast_three_candidates(p).empty() || !b.fast_three_candidates(opp).empty()};
}

TSSResult GeniusPastimeSolver::shallow_win(int player, int max_plies) {
    const int p = side(player), opp = 1 - p;
    auto& b = *impl;
    if (max_plies < 1 || b.completed[p] || b.completed[opp]) return {};
    const int five = b.moves[p][2].first();
    if (five >= 0) return {TSS_WIN, five, 1, {five}, false, Impl::make_proof(five, 1, "five")};
    if (max_plies < 3 || b.moves[opp][2].multiple()) return {};
    const int block = b.moves[opp][2].first();
    const int fork = block >= 0 ? (b.double_fours[p].has(block) ? block : -1) : b.double_fours[p].first();
    if (fork < 0) return {};
    const auto [one, two] = b.endpoints(p, fork);
    auto proof = Impl::make_proof(fork, 3, "fork");
    proof->default_killer_move = one;
    proof->responses.emplace_back(one, Impl::make_proof(two, 1, "five"));
    proof->responses.emplace_back(two, Impl::make_proof(one, 1, "five"));
    return {TSS_WIN, fork, 3, {fork, one, two}, false, proof};
}

ParallelCandidates GeniusPastimeSolver::get_parallel_candidate_threats(int player, bool include_sleeping_threes) {
    const int p = side(player);
    const int opp = 1 - p;
    auto& b = *impl;
    ParallelCandidates result;
    result.feature_planes.resize(11 * b.cells);
    result.auxiliary_planes.resize(4 * b.cells);
    if (b.completed[0] || b.completed[1]) return result;

    const auto mine = b.classify(p);
    const auto theirs = b.classify(opp);
    const auto& my_fives = b.moves[p][2];
    const auto& opp_fives = b.moves[opp][2];
    auto my_fours = mine.double_four;
    my_fours.add(mine.single_four);
    auto my_threes = mine.multi_three;
    my_threes.add(mine.single_three);
    auto their_threes = theirs.multi_three;
    their_threes.add(theirs.single_three);
    auto [my_two_builders,my_strong_two] = b.wide_and_cross_two_builders(p);
    auto [opp_two_builders,opp_strong_two] = b.wide_and_cross_two_builders(opp);
    my_strong_two.add(b.open_two_builders(p));
    opp_strong_two.add(b.open_two_builders(opp));

    result.step1_fives = my_fives.list();
    if (opp_fives.multiple()) result.step2_opp_double_fives = opp_fives.list();
    else result.step2_forced_blocks = result.step2_opp_single_five = opp_fives.list();
    result.step3_my_multi_fours = mine.double_four.list();
    result.step3_rush_fours = result.step3_my_single_rush_fours = mine.single_four.list();
    result.step4_opp_multi_fours = theirs.double_four.list();
    if (result.step4_opp_multi_fours.size() == 1)
        result.step4_opp_single_multi_four_cross = result.step4_opp_multi_fours;
    result.step4_opp_live_fours = result.step4_opp_multi_fours;
    result.step4_opp_rush_fours = theirs.single_four.list();
    result.step4_four_blocks = theirs.four_blocks.list();
    result.step5_my_multi_threes = mine.multi_three.list();
    result.step5_my_single_threes = mine.single_three.list();
    result.step5_threes = my_threes.list();
    result.step6_opp_multi_threes = theirs.multi_three.list();
    result.step6_opp_single_threes = theirs.single_three.list();
    result.step6_three_blocks = theirs.three_blocks.list();

    Moves candidates;
    if (my_fives.first() >= 0) {
        candidates = my_fives;
        result.is_immediate_win = true;
        result.immediate_win_move = my_fives.first();
        result.immediate_win_depth = 1;
    } else if (opp_fives.first() >= 0) {
        candidates = opp_fives;
        result.is_immediate_loss = !result.step2_opp_double_fives.empty();
        if (result.is_immediate_loss) {
            result.immediate_loss_move = opp_fives.first();
            result.immediate_loss_depth = 2;
        }
    } else if (mine.double_four.first() >= 0) {
        candidates = mine.double_four;
        result.is_immediate_win = true;
        result.immediate_win_move = candidates.first();
        result.immediate_win_depth = 3;
    } else if (theirs.double_four.first() >= 0) {
        const auto opp_forks = b.forks(opp, b.moves[opp][1]);
        candidates = my_fours;
        candidates.add(opp_forks.proof_responses);
        if (candidates.first() < 0) {
            result.is_immediate_loss = true;
            result.immediate_loss_move = theirs.double_four.first();
            result.immediate_loss_depth = 4;
            candidates = theirs.double_four;
        }
    } else {
        candidates = my_fours;
        candidates.add(theirs.four_blocks);
        candidates.add(my_threes);
        candidates.add(theirs.three_blocks);
        if (include_sleeping_threes) {
            // The training/inference proposal includes sleepy twos by default.
            // The separate narrow opening detector still tests forcing threats.
            candidates.add(b.moves[p][0]);
            candidates.add(b.moves[opp][0]);
            candidates.add(my_two_builders);
            candidates.add(opp_two_builders);
            if (candidates.empty()) {
                auto fill_neighborhood = [&](int r, int c) {
                    for (int y=std::max(0,r-2);y<=std::min(b.size-1,r+2);++y)
                        for (int x=std::max(0,c-2);x<=std::min(b.size-1,c+2);++x)
                            candidates.set(y*b.size+x);
                };
                auto stones = b.occupied[p];
                stones.add(b.occupied[opp]);
                if (stones.empty()) fill_neighborhood(b.size/2,b.size/2);
                else for (int m;(m=stones.pop())>=0;) fill_neighborhood(m/b.size,m%b.size);
                candidates.intersect(b.legal);
            }
        }
    }

    result.candidate_moves = candidates.list();
    auto fill = [&](int plane, Moves points) {
        for (int m; (m = points.pop()) >= 0;) result.feature_planes[plane * b.cells + m] = 1.0f;
    };
    fill(0, my_fives);
    fill(1, opp_fives);
    fill(2, my_fours);
    fill(3, theirs.four_blocks);
    fill(4, my_threes);
    fill(5, theirs.three_blocks);
    fill(6, b.moves[p][0]);
    fill(7, b.moves[opp][0]);
    fill(8, my_two_builders);
    fill(9, opp_two_builders);
    fill(10, candidates);
    auto auxiliary = [&](int channel, Moves points, float value) {
        for (int m; (m = points.pop()) >= 0;) result.auxiliary_planes[channel * b.cells + m] = value;
    };
    auxiliary(0, my_strong_two, 1.0f);
    auxiliary(1, opp_strong_two, 1.0f);
    auxiliary(2, mine.multi_three, 0.5f);
    auxiliary(3, theirs.multi_three, 0.5f);
    auxiliary(2, mine.double_four, 1.0f);
    auxiliary(3, theirs.double_four, 1.0f);
    return result;
}

std::vector<int> GeniusPastimeSolver::get_threat_list(int player, int category) {
    const int p = side(player);
    auto& b = *impl;
    if (category == 6) return b.moves[p][2].list();
    const auto cls = b.classify(p);
    switch (category) {
        case 5: return cls.double_four.list();
        case 4: {
            // Single-axis live-four / same-line double-four subset of double_four
            // (cat 5 retains full double_four for backward compatibility).
            std::vector<int> live_fours;
            auto fours = cls.double_four;
            for (int m; (m = fours.pop()) >= 0;) {
                const uint32_t bits = b.endpoint_bits[p][m];
                const int dirs = bool(bits & 0x000000FFu) + bool(bits & 0x0000FF00u)
                               + bool(bits & 0x00FF0000u) + bool(bits & 0xFF000000u);
                if (dirs == 1) live_fours.push_back(m);
            }
            return live_fours;
        }
        case 3: return cls.single_four.list();
        case 2: return cls.multi_three.list();
        case 1: return cls.single_three.list();
        default: return {};
    }
}

}  // namespace gomoku
