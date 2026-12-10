#include "tactics_impl.h"

#include <condition_variable>
#include <deque>
#include <future>

namespace gomoku {
namespace {

template<class Workspace>
class DfpnWorkers {
public:
    explicit DfpnWorkers(unsigned size) : capacity(size) {
        workspaces.resize(capacity);
        free_slots.reserve(capacity);
        for (unsigned i = 0; i < capacity; ++i) free_slots.push_back(capacity - 1 - i);
        workers.reserve(capacity);
        for (unsigned i = 0; i < capacity; ++i)
            workers.emplace_back([this](std::stop_token stop) { run(stop); });
    }

    template<class Prepare>
    std::future<void> submit_prepared(Prepare&& prepare) {
        {
            std::lock_guard guard(lock);
            if (in_flight + (capacity - free_slots.size()) >= capacity) return {};
            ++in_flight;
        }
        try {
            std::packaged_task<void()> task([this, job = prepare()]() mutable {
                struct Release { DfpnWorkers& pool; ~Release() { pool.release(); } } done{*this};
                job();
            });
            auto result = task.get_future();
            {
                std::lock_guard guard(lock);
                queue.emplace_back(std::move(task));
            }
            ready.notify_one();
            return result;
        } catch (...) {
            release();
            throw;
        }
    }

    // Slot-bound persistent Impl workspace: eliminates per-search heap allocation
    // and enables O(delta) board sync across consecutive searches.
    template<class Prepare>
    std::future<void> submit_with_workspace(int size, SolverTelemetry& telemetry, Prepare&& prepare) {
        unsigned slot = 0;
        std::unique_ptr<Workspace> ws;
        {
            std::lock_guard guard(lock);
            if (free_slots.empty() || in_flight + (capacity - free_slots.size()) >= capacity) return {};
            slot = free_slots.back();
            free_slots.pop_back();
            ws = std::move(workspaces[slot]);
        }
        auto release_slot = [&](std::unique_ptr<Workspace>&& returned) {
            if (returned) {
                returned->stats = nullptr;
                returned->parallel_dfpn = nullptr;
                returned->shared_certificate_table = nullptr;
                returned->ledger = nullptr;
                returned->shared_vct_disproofs = nullptr;
            }
            std::lock_guard guard(lock);
            workspaces[slot] = std::move(returned);
            free_slots.push_back(slot);
        };
        try {
            if (!ws || ws->size != size)
                ws = std::make_unique<Workspace>(size, telemetry, geometry_for(size));
            else
                ++telemetry.workspace_reuses;
            auto job = prepare(*ws);
            std::packaged_task<void()> task([this, slot, ws = std::move(ws), job = std::move(job)]() mutable {
                struct Release {
                    DfpnWorkers& pool;
                    unsigned slot;
                    std::unique_ptr<Workspace>& ws;
                    ~Release() {
                        if (ws) {
                            ws->stats = nullptr;
                            ws->parallel_dfpn = nullptr;
                            ws->shared_certificate_table = nullptr;
                            ws->ledger = nullptr;
                            ws->shared_vct_disproofs = nullptr;
                        }
                        std::lock_guard guard(pool.lock);
                        pool.workspaces[slot] = std::move(ws);
                        pool.free_slots.push_back(slot);
                    }
                } done{*this, slot, ws};
                job(*ws);
            });
            auto result = task.get_future();
            {
                std::lock_guard guard(lock);
                queue.emplace_back(std::move(task));
            }
            ready.notify_one();
            return result;
        } catch (...) {
            release_slot(std::move(ws));
            throw;
        }
    }

private:
    void release() {
        std::lock_guard guard(lock);
        --in_flight;
    }

    void run(std::stop_token stop) {
        for (;;) {
            std::packaged_task<void()> task;
            {
                std::unique_lock guard(lock);
                if (!ready.wait(guard, stop, [&] { return !queue.empty(); })) return;
                task = std::move(queue.front());
                queue.pop_front();
            }
            task();
        }
    }

    const unsigned capacity;
    unsigned in_flight = 0;
    std::mutex lock;
    std::condition_variable_any ready;
    std::deque<std::packaged_task<void()>> queue;
    std::vector<std::unique_ptr<Workspace>> workspaces;
    std::vector<unsigned> free_slots;
    std::vector<std::jthread> workers;
};

template<class Workspace>
DfpnWorkers<Workspace>& dfpn_workers() {
    const unsigned requested = unsigned(std::max(1, dfpn_worker_count() - 1));
    const unsigned hw_helpers = std::max(1u, std::thread::hardware_concurrency()) - 1u;
    static DfpnWorkers<Workspace> pool(std::min(7u, std::max(1u, std::max(hw_helpers, requested))));
    return pool;
}

}  // namespace



auto GeniusPastimeSolver::Impl::certify_sibling_zone(const Proof& source, int attacker, int horizon,
                               Moves& support, unsigned& quota, Clock::time_point cutoff) -> Proof {
        if (!source || horizon < 1 || !quota || Clock::now() >= cutoff) return {};
        --quota;
        const int d = 1 - attacker, gain = source->my_move;
        if (gain < 0 || gain >= cells || !legal.has(gain)) return {};
        support.set(gain);
        if (moves[attacker][2].has(gain)) return make_proof(gain, 1, "five");
        if (horizon < 3) return {};
        ScopedMove play(*this, gain, attacker);
        if (!moves[d][2].empty() || legal.empty()) return {};
        // An extra remote stone can create a defender four only in an
        // unblocked three-stone window. All of its holes are excluded.
        support.add(moves[d][1]);
        auto child_for = [&](int reply) -> Proof {
            for (const auto& [r, child] : source->responses)
                if (r == reply) return certify_sibling_zone(child, attacker, horizon-2,
                                                            support, quota, cutoff);
            return {};
        };
        auto wins = moves[attacker][2];
        Defense def;
        const int a = wins.pop();
        if (a >= 0) {
            support.set(a);
            def.plies = 2;
            if (const int b = wins.first(); b >= 0) {
                support.set(b);
                def.replies.emplace_back(a, make_proof(b, 1, "five"));
                def.replies.emplace_back(b, make_proof(a, 1, "five"));
                def.skipped_move = a;
            } else {
                Proof child;
                { ScopedMove block(*this, a, d); child = child_for(a); }
                if (!child) return {};
                def.plies = 1 + child->depth;
                def.replies.emplace_back(a, std::move(child));
                def.skipped_move = a;
            }
            return combine(gain, std::move(def));
        }

        // One quiet step is accepted only if the known proof already
        // contains a double-four gain or a pure VCF tail ending in one.
        // Track sensitive/support at every simulated step so neither the outer
        // remote stone nor an aliased safe reply can disrupt or counter-five.
        if (horizon < 5) return {};
        auto certify_vcf_tail = [&](auto& self, const Proof& cur, int rem, int steps_left,
                                    Moves& sens, Moves& sup) -> Proof {
            if (!cur || rem < 1 || steps_left <= 0 || Clock::now() >= cutoff) return {};
            const int mv = cur->my_move;
            if (mv < 0 || mv >= cells || !legal.has(mv)) return {};
            if (moves[attacker][2].has(mv)) {
                sens.set(mv); sup.set(mv);
                return make_proof(mv, 1, "five");
            }
            if (rem < 3 || !moves[d][2].empty() || !moves[attacker][1].has(mv)) return {};
            sens.set(mv);
            sens.add(moves[d][1]);
            sup.set(mv);
            sup.add(moves[d][1]);
            sup.add(moves[d][0]);
            if (double_fours[attacker].has(mv)) {
                const auto [u, v] = endpoints(attacker, mv);
                if (u < 0 || v < 0 || u == v) return {};
                sens.set(u); sens.set(v);
                sup.set(u); sup.set(v);
                auto finish = make_proof(mv, 3, "local_fork");
                finish->responses.emplace_back(u, make_proof(v, 1, "five"));
                finish->responses.emplace_back(v, make_proof(u, 1, "five"));
                finish->default_killer_move = u;
                finish->subtree_nodes = 3;
                return finish;
            }
            if (rem < 5 || steps_left <= 1) return {};
            ScopedMove atk(*this, mv, attacker);
            const auto fives = moves[attacker][2];
            if (fives.multiple()) {
                auto w = fives;
                const int u = w.pop(), v = w.pop();
                sens.set(u); sens.set(v); sup.set(u); sup.set(v);
                auto finish = make_proof(mv, 3, "local_fork");
                finish->responses.emplace_back(u, make_proof(v, 1, "five"));
                finish->responses.emplace_back(v, make_proof(u, 1, "five"));
                finish->default_killer_move = u;
                finish->subtree_nodes = 3;
                return finish;
            }
            if (fives.empty()) return {};
            const int forced_b = fives.first();
            if (!legal.has(forced_b)) return {};
            sens.set(forced_b);
            sup.set(forced_b);
            Proof next_src;
            for (const auto& [rep, ch] : cur->responses)
                if (rep == forced_b) { next_src = ch; break; }
            if (!next_src) return {};
            ScopedMove blk(*this, forced_b, d);
            if (!moves[d][2].empty()) return {};
            auto tail = self(self, next_src, rem - 2, steps_left - 1, sens, sup);
            if (!tail) return {};
            auto node = make_proof(mv, 2 + tail->depth, "local_vcf");
            node->responses.emplace_back(forced_b, std::move(tail));
            node->default_killer_move = forced_b;
            node->subtree_nodes = std::min(MaxStoredProofNodes + 1, 2 + node->responses.back().second->subtree_nodes);
            return node;
        };

        Proof tail_finish;
        Moves sensitive, tail_sup;
        for (const auto& [r, child] : source->responses) {
            if (child && child->my_move >= 0 && child->my_move < cells &&
                double_fours[attacker].has(child->my_move)) {
                Moves s, sp;
                if (auto p = certify_vcf_tail(certify_vcf_tail, child, horizon - 2, 1, s, sp)) {
                    tail_finish = std::move(p); sensitive = s; tail_sup = sp;
                    break;
                }
            }
        }
        if (!tail_finish && horizon >= 7) {
            for (const auto& [r, child] : source->responses) {
                if (!child || child->my_move < 0 || child->my_move >= cells || !moves[attacker][1].has(child->my_move)) continue;
                Moves s, sp;
                if (auto p = certify_vcf_tail(certify_vcf_tail, child, horizon - 2, 5, s, sp)) {
                    tail_finish = std::move(p); sensitive = s; tail_sup = sp;
                    ++stats->vcf_zone_extensions;
                    break;
                }
            }
        }
        if (!tail_finish) return {};
        sensitive.intersect(legal);
        support.add(tail_sup);
        support.add(sensitive);
        if (sensitive.count() > quota) return {};
        const auto replies = legal;
        def.plies = 1 + tail_finish->depth;
        auto safe = replies;
        safe.remove(sensitive);
        const int exemplar = safe.pop();
        if (exemplar >= 0) {
            support.set(exemplar); // keep the principal reply admissible
            const uint16_t rep_idx = uint16_t(def.replies.size());
            def.replies.emplace_back(exemplar, std::move(tail_finish));
            // tail_finish 的全部路径格均在 sensitive 中，与 safe 严格不相交，swap(exemplar, r) 无干扰。
            for (int r; (r = safe.pop()) >= 0;) {
                def.aliases.push_back({uint16_t(r), rep_idx});
            }
        }
        for (int r; (r=sensitive.pop()) >= 0;) {
            ScopedMove block(*this, r, d);
            auto child = child_for(r);
            if (!child) return {};
            def.plies = std::max(def.plies, 1+child->depth);
            def.replies.emplace_back(r,std::move(child));
        }
        if (exemplar < 0) {
            def.plies = 0;
            for (const auto& [r,c] : def.replies) def.plies=std::max(def.plies,1+c->depth);
        }
        return combine(gain, std::move(def));
    }

auto GeniusPastimeSolver::Impl::support_plan(int attacker, int remaining, AttackMode mode) -> std::optional<SupportPlan> {
        const uint8_t tag = uint8_t(2*static_cast<int>(mode)+attacker);
        const uint64_t key = support_key(attacker, mode);
        auto read = [&](const SupportPlans& plans)->std::optional<SupportPlan> {
            const auto [begin,end] = plans.equal_range(key);
            for (auto it=begin;it!=end;++it) {
                const auto& p = it->second;
                if (p.meta==tag && p.board==occupied && 1+p.proof->depth<=remaining) return p;
            }
            return std::nullopt;
        };
        if (!ledger) return read(support_plans);
        auto& shard=ledger->shards[(key>>17)&63];
        // Absence can skip the lock. A set bit still requires exact board
        // identity and an applicable proof under the same lock as publication.
        if (!(shard.plan_presence.load(std::memory_order_acquire) & support_fingerprint(key)))
            return std::nullopt;
        std::lock_guard lock(shard.lock);
        return read(shard.plans);
    }

auto GeniusPastimeSolver::Impl::attack(int p, int remaining, AttackMode mode, bool probe_local,
                 Moves* parent_touched, bool* parent_tt_used,
                 bool counter_search) -> Proof {
        if (remaining <= 0 || !tick(root_cap - remaining)) return {};
        const int win = moves[p][2].first();
        if (win >= 0) return make_proof(win, 1, "five");
        if (remaining < 3) return {};
        if (live_windows[p] == 0) {
            ++stats->unilateral_dead_prunes;
            return {};
        }
        if (!parent_touched && certify_no_win(p, remaining, /*attack_turn=*/true, mode == AttackMode::Full)) return {};
        if (remaining <= 5 && moves[p][1].first() < 0 && moves[p][0].first() < 0) return {};
        if (mode == AttackMode::Full && remaining <= 8 && occupied[p].count() < 3) {
            // At most four stones can still be placed. At least one existing
            // attacker stone must belong to a five-window free of defenders.
            bool reachable = false;
            auto seeds = occupied[p];
            for (int m; !reachable && (m = seeds.pop()) >= 0;) {
                for (const auto& link : links(m)) {
                    if (windows[link.window].stones[1 - p]) continue;
                    reachable = true;
                    break;
                }
            }
            if (!reachable) return {};
        }

        const auto& checks = moves[1 - p][2];
        const int block = checks.first();
        if (checks.multiple()) {
            if (parent_touched) parent_touched->add(checks);
            return {};
        }

        auto gains = mode == AttackMode::Full ? bounded_gains(p, remaining) : legal;
        if (mode == AttackMode::Full && (block >= 0 ? !gains.has(block) : gains.empty())) {
            ++stats->horizon_prunes;
            return {};
        }
        const uint64_t key = hash ^ mix(0x1000000 + p * 4 + static_cast<int>(mode) + 8 * counter_search);
        const auto address = key & (TableSize - 1);
        if (table.empty()) table.resize(TableSize);
        const auto memo = table[address];
        const auto tag = uint8_t(0x80u | (hash2 & 0x7fu));
        const bool memo_hit = memo.valid == tag && memo.key == key;
        const auto proof_address = key & (ExactTableSize - 1);
        ++stats->tt_lookups;
        if (!exact.empty()) {
            const auto& entry = exact[proof_address];
            if (entry.matches(key, occupied)) {
                if (entry.proof && entry.proof->depth <= remaining) {
                    ++stats->exact_proof_hits;
                    return entry.proof;
                }
                if (entry.failed_plies >= remaining) {
                    ++stats->tt_depth_hits;
                    if (parent_tt_used) *parent_tt_used = true;
                    return {};
                }
            }
        }


        if (mode == AttackMode::Full && block < 0) {
            if ((remaining + 1) / 2 == 4 && double_fours[p].empty())
                gains = rank_four_gains(gains, p);
            else
                gains = rank_three_gains(gains, p, remaining);
            if (gains.empty()) return {};
        }
        if (mode == AttackMode::Full && !parent_touched) {
            if (horizon_free_pairing_disproof(p, true)) return {};
            const auto es_comp = component_es_horizon_free(p, true);
            if (es_comp.no_win) return {};
            if (es_comp.has_losing_gains) {
                const int before = gains.count();
                gains.remove(es_comp.losing_gains);
                stats->es_component_gains_pruned += before - gains.count();
            }
            const auto comp = component_potential_analysis(p, remaining, true);
            if (comp.no_win) return {};
            if (comp.filter_gains) {
                const int before = gains.count();
                gains.intersect(comp.live_gains);
                stats->component_gains_pruned += before - gains.count();
            }
            if (block >= 0 ? !gains.has(block) : gains.empty()) return {};
        }
        auto candidates = moves[p][1];
        if (block >= 0) {
            candidates = {};
            candidates.set(block);
        } else if (mode == AttackMode::Full) {
            candidates.intersect(gains);
        }

        auto try_move = [&](int m, Moves* trace_ptr, bool* tt_flag_ptr, bool pure_defense = false) -> Proof {
            if (stopped) return {};
            if (trace_ptr) trace_ptr->set(m);
            const auto ends = endpoint_bits[p][m];
            if (mode == AttackMode::Vcf && !ends) return {};
            if (remaining <= 4 && !multiple_endpoints(ends)) return {};
            if (multiple_endpoints(ends)) {
                // At this OR node any opposing five was already blocked.
                // With two distinct completions the defender cannot stop both.
                Defense witness;
                witness.plies = 2;
                auto replies = legal;
                replies.clear(m);
                stats->skipped_defenses += replies.count();
                auto bits = ends;
                const int c1 = m + endpoint_offsets[std::countr_zero(bits)];
                bits &= bits - 1;
                const int c2 = m + endpoint_offsets[std::countr_zero(bits)];
                witness.replies.emplace_back(c1, make_proof(c2, 1, "five"));
                witness.replies.emplace_back(c2, make_proof(c1, 1, "five"));
                witness.skipped_reply = -1;
                witness.skipped_move = c1;
                return combine(m, std::move(witness));
            }
            ScopedMove play(*this, m, p);
            const bool rec_probe = (mode == AttackMode::Vcf && remaining >= 7);
            auto result = defend_with(p, remaining - 1, mode, [&](int) {
                return attack(p, remaining - 2, mode, rec_probe, trace_ptr, tt_flag_ptr, counter_search);
            }, trace_ptr, pure_defense, pure_defense);
            return result ? combine(m, std::move(*result)) : Proof{};
        };
        auto exact_entry = [&]() -> ExactMemo& {
            if (exact.empty()) exact.resize(ExactTableSize);
            auto& entry = exact[proof_address];
            if (!entry.matches(key, occupied)) entry = {key, occupied, {}, 0, true};
            return entry;
        };
        auto remember_win = [&](const Proof& proof) {
            const auto m = int16_t(proof->my_move);
            auto& entry = table[address];
            if (entry.valid != tag || entry.key != key) entry = {key, m, 0, tag};
            else entry.winning_move = m;
            if (proof->subtree_nodes <= MaxStoredProofNodes) {
                auto& saved = exact_entry().proof;
                if (!saved || proof->depth < saved->depth) saved = proof;
            }
        };

        // Appendix D-8 & D-9: Bilateral active-bitmask exact small kernel + semantic disproof cache.
        if (mode == AttackMode::Full && !parent_touched && block < 0 && remaining >= 3 && remaining <= 11) {
            const auto kernel = solve_small_kernel(p, remaining, /*attack_turn=*/true);
            if (kernel.kind == SmallKernelOutcome::Kind::NoWin) {
                auto& entry = exact_entry();
                entry.failed_plies = std::max(entry.failed_plies, remaining);
                return {};
            }
            if (kernel.kind == SmallKernelOutcome::Kind::Win && kernel.best_move >= 0 &&
                legal.has(kernel.best_move)) {
                if (auto proof = try_move(kernel.best_move, parent_touched, parent_tt_used)) {
                    remember_win(proof);
                    return proof;
                }
            }
        }

        Moves threes = moves[p][0];
        threes.remove(candidates);
        if (mode == AttackMode::Full) threes.intersect(gains);
        if (mode == AttackMode::Vct && block < 0) {
            threes.intersect(fast_three_candidates(p));
            const auto opposing_forks = forks(1 - p, moves[1 - p][1]);
            if (opposing_forks.first_fork >= 0) threes.intersect(opposing_forks.proof_responses);
        }
        const int hint = memo_hit ? memo.winning_move : -1;
        if (hint >= 0 && (candidates.has(hint) || (block < 0 && mode != AttackMode::Vcf && threes.has(hint)))) {
            ++stats->tt_hits_win_loss;
            if (auto proof = try_move(hint, parent_touched, parent_tt_used)) {
                remember_win(proof);
                return proof;
            }
            candidates.clear(hint);
            threes.clear(hint);
        }

        auto ordered_fours = ordered(candidates, p, false);
        if (block < 0) {
            for (int m : ordered_fours) {
                if (!double_fours[p].has(m)) continue;
                if (auto proof = try_move(m, parent_touched, parent_tt_used)) {
                    remember_win(proof);
                    return proof;
                }
            }
        }
        if (remaining >= 5 || block >= 0) {
            if (probe_local) {
                if (auto proof = probe_lemma(p, remaining, ordered_fours)) {
                    remember_win(proof);
                    return proof;
                }
            }
            Moves cur_vcf_threats;
            const bool track_vcf_move = mode == AttackMode::Vcf && block < 0 &&
                                        remaining >= 5 && root_cap - remaining <= 8;
            if (track_vcf_move) {
                cur_vcf_threats = moves[p][1];
                cur_vcf_threats.add(moves[p][2]);
                std::stable_partition(ordered_fours.begin(), ordered_fours.end(), [&](int m) {
                    return !probe_vcf_move_disproof(p, m, remaining, cur_vcf_threats);
                });
            }
            for (int m : ordered_fours) {
                if (stopped) break;
                Moves move_touched;
                bool move_tt_used = false;
                Moves* t_ptr = track_vcf_move ? &move_touched : parent_touched;
                bool* u_ptr = track_vcf_move ? &move_tt_used : parent_tt_used;
                if (auto proof = try_move(m, t_ptr, u_ptr)) {
                    remember_win(proof);
                    return proof;
                }
                if (track_vcf_move && !stopped) {
                    if (parent_touched) parent_touched->add(move_touched);
                    if (parent_tt_used && move_tt_used) *parent_tt_used = true;
                    if (!move_tt_used) learn_vcf_move_disproof(p, m, remaining, move_touched, cur_vcf_threats);
                }
            }
        }

        if ((mode == AttackMode::Vct || mode == AttackMode::Hidden) &&
            block < 0 && remaining >= 5 && !stopped) {
            for (int m : ordered(threes, p, false)) {
                if (stopped) break;
                if (auto proof = try_move(m, parent_touched, parent_tt_used)) {
                    remember_win(proof);
                    return proof;
                }
            }
        }

        if (counter_search && block < 0 && remaining >= 7 && !stopped) {
            auto defensive = defensive_gains(p);
            defensive.remove(moves[p][1]);   // Four attacks already checked all replies.
            for (int m : ordered(defensive, p, true)) {
                if (stopped) break;
                if (auto proof = try_move(m, parent_touched, parent_tt_used, true)) {
                    remember_win(proof);
                    return proof;
                }
            }
        }
        if (mode == AttackMode::Full && block < 0 && remaining >= 5 && !stopped) {
            const auto opp_forks = forks(1 - p, moves[1 - p][1]);
            const bool must_defend_fork = opp_forks.first_fork >= 0;
            // Appendix D-4: Apply bilateral dominance on the complete remaining attacker move set.
            auto remaining_pool = gains;
            remaining_pool.remove(moves[p][1]);
            if (must_defend_fork) remaining_pool.intersect(opp_forks.proof_responses);
            if ((remaining + 1) / 2 == 5 && remaining_pool.count() >= 16)
                remaining_pool = rank_five_gains(remaining_pool, p);
            remaining_pool = bilateral_dominance_prune(remaining_pool, p, remaining, /*attack_turn=*/true);
            auto dom_threes = threes;
            dom_threes.intersect(remaining_pool);
            for (int m : ordered(dom_threes, p, false)) {
                if (stopped) break;
                if (auto proof = try_move(m, parent_touched, parent_tt_used)) {
                    remember_win(proof);
                    return proof;
                }
            }
            auto quiet = remaining_pool;
            quiet.remove(moves[p][0]);
            quiet = distinct_quiet_gains(quiet, p, remaining);
            if (remaining == root_cap) quiet = distinct_attacks(quiet);
            for (int m : ordered(quiet, p, false)) {
                if (stopped) break;
                if (auto proof = try_move(m, parent_touched, parent_tt_used)) {
                    remember_win(proof);
                    return proof;
                }
            }
        }

        if (!stopped) {
            if (mode == AttackMode::Full) {
                auto& entry = exact_entry();
                entry.failed_plies = std::max(entry.failed_plies, remaining);
            } else {
                auto& entry = table[address];
                if (entry.valid != tag || entry.key != key) entry = {key, -1, uint16_t(remaining), tag};
                else entry.failed_plies = std::max(entry.failed_plies, uint16_t(remaining));
            }
        }
        return {};
    }

auto GeniusPastimeSolver::Impl::dfpn_unary(int attacker,int depth,int max_ply,AttackMode mode,
                         uint32_t th_pn,uint32_t th_dn,int def_budget,
                         uint64_t key,uint32_t check,uint8_t meta,int move,bool is_or,int omitted_win_plies,
                         Moves* touched_out, uint8_t frame) -> DfpnResult {
        const int remaining=max_ply-depth;
        const int mover=is_or?attacker:1-attacker;
        const auto child_meta=dfpn_meta(mode,!is_or,def_budget,false);
        const auto [child_key, child_check, child_frame] = child_dfpn_key(move, mover, attacker, child_meta);
        DfpnResult child{1,is_or || moves[mover][1].has(move) ? 1u : 2u};
        auto read=[&](bool final_only) {
            DfpnEntry stored;
            if (dfpn_lookup(child_key,child_check,child_meta,remaining-1,stored,false,move,mover,false,child_frame) &&
                (!final_only || stored.pn==0 || stored.dn==0))
                child={stored.pn,stored.dn,stored.best_move, (stored.flags&1u)!=0,
                       child.used_tt || stored.dn==0,(stored.flags&2u)!=0,stored.proved_plies};
        };
        read(false);
        if (parallel_dfpn && child.pn && child.dn && parallel_dfpn->possibly_cached(child_key,true))
            read(true);
        bool any_tt=child.used_tt;
        if (child.pn && child.dn && child.pn<th_pn && child.dn<th_dn) {
            if(parallel_dfpn)++stats->dfpn_shared_reservations;
            ParallelDfpn::Reservation reservation(parallel_dfpn,child_key);
            ScopedMove play(*this,move,mover);
            if (adaptive_dfpn() && !touched_out && def_budget == 0 &&
                dfpn_forced_reply(attacker, remaining - 1, !is_or) >= 0) {
                child = dfpn_forced_line(attacker, depth + 1, max_ply, th_pn, th_dn, !is_or);
            } else if(is_or) {
                Moves seen;
                seen.set(move);
                child=dfpn_and(attacker,depth+1,max_ply,mode,th_pn,th_dn,def_budget,false,touched_out?&seen:nullptr);
                if(touched_out)touched_out->add(seen);
            } else {
                child=dfpn_or(attacker,depth+1,max_ply,mode,th_pn,th_dn,def_budget,touched_out);
            }
            any_tt|=child.used_tt;
        }
        if (stopped) return yield_dfpn(key, check, meta, remaining, child.pn, child.dn, move, false, frame);
        if (child.partial) return child;

        const int win_plies=child.pn==0 ? std::max(1+child.proved_plies,omitted_win_plies) : 0;
        const bool exact_dis = (mode == AttackMode::Full && child.dn == 0);
        dfpn_store(key,check, meta,remaining,child.pn,child.dn,move,child.hit_depth_cap || exact_dis,false,win_plies,exact_dis,frame);
        return {child.pn,child.dn,move,child.hit_depth_cap || exact_dis,any_tt,false,win_plies};
    }

auto GeniusPastimeSolver::Impl::dfpn_forced_line(int attacker, int depth, int max_ply,
        uint32_t th_pn, uint32_t th_dn, bool is_or) -> DfpnResult {
    struct Step {
        uint64_t key;
        uint32_t check;
        uint16_t remaining;
        int16_t reply;
        uint8_t meta, mover, omitted, frame;
    };
    std::array<Step, 12> path;
    unsigned length = 0;
    // Each implicit sibling loses to the existing five threat. At an OR
    // node it cannot prove a win; at an AND node its proof takes two plies.
    struct Undo {
        Impl& b;
        std::array<Step, 12>& path;
        unsigned& length;
        ~Undo() {
            while (length) {
                const auto& step = path[--length];
                b.change(step.reply, step.mover, false);
            }
        }
    } undo{*this, path, length};
    while (length < path.size()) {
        const int remaining = max_ply - depth;
        const int reply = dfpn_forced_reply(attacker, remaining, is_or);
        if (reply < 0) break;
        const int mover = is_or ? attacker : 1 - attacker;
        const auto meta = dfpn_meta(AttackMode::Full, is_or, 0, false);
        const auto [key, check, frame] = current_dfpn_key(attacker, meta);
        // Preserve cached thresholds, terminals and their exact identity checks.
        if (parallel_dfpn->possibly_cached(key, false)) break;
        ++stats->dfpn_nodes;
        if (!tick(depth)) break;
        path[length++] = {key, check, uint16_t(remaining),
                          int16_t(reply), meta, uint8_t(mover), uint8_t(is_or ? 0 : 2), frame};
        change(reply, mover, true);

        ++depth;
        is_or = !is_or;
    }
    stats->dfpn_forced_steps += length;
    DfpnResult result;
    if (!stopped) result = is_or
        ? dfpn_or(attacker, depth, max_ply, AttackMode::Full, th_pn, th_dn)
        : dfpn_and(attacker, depth, max_ply, AttackMode::Full, th_pn, th_dn);
    while (length) {
        const auto& step = path[--length];
        change(step.reply, step.mover, false);
        if (stopped) {
            result = yield_dfpn(step.key, step.check, step.meta, step.remaining, result.pn, result.dn, step.reply, false, step.frame);
        } else if (!result.partial) {
            const bool disproof = result.dn == 0;
            result.proved_plies = result.pn == 0 ? std::max(1 + result.proved_plies, int(step.omitted)) : 0;
            result.best_move = step.reply;
            result.hit_depth_cap |= disproof;
            dfpn_store(step.key, step.check, step.meta, step.remaining, result.pn, result.dn,
                       step.reply, result.hit_depth_cap, false, result.proved_plies, disproof, step.frame);
        }
    }
    return result;
}

auto GeniusPastimeSolver::Impl::dfpn_or(int attacker, int depth, int max_ply, AttackMode mode,
                       uint32_t th_pn, uint32_t th_dn, int def_budget,
                       Moves* touched_out) -> DfpnResult {
        ++stats->dfpn_nodes;
        if (!tick(depth)) return {1, 1, -1, true, true, false};

        const int defender = 1 - attacker;
        const int remaining = max_ply - depth;
        const uint8_t meta = dfpn_meta(mode, true, def_budget, false);
        DfpnAttempt attempt(*this);
        const auto [key, check, d4_frame] = current_dfpn_key(attacker, meta);

        // 1. Instant axioms
        if (depth >= max_ply) return {INF_PN, 0, -1, true, false, false};
        if (depth == 0 || adaptive_dfpn()) {
            DfpnEntry root_cached;
            if (dfpn_lookup(key, check, meta, remaining, root_cached, false, -1, -1, false, d4_frame) && (root_cached.pn == 0 || (root_cached.dn == 0 && (mode != AttackMode::Full ||
                    (adaptive_dfpn() && (root_cached.flags & 4u)))))) {
                return {root_cached.pn, root_cached.dn, root_cached.best_move,
                        (root_cached.flags & 1u) != 0, true, (root_cached.flags & 2u) != 0, root_cached.proved_plies};
            }
        }
        const int win5 = moves[attacker][2].first();
        if (win5 >= 0) {
            dfpn_store(key, check, meta, remaining, 0, INF_PN, win5, false, false, 1, false, d4_frame);
            return {0, INF_PN, win5, false, false, false, 1};
        }
        const auto& checks = moves[defender][2];
        if (checks.multiple()) {
            if (touched_out) touched_out->add(checks);
            dfpn_store(key, check, meta, remaining, INF_PN, 0, checks.first(), false, false, 0, true, d4_frame);
            return {INF_PN, 0, checks.first(), false, false, false};
        }
        // Any non-five win takes at least 3 more plies (depth+2 < max_ply).
        if (depth + 2 >= max_ply) {
            return {INF_PN, 0, -1, true, false, false};
        }
        // In full play with precisely two attacker turns left, an immediate
        // five was checked above. A single completion after the first move
        // can be covered by the defender (or the defender may win sooner).
        // If defense was forced, it must itself create two completions.
        // Keep this failure horizon-scoped; a longer winning plan may exist.
        if (mode == AttackMode::Full && remaining <= 4) {
            auto wins = double_fours[attacker];
            if (checks.first() >= 0) {
                wins = {};
                if (double_fours[attacker].has(checks.first())) wins.set(checks.first());
            }
            const int m = wins.first();
            if (m < 0) {
                ++stats->horizon_prunes;
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, true, false, false};
            }
            dfpn_store(key, check, meta, remaining, 0, INF_PN, m, false, false, 3, false, d4_frame);
            return {0, INF_PN, m, false, false, false, 3};
        }
        if (mode == AttackMode::Full && checks.empty() && !double_fours[attacker].empty()) {
            const int m = double_fours[attacker].first();
            dfpn_store(key, check, meta, remaining, 0, INF_PN, m, false, false, 3, false, d4_frame);
            return {0, INF_PN, m, false, false, false, 3};
        }
        if (mode == AttackMode::Full && !touched_out && remaining >= 5 && checks.empty()) {
            const auto k=tempo_five(attacker);
            if (k.gain>=0) {
                dfpn_store(key, check, meta, remaining, 0, INF_PN, k.gain, false, false, 5, false, d4_frame);
                return {0, INF_PN, k.gain, false, false, false, 5};
            }
        }
        if (legal == dead_cells) {
            stats->dead_cell_prunes += legal.count();
            dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
            return {INF_PN, 0, -1, false, true, false};
        }
        if (!expensive_work_available()) return {1, 1, -1, true, true, false};

        auto lease = dfpn_or_frames.borrow();
        auto& frame = lease.frame;
        auto& cands = frame.cands;
        auto& [candidate_store, child_store, pending_sleep, pending_defense, pending_quiet,
               pending_att_dead, cur_root_threats, move_touched, order_sleep, order_defense,
               order_quiet, order_att_dead] = frame;
        order_sleep.cursor = order_defense.cursor = order_quiet.cursor = order_att_dead.cursor = 0;
        int pending_sleep_count = 0, pending_defense_count = 0, pending_quiet_count = 0, pending_att_dead_count = 0;
        bool quiet_unclassified = false;
        bool defender_fork_projection = false;
        const int forced = checks.first();
        const int cone_turns = (remaining + 1) / 2;
        const bool full_cone = mode == AttackMode::Full && cone_turns <= 5;
        const bool limited = remaining <= 6 && mode != AttackMode::Full;
        const bool apply_comp_filter_init = false;
        bool apply_comp_filter = apply_comp_filter_init;

        ComponentEsResult es_comp{};
        ComponentPotResult comp_pot{};
        if (adaptive_dfpn() && detail::dfpn_feature_enabled(detail::FeaturePrunerUtility)) {
            // Tier 0: always-on O(1) horizon-free axioms.
            if (live_windows[attacker] <= 0) {
                ++stats->unilateral_dead_prunes;
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, false, true, false};
            }
            if (es_window_disproof(attacker, true)) {
                ++stats->es_horizon_free_prunes;
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, false, true, false};
            }
            const int legal_n = legal.count();
            const unsigned reg = detail::PrunerBandit::regime(true, remaining, legal_n);
            auto run_pruner = [&](detail::PrunerId id, auto&& body) -> bool {
                bool sample = false;
                if (!pruner_bandit.should_run(reg, id, dfpn_urgent, sample)) {
                    ++stats->pruner_skips;
                    return false;
                }
                const auto t0 = sample ? Clock::now() : Clock::time_point{};
                const auto [hit, partial] = body();
                uint32_t cost_10ns = 0;
                if (sample) {
                    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
                    cost_10ns = uint32_t(std::max<int64_t>(4, ns / 10));
                }
                pruner_bandit.observe(reg, id, hit, partial, remaining, legal_n, cost_10ns);
                return hit;
            };

            if (!(dedup_enabled(3) && cone_turns == 4) && certify_no_win(attacker, remaining, /*attack_turn=*/true)) {
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, true, false, false};
            }
            // Group A (horizon-free): dynamically order pairing vs component ES by utility.
            const bool can_pair = !dedup_enabled(4) && live_windows[attacker] <= 20 && legal_n <= 36;
            const bool can_es_comp = live_windows[attacker] <= 160 && legal_n <= 64;
            const bool pair_first = can_pair && (!can_es_comp ||
                pruner_bandit.utility(reg, detail::PrunerId::HorizonPairing) >=
                pruner_bandit.utility(reg, detail::PrunerId::ComponentEs));
            auto try_pair = [&]() -> bool {
                return can_pair && run_pruner(detail::PrunerId::HorizonPairing, [&] {
                    const bool h = exact_pairing_disproof(attacker);
                    return std::pair{h, false};
                });
            };
            auto try_es_comp = [&]() -> bool {
                return can_es_comp && run_pruner(detail::PrunerId::ComponentEs, [&] {
                    es_comp = component_es_horizon_free(attacker, true);
                    return std::pair{es_comp.no_win, es_comp.has_losing_gains};
                });
            };
            if (pair_first ? (try_pair() || try_es_comp()) : (try_es_comp() || try_pair())) {
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, false, true, false};
            }

            // Group B (horizon-bounded): cheap potential first, then utility-ordered heavy pruners.
            const int att_turns = (remaining + 1) / 2;
            const bool can_three = att_turns == 3 && eligible_windows(attacker, 0) <= ThreeGoalCapacity;
            const bool can_cpot = att_turns == 3 || att_turns == 4;
            const bool three_first = can_three && (!can_cpot ||
                pruner_bandit.utility(reg, detail::PrunerId::ThreeGoal) >=
                pruner_bandit.utility(reg, detail::PrunerId::ComponentPot));
            auto try_three = [&]() -> bool {
                return can_three && run_pruner(detail::PrunerId::ThreeGoal, [&] {
                    const bool h = three_goal_verdict(attacker, true) == 0;
                    return std::pair{h, false};
                });
            };
            auto try_cpot = [&]() -> bool {
                if (dedup_enabled(3) && att_turns == 4) {
                        comp_pot = component_potential_analysis(attacker, remaining, true);
                        return comp_pot.no_win;
                    }
                    if (dedup_enabled(2) && can_three && full_cone && forced < 0 &&
                        three_goal_verdict(attacker, true) != UnqueriedThreeCut) return false;
                    return can_cpot && run_pruner(detail::PrunerId::ComponentPot, [&] {
                    comp_pot = component_potential_analysis(attacker, remaining, /*attack_turn=*/true);
                    return std::pair{comp_pot.no_win, comp_pot.filter_gains};
                });
            };
            if (three_first ? (try_three() || try_cpot()) : (try_cpot() || try_three())) {
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, true, false, false};
            }
        } else {
            if (horizon_free_pairing_disproof(attacker, true)) {
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, false, true, false};
            }
            if ((!(dedup_enabled(3) && cone_turns == 4) && certify_no_win(attacker, remaining, /*attack_turn=*/true)) ||
                ((remaining+1)/2 == 3 && three_goal_verdict(attacker, true) == 0)) {
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, true, false, false};
            }
            es_comp = component_es_horizon_free(attacker, true);
            if (es_comp.no_win) {
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, false, true, false};
            }
            if (!(dedup_enabled(2) && cone_turns == 3 && full_cone && forced < 0 &&
                  three_goal_verdict(attacker, true) != UnqueriedThreeCut))
                comp_pot = component_potential_analysis(attacker, remaining, /*attack_turn=*/true);
            if (comp_pot.no_win) {
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, true, false, false};
            }
        }
        if (comp_pot.filter_gains && checks.first() >= 0 && !comp_pot.live_gains.has(checks.first())) {
            ++stats->component_gains_pruned;
            dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
            return {INF_PN, 0, -1, true, false, false};
        }
        // Share only entries reached with the same search permissions.
        if (mode != AttackMode::Full && def_budget == 0 && !exact.empty()) {
            const uint64_t ex_key = hash ^ mix(0x1000000 + attacker * 4 + static_cast<int>(mode));
            const auto& ex = exact[ex_key & (ExactTableSize - 1)];
            if (ex.matches(ex_key, occupied)) {
                if (ex.proof && ex.proof->depth <= max_ply - depth) {
                    ++stats->exact_proof_hits;
                    const int ex_depth = ex.proof->depth;
                    dfpn_store(key, check, meta, remaining, 0, INF_PN, ex.proof->my_move, false, false, ex_depth, false, d4_frame);
                    return {0, INF_PN, ex.proof->my_move, false, true, false, ex_depth};
                }
                if (ex.failed_plies >= max_ply - depth && def_budget == 0) {
                    ++stats->tt_depth_hits;
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, false, d4_frame);
                    return {INF_PN, 0, -1, true, true, false};
                }
            }
        }

        // 2. Generate Attacker candidates with Proof-Cost Heuristic weights + 57.67 KB Base-3 LUT
        using Cand = DfpnCandidate;
        cands.clear();
        // Unopened quiet siblings with identical priors form an exact OR
        // aggregate: min(PN) == their prior, sum(DN) == their count.
        pending_sleep = pending_defense = pending_quiet = pending_att_dead = cur_root_threats = {};
        pending_sleep_count = pending_defense_count = pending_quiet_count = pending_att_dead_count = 0;
        quiet_unclassified = false;
        defender_fork_projection = false;
        const bool exact_three_gains = dedup_enabled(2) && full_cone && cone_turns == 3 &&
            forced < 0 && double_fours[attacker].empty() &&
            three_goal_verdict(attacker, true) != UnqueriedThreeCut;
        auto gains = (!exact_three_gains && (limited || (full_cone && cone_turns == 3)))
            ? bounded_gains(attacker, remaining) : legal;
        if (es_comp.has_losing_gains) {
            if (forced >= 0 && es_comp.losing_gains.has(forced)) {
                ++stats->es_component_gains_pruned;
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                return {INF_PN, 0, -1, false, true, false};
            }
            const int before = gains.count();
            gains.remove(es_comp.losing_gains);
            stats->es_component_gains_pruned += before - gains.count();
        }
        apply_comp_filter = comp_pot.filter_gains && forced < 0;
        if (apply_comp_filter) {
            const int before = gains.count();
            gains.intersect(comp_pot.live_gains);
            stats->component_gains_pruned += before - gains.count();
        }
        if (full_cone && forced < 0 && double_fours[attacker].empty()) {
            // A failed relaxed Maker-Breaker projection is a valid failure
            // in the bilateral game. Inactive gains are equivalent to pass
            // only in the projection, and survive if the pass can still win.
            if (cone_turns == 3) {
                gains = rank_three_gains(gains, attacker, remaining);
            } else if (cone_turns == 4) {
                gains = rank_four_gains(gains, attacker);
            } else if (cone_turns == 5 && gains.count() >= 16) {
                gains = rank_five_gains(gains, attacker);
            }
        }
        const bool filter_moves = limited || full_cone || apply_comp_filter || es_comp.has_losing_gains;
        Moves root_orbit = filter_moves ? gains : legal;
        if (mode==AttackMode::Full && depth==0 && forced<0 && !proof_guide) {
            const int before = root_orbit.count();
            root_orbit=distinct_attacks(root_orbit);
            stats->root_symmetry_prunes+=before-root_orbit.count();
        }
        if (filter_moves && (forced >= 0 ? !gains.has(forced) : gains.empty())) {
            ++stats->horizon_prunes;
            const bool cap = limited || full_cone || apply_comp_filter || mode != AttackMode::Full;
            dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, cap, false, 0, !cap, d4_frame);
            return {INF_PN, 0, -1, cap, !cap, false};
        }
        if (forced < 0) {
            cur_root_threats = moves[attacker][0];
            cur_root_threats.add(moves[attacker][1]);
            cur_root_threats.add(moves[attacker][2]);
            if (touched_out) touched_out->add(cur_root_threats);
        } else if (touched_out) {
            touched_out->set(forced);
        }

        if (forced >= 0) {
            if (mode==AttackMode::Full)
                return dfpn_unary(attacker,depth,max_ply,mode,th_pn,th_dn,def_budget,
                                  key,check,meta,forced,true,0,touched_out,d4_frame);
            cands.push_back({forced, 1, 1, false});
        } else {
            // Instant 3-ply double-four win check (strictly within max_ply -> zero extract drop!)
            auto four_gains = moves[attacker][1];
            if (filter_moves) four_gains.intersect(gains);
            if (depth==0) four_gains.intersect(root_orbit);
            auto fours = dfpn_ordered(four_gains, attacker, false);
            if (depth + 3 <= max_ply) {
                for (int m : fours) {
                    if (double_fours[attacker].has(m)) {
                        dfpn_store(key, check, meta, remaining, 0, INF_PN, m, false, false, 3, false, d4_frame);
                        return {0, INF_PN, m, false, false, false, 3};
                    }
                }
            }
            if (full_cone && !touched_out) {
                // Swap-simulation on *both* sides' reachable five windows.
                // A retained gain dominates all removed ones monotonically
                // under that swap; inert tempi are not assumed unnecessary.
                auto pool = depth == 0 ? root_orbit : gains;
                pool = bilateral_dominance_prune(pool, attacker, remaining, true);
                gains.intersect(pool);
                root_orbit.intersect(pool);
            }
            const auto opp_forks = forks(defender, moves[defender][1]);
            const auto tempo = mode == AttackMode::Full && !touched_out && opp_forks.first_fork < 0
                ? tempo_five(defender) : TempoFive{};
            const auto envelope = tempo.gain>=0 ? tempo_five_escape(tempo) : Moves{};
            Moves added_set;
            for (int m : fours) {
                if (full_cone && !gains.has(m)) continue;
                const uint32_t penalty=probe_vct_move_disproof(attacker,mode,m,cur_root_threats)?5u:0u;
                const uint32_t bits=endpoint_bits[attacker][m];
                const int block=bits ? m+endpoint_offsets[std::countr_zero(bits)] : -1;
                uint32_t prior=2;
                if (block>=0 && double_fours[defender].has(block)) prior=5;
                else if (block>=0 && moves[defender][1].has(block)) prior=3;
                else if (counts[attacker][0][m]>0 || (opp_forks.first_fork>=0 && opp_forks.proof_responses.has(m))) prior=1;
                cands.push_back({m,prior+penalty,1,false});
                added_set.set(m);
            }

            // Original sleeping-three split: only the LUT/geometry
            // super-set receives exact fork counts. All remaining legal
            // three-threat gains are still in the pending (6,1) bucket.
            auto threes = fast_three_candidates(attacker);
            threes.remove(moves[attacker][1]);
            if (filter_moves) threes.intersect(gains);
            if (depth==0) threes.intersect(root_orbit);
            if (opp_forks.first_fork >= 0) threes.intersect(opp_forks.proof_responses);
            const bool delta_threes = dedup_enabled(5) && delta_full_play;
            if (delta_threes) classify_delta(attacker);
            const int defender_four_gains = moves[defender][1].count();
            for (int m : dfpn_ordered(threes, attacker, false)) {
                const uint32_t penalty = probe_vct_move_disproof(attacker, mode, m, cur_root_threats) ? 5 : 0;
                bool has_fork = false;
                Moves common_cut;
                if (delta_threes) {
                    const auto& cached = three_delta[attacker].gains[m];
                    has_fork = cached.kind != 0;
                    common_cut = cached.common_cut;
                } else for_new_forks(attacker, m, [&](int follow, int, uint32_t ends) {
                    Moves cut;
                    cut.set(follow);
                    if (std::popcount(ends) == 2)
                        for (; ends; ends &= ends - 1)
                            cut.set(follow + endpoint_offsets[std::countr_zero(ends)]);
                    if (has_fork) common_cut.intersect(cut);
                    else { has_fork = true; common_cut = cut; }
                });
                if (!has_fork) continue;
                const auto& counters = moves[defender][1];
                const int remaining_counters = defender_four_gains - int(counters.has(m));
                if (common_cut.empty() && !remaining_counters && remaining >= 5) {
                    ++stats->double_three_axiom_wins;
                    dfpn_store(key, check, meta, remaining, 0, INF_PN, m, false, false, 5, false, d4_frame);
                    return {0, INF_PN, m, false, false, false, 5};
                }
                common_cut.add(counters);
                common_cut.clear(m);
                const auto pn = uint32_t(std::clamp(common_cut.count(), 1, 10));
                cands.push_back({m, penalty+pn, pn == 1 ? 1u : 2u, false});
                added_set.set(m);
            }
            if (mode == AttackMode::Hidden || mode == AttackMode::Full) {
                pending_sleep = moves[attacker][0];
                pending_sleep.remove(added_set);
                if (filter_moves) pending_sleep.intersect(gains);
                if (depth == 0) pending_sleep.intersect(root_orbit);
                if (opp_forks.first_fork >= 0) pending_sleep.intersect(opp_forks.proof_responses);
                if (tempo.gain>=0) pending_sleep.intersect(envelope);
                pending_sleep_count=pending_sleep.count();
                added_set.add(pending_sleep);
            }

            if (mode == AttackMode::Full) {
                pending_quiet = depth == 0 ? root_orbit : legal;
                if (filter_moves) pending_quiet.intersect(gains);
                pending_quiet.remove(added_set);
                // Exact permutation orbit; retain one legal tempo. No appeal
                // to replacing an inert tempo with an arbitrary active move.
                auto dead = dead_cells;
                dead.intersect(pending_quiet);
                if (dead.first() >= 0) dead.pop();
                pending_quiet.remove(dead);
                stats->dead_cell_prunes += dead.count();
                if (opp_forks.first_fork >= 0) {
                    const int before=pending_quiet.count();
                    pending_quiet.intersect(opp_forks.proof_responses);
                    stats->opp_fork_prunes+=before-pending_quiet.count();
                    defender_fork_projection=true;
                }
                if (tempo.gain>=0) {
                    pending_quiet.intersect(envelope);
                    defender_fork_projection=true;
                }
                if (!touched_out) {
                    const auto refuted = tempo_three_quiet_losses(attacker, pending_quiet);
                    pending_quiet.remove(refuted);
                    defender_fork_projection |= !refuted.empty();
                }
                pending_quiet_count=pending_quiet.count();
                quiet_unclassified = pending_quiet_count!=0;

            }

            // Cover Step 4 (opponent live/double-four) & Step 6 (opponent multi-three) defense counter-wins!
            if (mode != AttackMode::Full && def_budget > 0 && depth + 5 <= max_ply) {
                Moves single;
                auto pure_def = defensive_gains(attacker, false,
                    mode == AttackMode::Hidden ? &single : nullptr);
                for (auto& cand : cands) {
                    if ((pure_def.has(cand.move) || single.has(cand.move)) && !moves[attacker][1].has(cand.move)) cand.is_defense = true;
                }
                auto sleeping_defense = pending_sleep;
                sleeping_defense.intersect(pure_def);
                pending_sleep.remove(sleeping_defense);
                pending_sleep_count=pending_sleep.count();
                pure_def.remove(added_set);
                pure_def.add(sleeping_defense);
                if (filter_moves) pure_def.intersect(gains);
                if (depth == 0) pure_def.intersect(root_orbit);
                for (int m : dfpn_ordered(pure_def, attacker, true))
                    cands.push_back({m, opp_forks.first_fork >= 0 ? 4u : 5u, 1, true});
                auto sleeping_single = pending_sleep;
                sleeping_single.intersect(single);
                pending_sleep.remove(sleeping_single);
                pending_sleep_count = pending_sleep.count();
                single.remove(added_set);
                single.add(sleeping_single);
                single.remove(pure_def);
                if (filter_moves) single.intersect(gains);
                if (depth == 0) single.intersect(root_orbit);
                for (int m : dfpn_ordered(single, attacker, true))
                    cands.push_back({m, 7u, 1u, true});
            }
        }

        if (cands.empty() && !pending_sleep_count && !pending_defense_count && !pending_quiet_count && !pending_att_dead_count) {
            dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, limited || full_cone || apply_comp_filter || mode != AttackMode::Full, false, 0, defender_fork_projection && !limited && !full_cone && !apply_comp_filter, d4_frame);
            return {INF_PN, 0, -1, limited || full_cone || apply_comp_filter || mode != AttackMode::Full, defender_fork_projection, false};
        }
        if (proof_guide && guide_evaluations > 0 && cands.size() > 1 && depth <= 8 &&
            Clock::now() < deadline) {
            --guide_evaluations;
            const auto prediction = proof_guide({grid.data(), size_t(cells)}, attacker == 0 ? 1 : -1);
            if (prediction.policy.size() != size_t(cells) || !std::isfinite(prediction.win_probability))
                throw std::invalid_argument("invalid proof guidance");
            const float win = std::clamp(prediction.win_probability, 0.0f, 1.0f);
            float largest = 1e-6f;
            for (const auto& cand : cands) {
                const float p = prediction.policy[cand.move];
                if (!std::isfinite(p) || p < 0) throw std::invalid_argument("invalid guided policy");
                largest = std::max(largest, p);
            }
            for (auto& cand : cands) {
                const float relative = prediction.policy[cand.move] / largest;
                cand.init_pn += uint32_t(std::lround(5 * (1 - relative) + 3 * (1 - win)));
                cand.init_dn += uint32_t(std::lround(3 * relative + 3 * win));
            }
        }


        // Seed from transpositions once. A sibling cannot be reached from a
        // child's subtree because every edge adds a stone. Keep search results
        // on the stack even if another descendant evicts their TT slots.
        auto& children = child_store;
        DfpnColumn<&DfpnChildState::pn> c_pn{children};
        DfpnColumn<&DfpnChildState::dn> c_dn{children};
        DfpnColumn<&DfpnChildState::cap> c_cap{children};
        DfpnColumn<&DfpnChildState::depth> c_depth{children};
        DfpnColumn<&DfpnChildState::key> child_keys{children};
        DfpnColumn<&DfpnChildState::meta> child_metas{children};
        DfpnColumn<&DfpnChildState::check> child_checks{children};
        detail::DfpnDelta<INF_PN> delta;
        bool any_tt = defender_fork_projection; // do not generalize the disproof via a local memo
        const uint8_t attack_meta=dfpn_meta(mode,false,def_budget,false);
        const uint8_t defense_meta=dfpn_meta(mode,false,after_defense(def_budget),true);
        const uint64_t attack_seed=dfpn_key(hash,attacker,attack_meta);
        const uint64_t defense_seed=dfpn_key(hash,attacker,defense_meta);
        const auto attack_check_seed = dfpn_check(hash2,attacker,attack_meta);
        const auto defense_check_seed = dfpn_check(hash2,attacker,defense_meta);
        auto seed = [&](const DfpnCandidate& cand) {
            const uint8_t child_meta = cand.is_defense ? defense_meta : attack_meta;
            const auto [child_key, child_check, child_frame] = d4_active
                ? child_dfpn_key(cand.move, attacker, attacker, child_meta)
                : DfpnKeyInfo{(cand.is_defense ? defense_seed : attack_seed) ^ placement_keys[cand.move][attacker],
                              (cand.is_defense ? defense_check_seed : attack_check_seed) ^ placement_keys2[cand.move][attacker], 0};
            DfpnEntry cached;
            if (dfpn_lookup(child_key, child_check, child_meta, remaining - 1, cached, false, cand.move, attacker, false, child_frame)) {
                DfpnChildState st{child_key,child_check,cached.pn,cached.dn,cached.proved_plies,uint8_t(cached.flags&1),child_meta};
                st.frame = child_frame;
                children.push_back(st);
                any_tt |= cached.dn == 0;
            } else {
                DfpnChildState st{child_key,child_check,cand.init_pn,cand.init_dn,0,0,child_meta};
                st.frame = child_frame;
                children.push_back(st);
            }
            delta.sync_append(c_pn,c_dn,c_cap);
        };

            children.clear();
            for (const auto& cand : cands) seed(cand);



        int best_move = cands.empty() ? legal.first() : cands.front().move;
        bool best_is_def = !cands.empty() && cands.front().is_defense;

        uint64_t revision_seen=UINT64_MAX;
        uint64_t next_refresh = stats->total_nodes + 96;
        uint32_t last_pn = 1, last_dn = 1;
        while (!stopped) {
            // Cache a stamp taken *before* a scan: publication concurrent
            // with the scan invalidates our next iteration, never forgotten.
            uint64_t revision=revision_seen;
            if(parallel_dfpn)
                revision=parallel_dfpn->terminal_revision[remaining-1].load(std::memory_order_acquire);

            if (adaptive_dfpn() && (revision != revision_seen || stats->total_nodes >= next_refresh)) {
                revision_seen = revision;
                const bool terminal_only = stats->total_nodes < next_refresh;
                if (!terminal_only) next_refresh = stats->total_nodes + 96;
                refresh_dfpn_children<true>(children, remaining - 1, attacker,
                    [&](size_t i) { return cands[i].move; }, delta, any_tt, terminal_only);
            } else if (parallel_dfpn && revision!=revision_seen) {
                revision_seen=revision;
                for (size_t i = 0; i < child_keys.size(); ++i) {
                    if (c_pn[i] == 0 || c_dn[i] == 0 ||
                        !parallel_dfpn->possibly_cached(child_keys[i], true)) continue;
                    DfpnEntry e;
                    if (dfpn_lookup(child_keys[i], child_checks[i], child_metas[i], remaining - 1, e,true,cands[i].move,attacker,false,children[i].frame) &&
                        (e.pn == 0 || e.dn == 0)) {
                        delta.replace(i,e.pn,e.dn,(e.flags & 1u)!=0,c_pn,c_dn,c_cap);
                        c_depth[i] = e.proved_plies;
                        any_tt |= e.dn == 0;
                    }
                }
            }
            const auto cached_sum = delta.summary(c_pn,c_dn);
            uint32_t min_pn = cached_sum.first, second_pn = cached_sum.second;
            const uint64_t sum_dn = cached_sum.sum + pending_sleep_count + pending_defense_count + pending_quiet_count + pending_att_dead_count;
            int best_i = int(cached_sum.best);
            const bool any_cap = cached_sum.any_cap;

            Moves* pending=nullptr;
            int* pending_n=nullptr;
            auto aggregate=[&](Moves& cells,int& n,uint32_t prior) {
                if(!n)return;
                if(prior<min_pn){
                    second_pn=n>=2?prior:min_pn;
                    min_pn=prior;
                    pending=&cells;pending_n=&n;
                }else if(prior<second_pn)second_pn=prior;
            };
            aggregate(pending_sleep,pending_sleep_count,6u);
            if(quiet_unclassified) {
                // All unopened quiet children have DN=1. Depending on
                // the defensive classification their lowest PN is 12 or 48.
                // Don't calculate the partition if both bounds yield the
                // same minimum, selected explicit child, and *effective*
                // recursive threshold (or the node already returns).
                auto limit=[&](uint32_t s){
                    const auto wide = uint64_t(s) + std::max<uint32_t>(1u,s>>2);
                    return std::min(th_pn,uint32_t(std::min<uint64_t>(INF_PN,wide)));
                };
                const bool terminal = min_pn==0 || sum_dn==0 || min_pn>=th_pn
                    || std::min<uint64_t>(INF_PN,sum_dn)>=th_dn;
                if(min_pn<=12u &&
                    (terminal || limit(std::min(second_pn,12u))==limit(std::min(second_pn,96u)))) {
                    // Group remains unsplit. The conservative internal second
                    // value yields the exact same clipped child threshold.
                    second_pn=std::min(second_pn,12u);
                } else {
                    pending_defense = defensive_gains(attacker, true);
                    pending_defense.intersect(pending_quiet);
                    pending_quiet.remove(pending_defense);
                    pending_defense_count=pending_defense.count();
                    auto scan=pending_quiet;
                    for (int m;(m=scan.pop())>=0;) if (!cell_has_live_window(attacker,m)) {
                        pending_quiet.clear(m);
                        pending_att_dead.set(m);
                    }
                    pending_quiet_count=pending_quiet.count();
                    pending_att_dead_count=pending_att_dead.count();
                    quiet_unclassified=false;
                }
            }

            if(!quiet_unclassified){
                aggregate(pending_defense,pending_defense_count,12u);
                aggregate(pending_quiet,pending_quiet_count,48u);
                aggregate(pending_att_dead,pending_att_dead_count,96u);
            }
            const uint32_t clamped_dn = uint32_t(std::min<uint64_t>(INF_PN, sum_dn));
            best_move = pending ? pending->first() : cands[best_i].move;
            best_is_def = !pending && cands[best_i].is_defense;

            last_pn = min_pn; last_dn = clamped_dn;
            if (min_pn == 0 || clamped_dn == 0 || min_pn >= th_pn || clamped_dn >= th_dn) {
                const int win_plies = min_pn == 0 ? 1 + c_depth[best_i] : 0;
                const bool exact_dis = (mode == AttackMode::Full && clamped_dn == 0);
                const bool out_cap = any_cap || limited || full_cone || apply_comp_filter || exact_dis;
                dfpn_store(key, check, meta, remaining, min_pn, clamped_dn, best_move, out_cap, best_is_def, win_plies, exact_dis, d4_frame);

                return {min_pn, clamped_dn, best_move, out_cap, any_tt, best_is_def, win_plies};
            }
            if(pending){

                const bool defensive = pending == &pending_defense;
                auto& ordering = defensive ? order_defense : pending == &pending_sleep ? order_sleep :
                                 pending == &pending_quiet ? order_quiet : order_att_dead;
                cands.push_back({ordering.pop(*this, *pending, attacker, defensive),min_pn,1u,false});
                --*pending_n;
                seed(cands.back());
                if (Clock::now() >= deadline) {
                    dfpn_exit = detail::DfpnExit::Deadline;
                    stopped = true;
                }
                continue;
            }


            uint64_t work = 0;
            if (adaptive_dfpn()) {
                const uint16_t pending_total = uint16_t(pending_sleep_count + pending_defense_count +
                                                        pending_quiet_count + pending_att_dead_count);
                uint16_t open_sib = pending_total;
                for (unsigned i = 0; i < children.size(); ++i) open_sib += (c_pn[i] != 0 && c_dn[i] != 0);
                const uint16_t total_sib = uint16_t(children.size()) + pending_total;
                const auto selected = schedule_child(children, best_i, true, th_pn, clamped_dn < min_pn,
                                                     remaining, open_sib, total_sib);
                best_i = selected.index;
                work = selected.work;
                best_move = cands[best_i].move; best_is_def = cands[best_i].is_defense;
            } else if (parallel_dfpn && dfpn_helper && parallel_dfpn->busy(child_keys[best_i])) {
                // Only diversify among tied true DFPN minima. Virtual effort
                // does not reprice a quiet group or alter recursion thresholds.
                unsigned busy_best = parallel_dfpn->busy(child_keys[best_i]);
                delta.tied(c_pn,c_pn[best_i],[&](unsigned i) {
                    if (c_dn[i] == 0) return true;
                    const unsigned busy = parallel_dfpn->busy(child_keys[i]);
                    if (busy < busy_best) { best_i = int(i); busy_best = busy; }
                    return busy_best != 0;
                });
                best_move = cands[best_i].move; best_is_def = cands[best_i].is_defense;
            }

            if (parallel_dfpn) ++stats->dfpn_shared_reservations;
            ParallelDfpn::Reservation reservation(parallel_dfpn, parallel_dfpn ? child_keys[best_i] : 0);
            const uint32_t inflated = detail::DfpnWork::threshold(second_pn, INF_PN, work != 0);
            const uint32_t child_th_pn = std::min(th_pn,
                work ? std::max(inflated, c_pn[best_i] + 1) : inflated);
            const uint32_t child_th_dn = (th_dn >= INF_PN)
                ? INF_PN
                : uint32_t(std::min<uint64_t>(INF_PN, uint64_t(th_dn) - clamped_dn + c_dn[best_i]));

            const int next_db = best_is_def ? after_defense(def_budget) : def_budget;
            move_touched = {};
            move_touched.set(best_move);
            const bool track_local = (forced < 0 && !best_is_def && depth <= 6 &&
                                      !parallel_dfpn && !shared_vct_disproofs && mode != AttackMode::Full);
            DfpnResult child;
            {
                const uint64_t before = stats->total_nodes;
                DfpnSlice slice(*this, work);
                ScopedMove play(*this, best_move, attacker);
                child = dfpn_and(attacker, depth + 1, max_ply, mode, child_th_pn, child_th_dn,
                                 next_db, best_is_def, (track_local || touched_out) ? &move_touched : nullptr);
                if (adaptive_dfpn()) observe_dfpn_child(children[best_i], child, true, work, before, remaining);
                if (dfpn_exit == detail::DfpnExit::Yield && work) ++stats->dfpn_yields;
            }
            if (stopped && !child.partial) break;
            if (touched_out) touched_out->add(move_touched);
            if (child.used_tt) any_tt = true;
            delta.replace(best_i,child.pn,child.dn,child.hit_depth_cap,c_pn,c_dn,c_cap);
            c_depth[best_i] = child.proved_plies;
            if (track_local && !stopped && child.dn == 0 && !child.hit_depth_cap && !child.used_tt) {
                learn_vct_move_disproof(attacker, mode, best_move, move_touched, cur_root_threats);
            }
        }

        return yield_dfpn(key, check, meta, remaining, last_pn, last_dn, best_move, best_is_def, d4_frame);
    }

auto GeniusPastimeSolver::Impl::dfpn_and(int attacker, int depth, int max_ply, AttackMode mode,
                        uint32_t th_pn, uint32_t th_dn, int def_budget,
                        bool was_defense, Moves* touched_out) -> DfpnResult {
        ++stats->dfpn_nodes;
        if (!tick(depth)) return {1, 1, -1, true, true, false};

        const int defender = 1 - attacker;
        const int remaining = max_ply - depth;
        const uint8_t meta = dfpn_meta(mode, false, def_budget, was_defense);
        DfpnAttempt attempt(*this);
        const auto [key, check, d4_frame] = current_dfpn_key(attacker, meta);

        if (adaptive_dfpn()) {
            DfpnEntry cached;
            if (dfpn_lookup(key, check, meta, remaining, cached, false, -1, -1, false, d4_frame) &&
                (cached.pn == 0 || (cached.dn == 0 && (cached.flags & 4u))))
                return {cached.pn, cached.dn, cached.best_move, (cached.flags & 1u) != 0,
                        true, (cached.flags & 2u) != 0, cached.proved_plies};
        }
        if (legal.first() < 0 || moves[defender][2].first() >= 0) {
            if (touched_out) touched_out->add(moves[defender][2]);
            dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
            return {INF_PN, 0, -1, false, false, false};
        }
        const auto& wins = moves[attacker][2];
        if (remaining < (wins.empty() ? 4 : 2)) {
            dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, false, d4_frame);
            return {INF_PN, 0, -1, true, false, false};
        }

        auto lease = dfpn_and_frames.borrow();
        auto& [children, ordered_replies, replies, priority, pending_forcing, pending_other,
               defender_threes, order_forcing, order_other] = lease.frame;
        order_forcing.cursor = order_other.cursor = 0;
        replies = priority = {};
        int omitted_win_plies = 0;
        if (wins.multiple()) {
            dfpn_store(key, check, meta, remaining, 0, INF_PN, -1, false, false, 2, false, d4_frame);
            return {0, INF_PN, -1, false, false, false, 2};
        }
        const auto* plan_version = adaptive_dfpn() && ledger && mode == AttackMode::Full &&
            wins.empty() && remaining >= 6 ? &ledger->shards[(support_key(attacker, mode) >> 17) & 63].plan_version : nullptr;
        uint32_t plan_seen = plan_version ? plan_version->load(std::memory_order_acquire) : 0;
        int n_forcing = 0, n_other = 0;
        int best_es_cut = -1;

        if (!wins.empty()) {
            replies.set(wins.first());
            omitted_win_plies = 2;
        } else {
            if (const int df=double_fours[defender].first(); df>=0) {
                ++stats->def_double_four_prunes;
                dfpn_store(key, check, meta, remaining, INF_PN, 0, df, false, false, 0, true, d4_frame);
                return {INF_PN, 0, df, false, true, false};
            }
            if (mode == AttackMode::Full && !touched_out) {
                const auto k=tempo_five(defender);
                if (k.gain>=0) {
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, k.gain, false, false, 0, true, d4_frame);
                    return {INF_PN, 0, k.gain, false, true, false};
                }
            }
            if (!expensive_work_available()) return {1, 1, -1, true, true, false};
            if (adaptive_dfpn() && detail::dfpn_feature_enabled(detail::FeaturePrunerUtility)) {
                // Tier 0: always-on O(1) horizon-free axioms.
                if (live_windows[attacker] <= 0) {
                    ++stats->unilateral_dead_prunes;
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, false, true, false};
                }
                if (es_window_disproof(attacker, false)) {
                    ++stats->es_horizon_free_prunes;
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, false, true, false};
                }
                const int legal_n = legal.count();
                const unsigned reg = detail::PrunerBandit::regime(false, remaining, legal_n);
                auto run_pruner = [&](detail::PrunerId id, auto&& body) -> bool {
                    bool sample = false;
                    if (!pruner_bandit.should_run(reg, id, dfpn_urgent, sample)) {
                        ++stats->pruner_skips;
                        return false;
                    }
                    const auto t0 = sample ? Clock::now() : Clock::time_point{};
                    const bool hit = body();
                    uint32_t cost_10ns = 0;
                    if (sample) {
                        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - t0).count();
                        cost_10ns = uint32_t(std::max<int64_t>(4, ns / 10));
                    }
                    pruner_bandit.observe(reg, id, hit, false, remaining, legal_n, cost_10ns);
                    return hit;
                };

                if (!(dedup_enabled(3) && remaining / 2 == 4) && certify_no_win(attacker, remaining, /*attack_turn=*/false)) {
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, true, false, false};
                }
                if (!dedup_enabled(1) && has_window_refutation(attacker, remaining)) {
                    ++stats->window_cut_prunes;
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, true, false, false};
                }
                // Group A (horizon-free): sort applicable pruners by live utility.
                std::array<std::pair<uint32_t, detail::PrunerId>, 3> hf_order;
                int hf_count = 0;
                if (moves[attacker][2].empty() && moves[attacker][1].empty() && !moves[defender][0].empty())
                    hf_order[hf_count++] = {pruner_bandit.utility(reg, detail::PrunerId::DefDoubleThree),
                                            detail::PrunerId::DefDoubleThree};
                if (live_windows[attacker] <= 160 && legal_n <= 64)
                    hf_order[hf_count++] = {pruner_bandit.utility(reg, detail::PrunerId::ComponentEs),
                                            detail::PrunerId::ComponentEs};
                if (!dedup_enabled(4) && live_windows[attacker] <= 20 && legal_n <= 36)
                    hf_order[hf_count++] = {pruner_bandit.utility(reg, detail::PrunerId::HorizonPairing),
                                            detail::PrunerId::HorizonPairing};
                for (int i = 1; i < hf_count; ++i)
                    for (int j = i; j > 0 && hf_order[j].first > hf_order[j - 1].first; --j)
                        std::swap(hf_order[j], hf_order[j - 1]);
                for (int i = 0; i < hf_count; ++i) {
                    const auto id = hf_order[i].second;
                    const bool hit = run_pruner(id, [&]() -> bool {
                        if (id == detail::PrunerId::DefDoubleThree) return def_double_three_disproof(attacker);
                        if (id == detail::PrunerId::ComponentEs) return component_es_horizon_free(attacker, false).no_win;
                        return exact_pairing_disproof(attacker);
                    });
                    if (hit) {
                        dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                        return {INF_PN, 0, -1, false, true, false};
                    }
                }

                // Group B (horizon-bounded): cheap potential/window cut first, then utility-ordered heavy pruners.
                const int att_turns = remaining / 2;
                const bool can_three = att_turns == 3 && eligible_windows(attacker, 0) <= ThreeGoalCapacity;
                const bool can_cpot = att_turns == 3 || att_turns == 4;
                const bool three_first = can_three && (!can_cpot ||
                    pruner_bandit.utility(reg, detail::PrunerId::ThreeGoal) >=
                    pruner_bandit.utility(reg, detail::PrunerId::ComponentPot));
                auto try_three = [&]() -> bool {
                    return can_three && run_pruner(detail::PrunerId::ThreeGoal, [&] {
                        const bool h = three_goal_verdict(attacker, false) >= PassThreeCut;
                        if (h) ++stats->rank_three_prunes;
                        return h;
                    });
                };
                auto try_cpot = [&]() -> bool {
                    if (dedup_enabled(3) && att_turns == 4)
                        return component_potential_analysis(attacker, remaining, false).no_win;
                    if (dedup_enabled(2) && can_three &&
                        three_goal_verdict(attacker, false) != UnqueriedThreeCut)
                        return rank_three_refutation(attacker, remaining);
                    return can_cpot && run_pruner(detail::PrunerId::ComponentPot, [&] {
                        return component_potential_analysis(attacker, remaining, /*attack_turn=*/false).no_win;
                    });
                };
                if (three_first ? (try_three() || try_cpot()) : (try_cpot() || try_three())) {
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, true, false, false};
                }
            } else {
                if (def_double_three_disproof(attacker)) {
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, false, true, false};
                }
                if (horizon_free_pairing_disproof(attacker, false)) {
                    dfpn_store(key,check,meta,remaining,INF_PN,0,-1,false,false,0,true,d4_frame);
                    return {INF_PN,0,-1,false,true,false};
                }
                if (!(dedup_enabled(3) && remaining / 2 == 4) && certify_no_win(attacker, remaining, /*attack_turn=*/false)) {
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, true, false, false};
                }
                if (component_potential_analysis(attacker, remaining, /*attack_turn=*/false).no_win) {
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, true, false, false};
                }
                if (!dedup_enabled(1) && has_window_refutation(attacker, remaining)) {
                    ++stats->window_cut_prunes;
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, true, false, false};
                }
                if (remaining/2 == 3 && three_goal_verdict(attacker, false) >= PassThreeCut) {
                    ++stats->rank_three_prunes;
                    dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                    return {INF_PN, 0, -1, true, false, false};
                }
            }
            const auto threat = forks(attacker, moves[attacker][1]);
            if (threat.first_fork >= 0) {
                replies = threat.proof_responses;
                replies.add(moves[defender][1]);
                omitted_win_plies = 4;
                if (replies.empty()) {
                    dfpn_store(key, check, meta, remaining, 0, INF_PN, -1, false, false, 4, false, d4_frame);
                    return {0, INF_PN, -1, false, false, false, 4};
                }
            } else if (const auto plan = mode == AttackMode::Full || mode == AttackMode::Hidden
                          ? ((mode==AttackMode::Hidden || (legal.count()>16 && th_dn>=2))
                              ? try_support_plan(attacker,remaining,mode)
                              : support_plan(attacker,remaining,mode)) : std::nullopt) {
                replies=plan->replies;
                if (touched_out) touched_out->add(legal);
                omitted_win_plies=1+plan->proof->depth;
                if (replies.empty()) {
                    dfpn_store(key,check,meta,remaining,0,INF_PN,-1,false,false,omitted_win_plies,false,d4_frame);
                    return {0,INF_PN,-1,false,false,false,omitted_win_plies};
                }
            } else if (mode == AttackMode::Full) {
                if (stopped) return {1,1,-1,true,true,false};
                replies = legal;
                auto dead = dead_cells;
                if (dead.first() >= 0) dead.pop();
                replies.remove(dead);
                stats->dead_cell_prunes += dead.count();
            } else if ((mode == AttackMode::Hidden || was_defense) && depth + 5 <= max_ply) {
                // Nested null-move VCF (Hidden/defense) and bounded null-move VCT (after pure defense)
                const int saved_cap = root_cap;
                const int vcf_lim = max_ply - depth - 1;
                Proof latent;
                bool latent_is_vct = false;
                if (!moves[attacker][1].empty() && vcf_lim >= 3) {
                    root_cap = vcf_lim;
                    latent = attack(attacker, vcf_lim, AttackMode::Vcf, true);
                }
                if (!latent && (was_defense || (mode == AttackMode::Hidden &&
                    (!moves[attacker][1].empty() || !fast_three_candidates(attacker).empty())))) {
                    const int vct_lim = max_ply - depth - 1;
                    if (vct_lim >= 5) {
                        root_cap = vct_lim;
                        latent = attack(attacker, vct_lim, AttackMode::Vct, true);
                        latent_is_vct = bool(latent);
                    }
                }
                root_cap = saved_cap;
                if (latent) {
                    if (!latent_is_vct && Clock::now() < hard_deadline) remember_lemma(latent, attacker);
                    if (latent_is_vct) {
                        if (auto zone_p = certified_vct_zone(latent, attacker, remaining, replies);
                            zone_p && publish_support_plan(attacker, remaining, mode, replies, zone_p)) {
                            ++stats->vct_transfer_hits;
                            omitted_win_plies = 1 + zone_p->depth;
                            if (replies.empty()) {
                                dfpn_store(key, check, meta, remaining, 0, INF_PN, -1, false, false, omitted_win_plies, false, d4_frame);
                                return {0, INF_PN, -1, false, false, false, omitted_win_plies};
                            }
                        } else {
                            vct_footprint(latent, attacker, priority);
                            priority.intersect(legal);
                            replies = legal;
                        }
                    } else if (verified_vcf_replies(latent, attacker, remaining, replies)) {
                        replies.intersect(legal);
                        ++stats->vcf_transfer_hits;
                        omitted_win_plies = 1 + latent->depth;
                        if (replies.empty()) {
                            dfpn_store(key, check, meta, remaining, 0, INF_PN, -1, false, false, omitted_win_plies, false, d4_frame);
                            return {0, INF_PN, -1, false, false, false, omitted_win_plies};
                        }
                    } else {
                        replies = legal;
                    }
                } else if (was_defense) {
                    if (rank_three_refutation(attacker, remaining)) {
                        dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, true, false, 0, true, d4_frame);
                        return {INF_PN, 0, -1, true, false, false};
                    }
                    replies = legal;
                } else {
                    // Nested VCF/VCT is selective: its failure is not a full-position disproof.
                    return {INF_PN, 0, -1, true, true, false};
                }
            } else {
                dfpn_store(key, check, meta, remaining, INF_PN, 0, -1, false, false, 0, false, d4_frame);
                return {INF_PN, 0, -1, false, false, false};
            }
        }
        if (touched_out) {
            touched_out->add(replies);
            touched_out->add(moves[defender][1]);
        }

        if(mode==AttackMode::Full && replies.first()>=0 && !replies.multiple())
            return dfpn_unary(attacker,depth,max_ply,mode,th_pn,th_dn,def_budget,
                              key,check,meta,replies.first(),false,omitted_win_plies,touched_out,d4_frame);
        pending_forcing = pending_other = defender_threes = {};
        if(mode==AttackMode::Full && replies.count()>24){
            auto hot=moves[attacker][1];
            defender_threes = fast_three_candidates(defender);
            hot.add(moves[defender][1]); hot.add(defender_threes);
            hot.add(priority); hot.intersect(replies);
            // 范式四：将贪心 Erdős-Selfridge 最大截断点提入 hot 队列优先试探否证
            auto cut_pool = moves[attacker][1];
            cut_pool.add(moves[attacker][0]);
            cut_pool.intersect(replies);
            int best_cut_score = 0;
            for (int m; (m = cut_pool.pop()) >= 0;) {
                const int sc = 8 * counts[attacker][1][m] + 4 * counts[attacker][0][m] + 2 * counts[defender][1][m];
                if (sc > best_cut_score) { best_cut_score = sc; best_es_cut = m; }
            }
            if (best_es_cut >= 0) hot.set(best_es_cut);
            auto deferred=replies; deferred.remove(hot);
            pending_forcing=deferred; pending_forcing.intersect(moves[attacker][0]);
            pending_other=deferred; pending_other.remove(pending_forcing);
            n_forcing=pending_forcing.count(); n_other=pending_other.count();
            replies=hot;
        }

        ordered_replies = dfpn_ordered(replies, defender, true);
        if (!priority.empty())
            std::stable_partition(ordered_replies.begin(), ordered_replies.end(), [&](int m) { return priority.has(m); });

        DfpnColumn<&DfpnChildState::pn> c_pn{children};
        DfpnColumn<&DfpnChildState::dn> c_dn{children};
        DfpnColumn<&DfpnChildState::cap> c_cap{children};
        DfpnColumn<&DfpnChildState::depth> c_depth{children};
        const uint8_t child_meta = dfpn_meta(mode, true, def_budget, false);
        DfpnColumn<&DfpnChildState::key> child_keys{children};
        DfpnColumn<&DfpnChildState::meta> child_metas{children};
        DfpnColumn<&DfpnChildState::check> child_checks{children};
        detail::DfpnDelta<INF_PN> delta;
        bool any_tt = false;
        const uint64_t reply_seed=dfpn_key(hash,attacker,child_meta);
        const auto reply_check_seed=dfpn_check(hash2,attacker,child_meta);
        auto seed=[&](int reply){
            const auto [child_key, child_check, child_frame] = d4_active
                ? child_dfpn_key(reply, defender, attacker, child_meta)
                : DfpnKeyInfo{reply_seed ^ placement_keys[reply][defender],
                              reply_check_seed ^ placement_keys2[reply][defender], 0};
            DfpnEntry cached;
            if (dfpn_lookup(child_key, child_check, child_meta, remaining - 1, cached, false, reply, defender, false, child_frame)) {
                DfpnChildState st{child_key,child_check,cached.pn,cached.dn,cached.proved_plies,uint8_t(cached.flags&1),child_meta};
                st.frame = child_frame;
                children.push_back(st);
                any_tt |= cached.dn == 0;
            } else {
                const bool sharp_refute = moves[defender][1].has(reply) || reply == best_es_cut ||
                    (moves[attacker][1].empty() && defender_threes.has(reply));
                const uint32_t init_dn = sharp_refute ? 1u : (mode==AttackMode::Full && !moves[attacker][0].has(reply) ? 3u : 2u);
                DfpnChildState st{child_key,child_check,1,init_dn,0,0,child_meta};
                st.frame = child_frame;
                children.push_back(st);
            }
            delta.sync_append(c_dn,c_pn,c_cap);
        };

            children.clear();
            for (int r : ordered_replies) seed(r);

        int best_reply=ordered_replies.empty()?legal.first():ordered_replies.front();
        int retroactive_attempts=0;
        auto apply_plan = [&](const Moves& support, const Proof& proof) {
            if (touched_out) touched_out->add(legal);
            auto shrink = [&](Moves& bucket, int& count) {
                const int before = count;
                bucket.intersect(support);
                count = bucket.count();
                return before - count;
            };
            uint64_t pruned = shrink(pending_forcing, n_forcing) + shrink(pending_other, n_other);
            for (size_t i = 0; i < ordered_replies.size(); ++i) {
                if (c_pn[i] && !support.has(ordered_replies[i])) {
                    delta.replace(unsigned(i), INF_PN, 0, false, c_dn, c_pn, c_cap);
                    c_depth[i] = proof->depth;
                    ++pruned;
                }
            }
            omitted_win_plies = 1 + proof->depth;
            if (pruned) {
                ++stats->retroactive_support_hits;
                stats->retroactive_replies_pruned += pruned;
            }
        };

        uint64_t revision_seen=UINT64_MAX;
        uint64_t next_refresh = stats->total_nodes + 96;
        uint32_t last_pn = 1, last_dn = 1;
        while (!stopped) {
            // Cache a stamp taken *before* a scan: publication concurrent
            // with the scan invalidates our next iteration, never forgotten.
            uint64_t revision=revision_seen;
            if(parallel_dfpn)
                revision=parallel_dfpn->terminal_revision[remaining-1].load(std::memory_order_acquire);

            if (adaptive_dfpn() && (revision != revision_seen || stats->total_nodes >= next_refresh)) {
                revision_seen = revision;
                const bool terminal_only = stats->total_nodes < next_refresh;
                if (!terminal_only) next_refresh = stats->total_nodes + 96;
                refresh_dfpn_children<false>(children, remaining - 1, defender,
                    [&](size_t i) { return ordered_replies[i]; }, delta, any_tt, terminal_only);
            } else if (parallel_dfpn && revision!=revision_seen) {
                revision_seen=revision;
                for (size_t i = 0; i < child_keys.size(); ++i) {
                    if (c_pn[i] == 0 || c_dn[i] == 0 ||
                        !parallel_dfpn->possibly_cached(child_keys[i], true)) continue;
                    DfpnEntry e;
                    if (dfpn_lookup(child_keys[i], child_checks[i], child_metas[i], remaining - 1, e,true,ordered_replies[i],defender,false,children[i].frame) &&
                        (e.pn == 0 || e.dn == 0)) {
                        delta.replace(i,e.dn,e.pn,(e.flags & 1u)!=0,c_dn,c_pn,c_cap);
                        c_depth[i] = e.proved_plies;
                        any_tt |= e.dn == 0;
                    }
                }
            }
            if (plan_version && !omitted_win_plies) {
                const auto version = plan_version->load(std::memory_order_acquire);
                if (version != plan_seen) {
                    plan_seen = version;
                    if (const auto plan = support_plan(attacker, remaining, mode))
                        apply_plan(plan->replies, plan->proof);
                }
            }
            const auto cached_sum = delta.summary(c_dn,c_pn);
            uint32_t min_dn = cached_sum.first, second_dn = cached_sum.second;
            const uint64_t sum_pn = cached_sum.sum + n_forcing+n_other;
            int best_i = int(cached_sum.best);
            const bool any_cap = cached_sum.any_cap;

            Moves* pending=nullptr;
            int* np=nullptr;
            auto aggregate=[&](Moves& moves,int& n,uint32_t prior){
                if(!n)return;
                if(prior<min_dn){second_dn=n>=2?prior:min_dn;min_dn=prior;pending=&moves;np=&n;}
                else if(prior<second_dn)second_dn=prior;
            };
            aggregate(pending_forcing,n_forcing,2u);
            aggregate(pending_other,n_other,3u);
            const uint32_t clamped_pn = uint32_t(std::min<uint64_t>(INF_PN, sum_pn));
            // A parallel support plan can close every deferred reply
            // before any explicit child exists. Its proof, not index -1,
            // supplies the terminal value for that empty AND frontier.
            best_reply = pending ? pending->first() : detail::dfpn_child_move_or_none(ordered_replies, best_i);
            if (best_reply < 0 && (clamped_pn != 0 || omitted_win_plies == 0))
                return {1, 1, -1, true, any_tt, false};

            last_pn = clamped_pn; last_dn = min_dn;
            if (clamped_pn == 0 || min_dn == 0 || clamped_pn >= th_pn || min_dn >= th_dn) {
                int win_plies = 0;
                if (clamped_pn == 0) {
                    int max_d = 0;
                    for (const auto& d : children) max_d = std::max(max_d, int(d.depth));
                    win_plies = std::max(omitted_win_plies, 1 + max_d);
                }
                const bool exact_dis = (mode == AttackMode::Full && min_dn == 0);
                const bool out_cap = exact_dis || ((min_dn == 0) ? (c_cap[best_i] != 0) : any_cap);
                dfpn_store(key, check, meta, remaining, clamped_pn, min_dn, best_reply, out_cap, false, win_plies, exact_dis, d4_frame);

                return {clamped_pn, min_dn, best_reply, out_cap, any_tt, false, win_plies};
            }
            if(pending){
                auto& ordering = pending == &pending_forcing ? order_forcing : order_other;
                const int m=ordering.pop(*this, *pending, defender, true);
                --*np;

                ordered_replies.push_back(m);
                seed(m);
                if (Clock::now() >= deadline) {
                    dfpn_exit = detail::DfpnExit::Deadline;
                    stopped = true;
                }
                continue;
            }


            uint64_t work = 0;
            if (adaptive_dfpn()) {
                const uint16_t pending_total = uint16_t(n_forcing + n_other);
                uint16_t open_sib = pending_total;
                for (unsigned i = 0; i < children.size(); ++i) open_sib += (c_pn[i] != 0 && c_dn[i] != 0);
                const uint16_t total_sib = uint16_t(children.size()) + pending_total;
                const auto selected = schedule_child(children, best_i, false, th_dn, clamped_pn < min_dn * 2ull,
                                                     remaining, open_sib, total_sib);
                best_i = selected.index;
                work = selected.work;
                best_reply = ordered_replies[best_i];
            } else if (parallel_dfpn && dfpn_helper && parallel_dfpn->busy(child_keys[best_i])) {
                // Only diversify among tied true DFPN minima. Virtual effort
                // does not reprice a quiet group or alter recursion thresholds.
                unsigned busy_best = parallel_dfpn->busy(child_keys[best_i]);
                delta.tied(c_dn,c_dn[best_i],[&](unsigned i) {
                    if (c_pn[i] == 0) return true;
                    const unsigned busy = parallel_dfpn->busy(child_keys[i]);
                    if (busy < busy_best) { best_i = int(i); busy_best = busy; }
                    return busy_best != 0;
                });
                best_reply = ordered_replies[best_i];
            }

            if (parallel_dfpn) ++stats->dfpn_shared_reservations;
            ParallelDfpn::Reservation reservation(parallel_dfpn, parallel_dfpn ? child_keys[best_i] : 0);
            const uint32_t inflated = detail::DfpnWork::threshold(second_dn, INF_PN, work != 0);
            const uint32_t child_th_dn = std::min(th_dn,
                work ? std::max(inflated, c_dn[best_i] + 1) : inflated);
            const uint32_t child_th_pn = (th_pn >= INF_PN)
                ? INF_PN
                : uint32_t(std::min<uint64_t>(INF_PN, uint64_t(th_pn) - clamped_pn + c_pn[best_i]));

            DfpnResult child;
            Proof known;
            const bool quiet_reply = mode==AttackMode::Full && wins.empty() && retroactive_attempts < 2 &&
                !omitted_win_plies && n_forcing+n_other+int(ordered_replies.size())>=7 &&
                !moves[defender][1].has(best_reply) && !fast_three_candidates(defender).has(best_reply);
            {
                const uint64_t before = stats->total_nodes;
                DfpnSlice slice(*this, work);
                ScopedMove block(*this, best_reply, defender);
                child=dfpn_or(attacker,depth+1,max_ply,mode,child_th_pn,child_th_dn,def_budget,touched_out);
                if (adaptive_dfpn()) observe_dfpn_child(children[best_i], child, false, work, before, remaining);
                if (dfpn_exit == detail::DfpnExit::Yield && work) ++stats->dfpn_yields;
                if (mode==AttackMode::Full && wins.empty() && quiet_reply && retroactive_attempts < 2 && !omitted_win_plies &&
                    !child.pn && child.proved_plies>=3 && !stopped &&
                    n_forcing+n_other+int(ordered_replies.size())>=7 &&
                    Clock::now()+std::chrono::microseconds(120)<deadline) {
                    ++retroactive_attempts;
                    const auto saved_deadline=deadline;
                    const auto saved_limit=phase_node_limit;
                    deadline=std::min(deadline,Clock::now()+std::chrono::microseconds(60));
                    phase_node_limit=std::min(phase_node_limit,stats->total_nodes+64);
                    known=extract_dfpn_proof(attacker,depth+1,max_ply,mode,def_budget);
                    deadline=saved_deadline;
                    phase_node_limit=saved_limit;
                    stopped=Clock::now()>=deadline || stats->total_nodes>=phase_node_limit ||
                        (parallel_dfpn && parallel_dfpn->finished.load(std::memory_order_relaxed));
                }
            }
            if (stopped && !child.partial) break;
            if (child.used_tt) any_tt = true;
            delta.replace(best_i,child.dn,child.pn,child.hit_depth_cap,c_dn,c_pn,c_cap);
            c_depth[best_i]=child.proved_plies;
            if (known && !stopped) {
                Moves support;
                if (auto proof=certified_vct_zone(known,attacker,remaining,support)) {
                    if (!publish_support_plan(attacker,remaining,mode,support,proof)) {
                        if (auto existing=support_plan(attacker,remaining,mode)) {
                            support=existing->replies;
                            proof=existing->proof;
                        } else proof.reset();
                    }
                    if (proof) apply_plan(support, proof);
                }
            }
        }

        return yield_dfpn(key, check, meta, remaining, last_pn, last_dn, best_reply, false, d4_frame);
    }

auto GeniusPastimeSolver::Impl::extract_dfpn_proof(int attacker, int depth, int max_ply, AttackMode mode,
        int def_budget, bool parallel_certify) -> Proof {
        if (depth >= max_ply || (mode == AttackMode::Full && !tick(depth))) return {};
        const int win5 = moves[attacker][2].first();
        if (win5 >= 0) return make_proof(win5, 1, "five");
        if (moves[1 - attacker][2].count() >= 2) return {};

        if (mode != AttackMode::Full && def_budget == 0 && !exact.empty()) {
            const auto key = hash ^ mix(0x1000000 + attacker * 4 + static_cast<int>(mode));
            const auto& e = exact[key & (ExactTableSize - 1)];
            if (e.matches(key, occupied) && e.proof && e.proof->depth <= max_ply - depth) {
                auto witness = e.proof;
                if (auto checked = replay_vct(witness, attacker, max_ply - depth)) return checked;
            }
        }
        const uint8_t meta = dfpn_meta(mode, true, def_budget, false);
        const auto [key, check, d4_frame] = current_dfpn_key(attacker, meta);
        if (auto verified = cached_certificate(key, check, meta, max_ply - depth, {}, d4_frame)) return verified;
        DfpnEntry entry;
        if (!dfpn_witness(key, check, meta, max_ply - depth, entry, d4_frame) ||
            entry.pn != 0 || entry.best_move < 0 || !legal.has(entry.best_move)) {
            return {};
        }
        const int m = entry.best_move;
        if (mode == AttackMode::Full && entry.proved_plies==5) {
            const auto k=tempo_five(attacker,m);
            if (k.gain>=0) return tempo_five_proof(k);
        }
        const bool used_def = (entry.flags & 2u) != 0;
        const int next_db = used_def ? after_defense(def_budget) : def_budget;
        std::optional<Defense> def;
        {
            ScopedMove play(*this, m, attacker);
            const auto defend = [&](const PrefetchReplies* prefetch) {
                return defend_with(attacker, max_ply - depth - 1, mode, [&](int) {
                    return extract_dfpn_proof(attacker, depth + 2, max_ply, mode, next_db);
                }, nullptr, used_def, used_def, mode == AttackMode::Full, prefetch);
            };
            if (parallel_certify && ledger && ledger->reuse_verified) {
                struct CertificateJobs {
                    Impl& board;
                    std::array<SolverTelemetry, 2> telemetry;
                    std::array<std::future<void>, 2> jobs;
                    std::array<bool, 2> verified{};
                    uint64_t reserved = 0;
                    ~CertificateJobs() {
                        for (auto& task : jobs) if (task.valid()) task.wait();
                        board.phase_node_limit += reserved;
                        for (unsigned i = 0; i < jobs.size(); ++i) {
                            board.stats->total_nodes += telemetry[i].total_nodes;
                            board.stats->place_count += telemetry[i].place_count;
                            board.stats->undo_count += telemetry[i].undo_count;
                            board.stats->max_depth_reached = std::max(board.stats->max_depth_reached,
                                                                       telemetry[i].max_depth_reached);
                            board.stats->dfpn_parallel_certificates += verified[i];
                        }
                    }
                } async{*this, {}, {}};
                const PrefetchReplies prefetch = [&](std::span<const int> replies) {
                    const auto now = Clock::now();
                    if (now + std::chrono::milliseconds(4) >= deadline ||
                        stats->total_nodes + 1024 >= phase_node_limit) return;
                    const auto cutoff = std::min(deadline - std::chrono::milliseconds(1),
                                                 now + std::chrono::microseconds(1250));
                    constexpr uint64_t slice = 96;
                    const bool reuse_ws = detail::dfpn_feature_enabled(detail::FeatureWorkspaceReuse);
                    for (unsigned i = 0; i < async.jobs.size(); ++i) {
                        const int reply = replies[i + 1];
                        std::future<void> task;
                        if (reuse_ws) {
                            task = dfpn_workers<Impl>().submit_with_workspace(size, async.telemetry[i], [&](Impl& b) {
                                b.sync_from(*this, async.telemetry[i], nullptr);
                                b.shared_certificate_table = this;
                                b.deadline = cutoff;
                                b.phase_node_limit = b.total_node_budget = slice;
                                return [&, i, reply](Impl& board) {
                                    ScopedMove play(board, reply, 1 - attacker);
                                    async.verified[i] = bool(board.extract_dfpn_proof(attacker, depth + 2, max_ply,
                                                                                      mode, next_db));
                                };
                            });
                        } else {
                            task = dfpn_workers<Impl>().submit_prepared([&, i, reply] {
                                auto b = parallel_clone(async.telemetry[i], nullptr);
                                b->shared_certificate_table = this;
                                b->deadline = cutoff;
                                b->phase_node_limit = b->total_node_budget = slice;
                                return [&, b = std::move(b), i, reply] {
                                    ScopedMove play(*b, reply, 1 - attacker);
                                    async.verified[i] = bool(b->extract_dfpn_proof(attacker, depth + 2, max_ply,
                                                                                    mode, next_db));
                                };
                            });
                        }
                        if (!task.valid()) break;
                        async.jobs[i] = std::move(task);
                        async.reserved += slice;
                        phase_node_limit -= slice;
                    }
                };
                def = defend(&prefetch);
            } else def = defend(nullptr);
        }
        if (!def) return {};
        auto proof = combine(m, std::move(*def));
        if (ledger && ledger->reuse_verified && !stopped) cached_certificate(key, check, meta, max_ply - depth, proof, d4_frame);
        return proof;
    }

auto GeniusPastimeSolver::Impl::run_dfpn(int attacker, int max_ply, AttackMode mode, int def_budget, bool bump_epoch,
                   bool* root_exact_disproof) -> Proof {
        if (root_exact_disproof) *root_exact_disproof = false;
        ensure_dfpn_table();
        if (bump_epoch) next_dfpn_epoch();
        stopped = false;
        dfpn_exit = detail::DfpnExit::Continue;
        const auto res = dfpn_or(attacker, 0, max_ply, mode, INF_PN, INF_PN, def_budget);
        if (root_exact_disproof && mode == AttackMode::Full && max_ply == legal.count())
            *root_exact_disproof = res.pn == INF_PN && res.dn == 0 && !stopped && Clock::now() < deadline;
        if (res.pn == 0) {
            ++stats->raw_roots;
            const bool prev_stopped = stopped;
            const auto prev_deadline = deadline;
            const auto prev_limit = phase_node_limit;
            stopped = false;
            deadline = hard_deadline;
            phase_node_limit = total_node_budget;
            auto verified = extract_dfpn_proof(attacker, 0, max_ply, mode, def_budget);
            stopped = prev_stopped;
            deadline = prev_deadline;
            phase_node_limit = prev_limit;
            if (verified) {
                ++stats->dfpn_proofs;
                return verified;
            }
            ++stats->extract_misses;
            if (!bump_epoch && !stopped && Clock::now() < deadline && stats->total_nodes < phase_node_limit) {
                // A reused TT win entry had evicted descendants; rebuild once on a clean epoch.
                auto retry = run_dfpn(attacker, max_ply, mode, def_budget, /*bump_epoch=*/true);
                if (retry) return retry;
            }
            // A provisional PN win without a complete witness is unknown.
            stopped = true;
        }
        return {};
    }

auto GeniusPastimeSolver::Impl::canonical_board() const -> std::pair<std::array<Moves, 2>, uint8_t> {
    auto best = occupied;
    uint8_t selected = 0;
    for (uint8_t frame = 1; frame < 8; ++frame) {
        std::array<Moves, 2> candidate;
        for (int player : {0, 1}) {
            auto stones = occupied[player];
            for (int m; (m = stones.pop()) >= 0;)
                candidate[player].set(transform_move(m, frame));
        }
        if (std::tie(candidate[0].words, candidate[1].words) < std::tie(best[0].words, best[1].words)) {
            best = candidate;
            selected = frame;
        }
    }
    return {best, selected};
}

auto GeniusPastimeSolver::Impl::transform_certificate(const Proof& proof, int from, int to) const -> Proof {
    const int inverse = !(to & 1) ? to : 1 | ((to & 2) << 1) | ((to & 4) >> 1);
    const auto transform = [&](int m) {
        return m < 0 ? m : transform_move(transform_move(m, from), inverse);
    };
    std::unordered_map<const ProofNode*, Proof> copies;
    const auto visit = [&](auto& recurse, const Proof& src) -> Proof {
        if (!src) return {};
        if (const auto existing = copies.find(src.get()); existing != copies.end()) return existing->second;
        auto dst = make_proof(transform(src->my_move), src->depth, src->tag.c_str());
        dst->default_killer_move = transform(src->default_killer_move);
        dst->subtree_nodes = src->subtree_nodes;
        dst->aliases = src->aliases;
        for (auto& alias : dst->aliases) alias.move = uint16_t(transform(alias.move));
        dst->responses.reserve(src->responses.size());
        for (const auto& [m, child] : src->responses)
            dst->responses.emplace_back(transform(m), recurse(recurse, child));
        copies.emplace(src.get(), dst);
        return dst;
    };
    return visit(visit, proof);
}

auto GeniusPastimeSolver::Impl::find_root_certificate(int player, int remaining, int free) const -> Proof {
    if (!cold_root) return {};
    const auto& certs = cold_root->root_certificates;
    const auto eligible = [&](const RootCertificate& entry) {
        return entry.proof && entry.free == free && entry.player == player && entry.proof->depth <= remaining;
    };
    if (std::none_of(certs.begin(), certs.end(), eligible)) return {};
    const auto [canonical, frame] = canonical_board();
    for (const auto& entry : certs) {
        if (eligible(entry) && entry.canonical == canonical)
            return transform_certificate(entry.proof, entry.frame, frame);
    }
    return {};
}

void GeniusPastimeSolver::Impl::remember_root_certificate(int player, int free, const Proof& proof) {
    if (!proof || proof->subtree_nodes > MaxStoredProofNodes) return;
    const auto [canonical, frame] = canonical_board();
    auto& c = cold();
    c.root_certificates[c.next_root_certificate++ % c.root_certificates.size()] =
        RootCertificate{canonical, transform_certificate(proof, 0, 0), uint16_t(free), frame, uint8_t(player)};
}

auto GeniusPastimeSolver::Impl::run_full_dfpn_parallel(int attacker, int max_ply, int count,
        bool* root_exact_disproof, bool allow_adaptive) -> Proof {
        if (root_exact_disproof) *root_exact_disproof = false;
        if (stats->total_nodes >= phase_node_limit || Clock::now() >= deadline) return {};
        const auto remaining_time = deadline - Clock::now();
        const bool adaptive = allow_adaptive && dfpn_adaptive_config() && remaining_time >= MinAdaptiveSearchTime;
        const bool persistent = adaptive || dfpn_pool_only_config();
        const bool reuse_ws = persistent && detail::dfpn_feature_enabled(detail::FeatureWorkspaceReuse);
        struct ClearD4 {
            Impl& b;
            ~ClearD4() { b.d4_active = false; }
        } clear_d4{*this};
        d4_active = adaptive && should_enable_d4();
        if (d4_active) recompute_d4_hashes();
        if (adaptive && phase_node_limit - stats->total_nodes < 8192) count = std::min(count, 2);
        if (count < 2 || remaining_time < std::chrono::milliseconds(5))
            return run_dfpn(attacker, max_ply, AttackMode::Full, 0, false, root_exact_disproof);
        ensure_dfpn_table();
        // Move the vector without copying its slots. Board snapshots then
        // inherit only per-worker state, not independent full-sized PN tables.
        std::vector<DfpnEntry> shared_table;
        if (ledger) ledger->reuse_verified = adaptive;
        auto context = std::make_unique<ParallelDfpn>(
            shared_table, dfpn_identities, phase_node_limit - stats->total_nodes, dfpn_slot_mask + 1,
            adaptive, unsigned(count));
        // Give parallel optional probes a shared CPU allowance between
        // the serial allowance and independent full per-worker budgets.
        const auto probe_shares = adaptive ? (count + 1) / 2 : 1;
        context->probe_nodes.store(full_probe_nodes * probe_shares, std::memory_order_relaxed);
        context->probe_ns.store(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    full_probe_time * probe_shares).count(),
                                std::memory_order_relaxed);
        struct Worker {
            SolverTelemetry telemetry;
            std::unique_ptr<Impl> board;
            std::exception_ptr error;
        };
        std::vector<Worker> workers(size_t(count - 1));
        std::vector<std::jthread> threads;
        std::vector<std::future<void>> tasks;
        threads.reserve(persistent ? 0 : workers.size());
        tasks.reserve(persistent ? workers.size() : 0);
        auto join = [&] {
            threads.clear();
            for (auto& task : tasks) task.get();
            tasks.clear();
        };
        auto close = [&]() {
            context->finished.store(true, std::memory_order_relaxed);
            join();
            dfpn_table.swap(shared_table);
            parallel_dfpn = nullptr;
        };
        std::atomic<bool> raw_win{false};
        std::atomic<bool> raw_disproof{false};
        const auto search = [=, &raw_win, &raw_disproof](Impl& b) {
            if (Clock::now() < b.deadline) {
                struct UnwindPath {
                    Impl& board;
                    ~UnwindPath() {
                        if (board.marginal_drba_enabled())
                            board.dfpn_survival.flush_all(board.parallel_dfpn->shared_survival);
                    }
                } unwind{b};
                b.dfpn_exit = detail::DfpnExit::Continue;
                b.dfpn_slice_end = UINT64_MAX;
                DfpnResult result{};
                result = b.dfpn_or(attacker, 0, max_ply, AttackMode::Full, INF_PN, INF_PN);
                if (adaptive) b.stats->dfpn_returned_credit += b.dfpn_credit;
                b.parallel_dfpn->return_nodes(b.dfpn_credit);
                b.dfpn_credit = 0;
                if (result.pn == 0) raw_win.store(true,std::memory_order_relaxed);
                const bool proved_no_win = result.pn == INF_PN && result.dn == 0 &&
                    !b.stopped && Clock::now() < b.deadline;
                if (proved_no_win) raw_disproof.store(true, std::memory_order_relaxed);
                if (result.pn == 0 || proved_no_win)
                    b.parallel_dfpn->finished.store(true, std::memory_order_relaxed);
            }
        };
        const auto setup_started = Clock::now();
        search_start = setup_started;
        search_budget_time = deadline > setup_started ? (deadline - setup_started) : Clock::duration::zero();
        dfpn_progress = 0;
        // Put potentially throwing setup before taking ownership of the table.
        shared_table.swap(dfpn_table);
        try {
            stopped = false;
            if (!persistent)
                for (auto& worker : workers) worker.board = parallel_clone(worker.telemetry, context.get());
            parallel_dfpn = context.get();
            dfpn_credit=0;
            dfpn_attempt_sequence = 0;
            if (adaptive) {
                reset_forecasts();
                if (context->marginal_drba) dfpn_survival.load_prior(context->survival_baseline);
                else dfpn_survival = {};
                pruner_bandit.decay();
            }
            for (auto& worker : workers) {
                if (reuse_ws) {
                    if (context->finished.load(std::memory_order_relaxed) || Clock::now() >= deadline) break;
                    auto task = dfpn_workers<Impl>().submit_with_workspace(size, worker.telemetry, [&](Impl& board) {
                        board.sync_from(*this, worker.telemetry, context.get());
                        return [&worker, &search, &context](Impl& ws) {
                            try {
                                search(ws);
                            } catch (...) {
                                worker.error = std::current_exception();
                                context->finished.store(true, std::memory_order_relaxed);
                            }
                        };
                    });
                    if (task.valid()) tasks.emplace_back(std::move(task));
                } else {
                    auto job = [&worker, &search, &context, persistent] {
                        try {
                            auto& board = *worker.board;
                            if (persistent) {
                                const decltype(board.dfpn_or_frames)::Reuse or_scratch(board.dfpn_or_frames);
                                const decltype(board.dfpn_and_frames)::Reuse and_scratch(board.dfpn_and_frames);
                                search(board);
                            } else search(board);
                        } catch (...) {
                            worker.error = std::current_exception();
                            context->finished.store(true, std::memory_order_relaxed);
                        }
                    };
                    if (persistent) {
                        if (context->finished.load(std::memory_order_relaxed) || Clock::now() >= deadline) break;
                        auto task = dfpn_workers<Impl>().submit_prepared([&] {
                            auto& scratch = dfpn_window_scratch[&worker - workers.data()];
                            worker.board = parallel_clone(worker.telemetry, context.get(), std::move(scratch));
                            return job;
                        });
                        if (task.valid()) tasks.emplace_back(std::move(task));
                    } else threads.emplace_back(job);
                }
            }
            stats->parallel_setup_us += uint64_t(
                std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - setup_started).count());
            search(*this);
            // Do not cancel still-active helpers if our own result is unknown.
            join();
        } catch (...) {
            close();
            throw;
        }
        close();
        if (context->marginal_drba)
            detail::SharedSurvivalPrior::instance().merge_from(context->shared_survival, context->survival_baseline);
        for (const auto& worker : workers) {
            if (persistent && !reuse_ws && worker.board)
                dfpn_window_scratch[&worker - workers.data()] = std::move(worker.board->windows.state);
            if (worker.error) std::rethrow_exception(worker.error);
            const auto& ts = worker.telemetry;
            stats->max_depth_reached = std::max(stats->max_depth_reached, ts.max_depth_reached);
            stats->total_nodes += ts.total_nodes;
            stats->eval_threat_count += ts.eval_threat_count;
            stats->place_count += ts.place_count;
            stats->undo_count += ts.undo_count;
            stats->tt_lookups += ts.tt_lookups;
            stats->tt_hits_win_loss += ts.tt_hits_win_loss;
            stats->tt_depth_hits += ts.tt_depth_hits;
            stats->skipped_defenses += ts.skipped_defenses;
            stats->window_cut_prunes += ts.window_cut_prunes;
            stats->horizon_prunes += ts.horizon_prunes;
            stats->quiet_orbit_prunes += ts.quiet_orbit_prunes;
            stats->local_lemma_lookups += ts.local_lemma_lookups;
            stats->local_lemma_learned += ts.local_lemma_learned;
            stats->local_lemma_hits += ts.local_lemma_hits;
            stats->local_lemma_rejected += ts.local_lemma_rejected;
            stats->local_disproof_lookups += ts.local_disproof_lookups;
            stats->local_disproof_learned += ts.local_disproof_learned;
            stats->local_disproof_hits += ts.local_disproof_hits;
            stats->dfpn_shared_reads += ts.dfpn_shared_reads;
            stats->dfpn_shared_hits += ts.dfpn_shared_hits;
            stats->dfpn_shared_writes += ts.dfpn_shared_writes;
            stats->dfpn_shared_reservations += ts.dfpn_shared_reservations;
            stats->dfpn_shared_refreshes += ts.dfpn_shared_refreshes;
            stats->dfpn_yields += ts.dfpn_yields;
            stats->dfpn_forced_steps += ts.dfpn_forced_steps;
            stats->dfpn_speculations += ts.dfpn_speculations;
            stats->dfpn_returned_credit += ts.dfpn_returned_credit;
            stats->dfpn_probe_skips += ts.dfpn_probe_skips;
            stats->dfpn_nodes += ts.dfpn_nodes;
            stats->dfpn_proofs += ts.dfpn_proofs;
            stats->dfpn_root_wins += ts.dfpn_root_wins;
            stats->exact_proof_hits += ts.exact_proof_hits;
            stats->potential_prunes += ts.potential_prunes;
            stats->weighted_defense_prunes += ts.weighted_defense_prunes;
            stats->incidence_cache_hits += ts.incidence_cache_hits;
            stats->three_gap_count_prunes += ts.three_gap_count_prunes;
            stats->vcf_transfer_hits += ts.vcf_transfer_hits;
            stats->dominance_prunes += ts.dominance_prunes;
            stats->component_prunes += ts.component_prunes;
            stats->pairing_prunes += ts.pairing_prunes;
            stats->exact_pairing_prunes += ts.exact_pairing_prunes;
            stats->cut_gift_prunes += ts.cut_gift_prunes;
            stats->semantic_cache_hits += ts.semantic_cache_hits;
            stats->small_kernel_solves += ts.small_kernel_solves;
            stats->rank_three_prunes += ts.rank_three_prunes;
            stats->rank_three_gains_pruned += ts.rank_three_gains_pruned;
            stats->rank_four_gains_pruned += ts.rank_four_gains_pruned;
            stats->rank_five_gains_pruned += ts.rank_five_gains_pruned;
            stats->goal_search_nodes += ts.goal_search_nodes;
            stats->four_goal_cache_hits += ts.four_goal_cache_hits;
            stats->goal_search_holds += ts.goal_search_holds;
            stats->goal_component_splits += ts.goal_component_splits;
            stats->goal_support_skips += ts.goal_support_skips;
            stats->three_goal_cache_hits += ts.three_goal_cache_hits;
            stats->dominated_defenses += ts.dominated_defenses;
            stats->short_proof_defenses += ts.short_proof_defenses;
            stats->opp_fork_prunes += ts.opp_fork_prunes;
            stats->def_double_four_prunes += ts.def_double_four_prunes;
            stats->def_double_three_prunes += ts.def_double_three_prunes;
            stats->es_component_gains_pruned += ts.es_component_gains_pruned;
            stats->or_cand_cache_lookups += ts.or_cand_cache_lookups;
            stats->or_cand_cache_hits += ts.or_cand_cache_hits;
            stats->vct_transfer_hits += ts.vct_transfer_hits;
            stats->dead_cell_prunes += ts.dead_cell_prunes;
            stats->double_three_axiom_wins += ts.double_three_axiom_wins;
            stats->support_probe_calls += ts.support_probe_calls;
            stats->support_probe_nodes += ts.support_probe_nodes;
            stats->support_probe_us += ts.support_probe_us;
            stats->retroactive_support_hits += ts.retroactive_support_hits;
            stats->retroactive_replies_pruned += ts.retroactive_replies_pruned;
            stats->unilateral_dead_prunes += ts.unilateral_dead_prunes;
            stats->root_symmetry_prunes += ts.root_symmetry_prunes;
            stats->horizon_free_pairing_prunes += ts.horizon_free_pairing_prunes;
            stats->es_horizon_free_prunes += ts.es_horizon_free_prunes;
            stats->component_potential_prunes += ts.component_potential_prunes;
            stats->component_gains_pruned += ts.component_gains_pruned;
            stats->vcf_zone_extensions += ts.vcf_zone_extensions;
            stats->workspace_reuses += ts.workspace_reuses;
            stats->workspace_delta_syncs += ts.workspace_delta_syncs;
            stats->pruner_skips += ts.pruner_skips;
            stats->d4_tt_lookups += ts.d4_tt_lookups;
            stats->d4_tt_hits += ts.d4_tt_hits;
        }
        if (raw_win.load(std::memory_order_relaxed)) ++stats->raw_roots;
        const auto root_meta = dfpn_meta(AttackMode::Full, true, 0, false);
        const auto [root_key, root_check, root_frame] = current_dfpn_key(attacker, root_meta);
        DfpnEntry root;
        if (dfpn_witness(root_key, root_check, root_meta, max_ply, root, root_frame) &&
            root.pn == 0 && Clock::now() < hard_deadline && stats->total_nodes < total_node_budget) {
            deadline = hard_deadline;
            phase_node_limit=total_node_budget;
            stopped = false;
            const auto started = Clock::now();
            auto proof = extract_dfpn_proof(attacker, 0, max_ply, AttackMode::Full, 0, adaptive);
            measure_certificate(Clock::now() - started, bool(proof));
            if (proof) {
                ++stats->dfpn_proofs;
                return proof;
            }
        }
        if (raw_win.load(std::memory_order_relaxed)) ++stats->extract_misses;
        else if (root_exact_disproof && max_ply == legal.count())
            *root_exact_disproof = raw_disproof.load(std::memory_order_relaxed);
        return {};
    }

}  // namespace gomoku
