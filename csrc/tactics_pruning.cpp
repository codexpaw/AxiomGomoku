#include "tactics_impl.h"

namespace gomoku {

namespace {
struct ExchangeCut {
    int first = -1, second = -1;
    void add(int m, const std::array<uint32_t, MaxCells>& weight) {
        if (first < 0 || weight[m] > weight[first]) {
            second = first;
            first = m;
        } else if (second < 0 || weight[m] > weight[second]) {
            second = m;
        }
    }
    int except(int m) const { return first == m ? second : first; }
};
// Evaluate the actual defense, not a sum of independently maximized losses.
template<class LinkLookup, class Windows, class Legal>
bool exchange_dead(int p, int m, int b, int t, uint32_t after_gain,
                   uint32_t cut_base, const LinkLookup& links,
                   const Windows& windows, const Legal& legal) {
    if (b < 0 || b == m || !legal.has(b)) return false;
    uint32_t removed = cut_base;
    for (const auto& link : links(m)) {
        const auto w = windows[link.window];
        if (w.stones[1-p]) continue;
        const int gap = 5 - w.stones[p];
        if (gap > t || gap < 1) continue;
        for (unsigned e = w.empty; e; e &= e - 1) {
            if (w.cells[std::countr_zero(e)] != b) continue;
            removed += (1u << (5-gap)) * (gap == t && t < 6 ? 2u : 1u);
            break;
        }
    }
    return removed <= after_gain && after_gain - removed < 16u;
}
}

auto GeniusPastimeSolver::Impl::potential_no_win(int p, int remaining, bool attack_turn) -> bool {
        const int att_turns = attack_turn ? (remaining + 1) / 2 : remaining / 2;
        if (att_turns <= 0) {
            ++stats->potential_prunes;
            return true;
        }
        if (!attack_turn) {
            const auto potential = potential_int(p, att_turns);
            if (potential < 32u) {
                ++stats->potential_prunes;
                return true;
            }
            if (weighted_defense_cut(p, att_turns, potential)) {
                ++stats->weighted_defense_prunes;
                return true;
            }
            return false;
        }
        if (att_turns <= 3) {
            const uint32_t p_all = potential_int(p, att_turns);
            if (p_all < 16u) {
                ++stats->potential_prunes;
                return true;
            }
            if (potential_int(p, att_turns - 1) >= 32u) return false;
            auto active = moves[p][2];
            if (att_turns >= 2) active.add(moves[p][1]);
            if (att_turns >= 3) active.add(moves[p][0]);
            for (int m; (m = active.pop()) >= 0;) {
                if (move_potential_after(p, m, att_turns) >= 32u) return false;
            }
            ++stats->potential_prunes;
            return true;
        }
        if (legal.count() > 24) return false;
        std::array<uint32_t, MaxCells> inc{};
        uint32_t total = 0u, max_w = 0u;
        for (const auto& w : windows) {
            if (w.stones[1 - p]) continue;
            const int gap = 5 - w.stones[p];
            if (gap < 1 || gap > att_turns) continue;
            const uint32_t wt = 1u << (5 - gap);
            total += wt;
            if (total >= 32u) return false;
            for (unsigned mask = w.empty; mask; mask &= mask - 1) {
                const int m = w.cells[std::countr_zero(mask)];
                inc[m] += wt;
                max_w = std::max(max_w, inc[m]);
            }
        }
        if (total + max_w < 32u) {
            ++stats->potential_prunes;
            return true;
        }
        return false;
    }

auto GeniusPastimeSolver::Impl::es_window_disproof(int p, bool attack_turn) const -> bool {
        if (completed[p]) return false;
        const uint32_t hold = attack_turn ? 16u : 32u;
        const uint32_t cap = attack_turn ? 16u : 80u;
        const uint32_t live = uint32_t(live_windows[p]);
        if (live >= cap) return false;
        const auto& n = open_windows[p];
        const uint32_t lower = live + 3u*n[0] + 7u*n[1] + 15u*n[2];
        const uint32_t unknown_ones = live - n[0] - n[1] - n[2];
        if (lower >= cap) return false;
        // An upper bound can prove the outcome without reading window state.
        if (lower + unknown_ones < hold) return true;
        const uint32_t value = capped_live_potential(p, cap, lower, unknown_ones);
#ifdef AUDIT_THREAT_DELTA
        uint32_t exact = 0;
        for (const auto& w : windows.state)
            exact += window_weight(w.stones[p], w.stones[1-p]);
        if (value != std::min(cap, exact))
            throw std::runtime_error("lazy potential differs from window scan");
#endif
        if (value < hold) return true;
        if (attack_turn || value >= cap) return false;
        auto cuts = moves[p][2];
        if (cuts.empty()) { cuts = moves[p][1]; cuts.add(moves[p][0]); }
        for (int m; (m = cuts.pop()) >= 0;) {
            uint32_t dec = 0;
            for (const auto& link : links(m)) {
                const auto& w = windows.state[link.window];
                dec += window_weight(w.stones[p], w.stones[1-p]);
            }
            if (value - dec < 16u) return true;
        }
        return false;
    }

auto GeniusPastimeSolver::Impl::exact_pairing_disproof(int attacker) -> bool {
        const int defender = 1 - attacker;
        if (live_windows[attacker] > 20 || legal.count() > 36) return false;
        std::array<uint64_t, 20> edges{};
        int n_edges = 0;
        std::array<int8_t, MaxCells> cell_to_bit;
        cell_to_bit.fill(-1);
        int n_bits = 0;
        const auto& family = sparse_live(attacker);
        if (!family.valid) return false;
        for (unsigned i = 0; i < family.count; ++i) {
            const auto w = windows[family.ids[i]];
            if (std::popcount(unsigned(w.empty)) < 2) return false;
            uint64_t mask = 0;
            for (unsigned empty = w.empty; empty; empty &= empty - 1) {
                const int c = w.cells[std::countr_zero(empty)];
                int8_t& b = cell_to_bit[c];
                if (b < 0) {
                    if (n_bits >= 18) return false;
                    b = int8_t(n_bits++);
                }
                mask |= uint64_t{1} << b;
            }
            edges[n_edges++] = mask;
            if (n_edges == 20) break;
        }
        if (n_edges != live_windows[attacker]) return false;
        int budget = 64;
        const uint32_t uncovered = (uint32_t{1} << n_edges) - 1u;
        if (detail::pairing_cover({edges.data(), size_t(n_edges)}, uncovered, 0, budget)) {
            ++stats->horizon_free_pairing_prunes;
            return true;
        }
        return false;
    }

auto GeniusPastimeSolver::Impl::horizon_free_pairing_disproof(int attacker, bool attack_turn) -> bool {
        if (live_windows[attacker] <= 0) {
            ++stats->unilateral_dead_prunes;
            return true;
        }
        if (es_window_disproof(attacker, attack_turn)) {
            ++stats->es_horizon_free_prunes;
            return true;
        }
        if (!attack_turn && component_es_horizon_free(attacker, false).no_win) return true;
        if (dedup_enabled(4)) {
            if (!attack_turn || live_windows[attacker] > 20 || legal.count() > 36) return false;
            return component_es_horizon_free(attacker, true).no_win;
        }
        return exact_pairing_disproof(attacker);
    }

auto GeniusPastimeSolver::Impl::component_es_horizon_free(int attacker, bool attack_turn) -> ComponentEsResult {
        if (completed[attacker]) return {};
        if (live_windows[attacker] <= 0) {
            ++stats->unilateral_dead_prunes;
            return {true, false, {}};
        }
        // This auxiliary cutoff only pays for sparse, moderately small frontiers.
        if (live_windows[attacker] > 160 || legal.count() > 64) return {};
        const int defender = 1 - attacker;
        struct LiveWin { uint16_t id; uint8_t empty; uint8_t wt; };
        std::array<LiveWin, 160> wlist;
        int nw = 0;
        std::array<int16_t, MaxCells> parent;
        parent.fill(-1);
        auto find = [&](int x) {
            int r = x;
            while (parent[r] >= 0) r = parent[r];
            while (x != r) { const int nx = parent[x]; parent[x] = int16_t(r); x = nx; }
            return r;
        };
        auto unite = [&](int a, int b) {
            a = find(a); b = find(b);
            if (a != b) parent[b] = int16_t(a);
        };
        std::array<uint32_t, MaxCells> cell_wt{};
        Moves touched;
        const auto& family = sparse_live(attacker);
        if (!family.valid) return {};
        for (unsigned i = 0; i < family.count; ++i) {
            const unsigned id = family.ids[i];
            const auto& st = windows.state[id];
            if (!st.empty) return {};
            const uint8_t wt = uint8_t(1u << st.stones[attacker]);
            if (nw == int(wlist.size())) return {};
            wlist[nw++] = {uint16_t(id), st.empty, wt};
            const auto& g = (*windows.geom)[id];
            int first = -1;
            for (unsigned mask = st.empty; mask; mask &= mask - 1) {
                const int m = g.cells[std::countr_zero(mask)];
                touched.set(m);
                cell_wt[m] += wt;
                if (first < 0) first = m;
                else unite(first, m);
            }
        }
        std::array<uint32_t, MaxCells> c_pot{}, c_max_inc{};
        Moves roots;
        for (int i = 0; i < nw; ++i) {
            const auto& lw = wlist[i];
            const int r = find((*windows.geom)[lw.id].cells[std::countr_zero(unsigned(lw.empty))]);
            roots.set(r);
            c_pot[r] += lw.wt;
        }
        auto scan = touched;
        for (int m; (m = scan.pop()) >= 0;) {
            const int r = find(m);
            c_max_inc[r] = std::max(c_max_inc[r], cell_wt[m]);
        }
        int failed_I = 0, failed_root = -1;
        auto paired_component_holds = [&](int root) {
            // Disjoint pairs are a separate response game. All uncovered edges
            // lose their paired vertices optimistically for Maker. Recompute
            // incidence and weights in that projected game after each pair.
            struct Edge { uint64_t mask; unsigned wt; };
            std::array<Edge, 160> edges;
            std::array<int, MaxCells> bits;
            int nbits = 0, ne = 0;
            auto cells = touched;
            for (int m; (m = cells.pop()) >= 0;)
                if (find(m) == root) bits[m] = nbits++;
            if (nbits < 2 || nbits > 64) return false;
            for (int i = 0; i < nw; ++i) {
                const auto& w = wlist[i];
                const auto& g = (*windows.geom)[w.id];
                if (find(g.cells[std::countr_zero(unsigned(w.empty))]) != root) continue;
                uint64_t em = 0;
                for (unsigned z = w.empty; z; z &= z - 1)
                    em |= uint64_t{1} << bits[g.cells[std::countr_zero(z)]];
                if (std::has_single_bit(em)) return false;
                edges[ne++] = {em, w.wt};
            }
            for (int k = 0; k <= 4; ++k) {
                std::array<unsigned, 64> incidence{};
                unsigned total = 0, peak = 0;
                for (int i = 0; i < ne; ++i) {
                    const auto e = edges[i];
                    if (!e.wt) continue;
                    if (!e.mask) return false;
                    total += e.wt;
                    for (auto z = e.mask; z; z &= z - 1) {
                        const auto b = std::countr_zero(z);
                        peak = std::max(peak, incidence[b] += e.wt);
                    }
                }
                // This component must hold even if Maker enters it first.
                // The first move increases potential by at most peak;
                // Defender's max-weight reply then prevents increase.
                if (total + peak < 32u) return true;
                if (k == 4) break;
                int best = 0;
                uint64_t pair = 0;
                for (int i = 0; i < ne; ++i) {
                    const auto e = edges[i];
                    if (!e.wt || std::popcount(e.mask) != 2) continue;
                    unsigned shared = 0;
                    for (int j = 0; j < ne; ++j)
                        if ((edges[j].mask & e.mask) == e.mask) shared += edges[j].wt;
                    const auto u = std::countr_zero(e.mask);
                    const auto v = std::countr_zero(e.mask & (e.mask - 1));
                    const int delta = int(3 * shared) - int(incidence[u] + incidence[v]);
                    if (delta > best) { best = delta; pair = e.mask; }
                }
                if (!pair) break;
                for (int i = 0; i < ne; ++i) {
                    auto& e = edges[i];
                    if ((e.mask & pair) == pair) e.wt = 0;
                    else if (e.mask & pair) { e.mask &= ~pair; e.wt *= 2; }
                }
            }
            return false;
        };
        for (int r; (r = roots.pop()) >= 0;) {
            if (c_pot[r] + c_max_inc[r] < 32u) continue;
            // Shortcut cases that are already cheap under ordinary ES.
            if (c_pot[r] >= 32u && paired_component_holds(r)) continue;
            if (dedup_enabled(4)) {
                std::array<uint64_t, 20> edges{};
                std::array<int,18> cell{};
                int n_edges = 0, n_bits = 0;
                bool fits = true;
                for (int i = 0; i < nw && fits; ++i) {
                    const auto& lw = wlist[i];
                    const auto& g = (*windows.geom)[lw.id];
                    if (find(g.cells[std::countr_zero(unsigned(lw.empty))]) != r) continue;
                    if (n_edges == 20 || std::popcount(unsigned(lw.empty)) < 2) {
                        fits = false;
                        break;
                    }
                    uint64_t mask = 0;
                    for (unsigned e = lw.empty; e; e &= e-1) {
                        const int m = g.cells[std::countr_zero(e)];
                        const int j = int(std::find(cell.begin(), cell.begin()+n_bits, m) - cell.begin());
                        if (j == n_bits) {
                            if (n_bits == 18) { fits = false; break; }
                            cell[n_bits++] = m;
                        }
                        mask |= uint64_t{1} << j;
                    }
                    edges[n_edges++] = mask;
                }
                int budget = 64;
                if (fits && detail::pairing_cover({edges.data(), size_t(n_edges)},
                      (uint32_t{1} << n_edges) - 1u, 0, budget)) continue;
            }
            ++failed_I;
            failed_root = r;
        }
        if (failed_I == 0 || (!attack_turn && failed_I == 1 && c_pot[failed_root] < 32u)) {
            ++stats->es_horizon_free_prunes;
            return {true, false, {}};
        }
        if (attack_turn && failed_I == 1) {
            ComponentEsResult out{false, false, {}};
            ExchangeCut cut;
            const bool exchange = moves[attacker][2].empty();
            if (exchange) {
                auto cells = touched;
                for (int b; (b = cells.pop()) >= 0;)
                    if (find(b) == failed_root) cut.add(b, cell_wt);
            }
            const auto linked = [&](int cell) { return links(cell); };
            for (int m; (m = touched.pop()) >= 0;) {
                if (find(m) != failed_root) continue;
                const auto after_gain = c_pot[failed_root] + cell_wt[m];
                bool dead = after_gain < 32u;
                if (!dead && exchange && !double_fours[attacker].has(m)) {
                    const int top = cut.except(m);
                    const auto test = [&](int b) {
                        return b >= 0 && b != m && find(b) == failed_root &&
                            uint64_t(after_gain) < 16ull + cell_wt[b] + cell_wt[m] &&
                            exchange_dead(attacker, m, b, 6, after_gain,
                                          cell_wt[b], linked, windows, legal);
                    };
                    dead = test(top);
                    if (!dead && moves[attacker][1].has(m)) {
                        const int b = endpoints(attacker, m).first;
                        if (b != top) dead = test(b);
                    }
                }
                if (dead) {
                    out.losing_gains.set(m);
                    out.has_losing_gains = true;
                }
            }
            return out;
        }
        return {};
    }

auto GeniusPastimeSolver::Impl::component_potential_analysis(int p, int remaining, bool attack_turn) -> ComponentPotResult {
        const int t = attack_turn ? (remaining + 1) / 2 : remaining / 2;
        if (t < 3 || t > 4 || completed[p]) return {};
        struct CompWin { uint16_t id; uint8_t empty; uint8_t gap; };
        std::array<CompWin, 256> wlist;
        int nw = 0;
        bool overflow = false;
        auto push_win = [&](const Window& w) {
            const int gap = 5 - w.stones[p];
            if (gap < 1 || gap > t) return;
            if (nw == int(wlist.size())) { overflow = true; return; }
            wlist[nw++] = {uint16_t(w.id), w.empty, uint8_t(gap)};
        };
        if (live_windows[p] <= 160) {
            const auto& family = sparse_live(p);
            if (family.valid) {
                for (unsigned i = 0; i < family.count; ++i) push_win(windows[family.ids[i]]);
            } else return {};
        } else {
        for_goal_windows(p, push_win);
        if (t == 4 && !overflow) {
            auto stones = occupied[p];
            for (int s; !overflow && (s = stones.pop()) >= 0;) {
                for (const auto& link : links(s)) {
                    const auto& w = windows[link.window];
                    if (w.stones[p] == 1 && !w.stones[1 - p]) push_win(w);
                }
            }
        }
        }
        if (overflow) return {};
        if (nw == 0) {
            ++stats->component_potential_prunes;
            return {true, false, {}};
        }
        std::array<int16_t, MaxCells> parent;
        parent.fill(-1);
        auto find = [&](int x) {
            int r = x;
            while (parent[r] >= 0) r = parent[r];
            while (x != r) { const int nx = parent[x]; parent[x] = int16_t(r); x = nx; }
            return r;
        };
        auto unite = [&](int a, int b) {
            a = find(a); b = find(b);
            if (a != b) parent[b] = int16_t(a);
        };
        std::array<uint32_t, MaxCells> cell_cut{}, cell_gain{};
        Moves touched;
        std::array<uint32_t, MaxCells> cell_cut_prev{};
        for (int i = 0; i < nw; ++i) {
            const auto& cw = wlist[i];
            const auto& g = (*windows.geom)[cw.id];
            const uint32_t wt = 1u << (5 - cw.gap);
            const uint32_t g_inc = cw.gap < t ? wt : 2u * wt;
            int first_cell = -1;
            for (unsigned mask = cw.empty; mask; mask &= mask - 1) {
                const int m = g.cells[std::countr_zero(mask)];
                touched.set(m);
                cell_cut[m] += wt;
                cell_gain[m] += g_inc;
                if (attack_turn && cw.gap < t) cell_cut_prev[m] += wt;
                if (first_cell < 0) first_cell = m;
                else unite(first_cell, m);
            }
        }
        std::array<uint32_t, MaxCells> c_pot{}, c_prev{}, c_max_gain{}, c_max_cut{};
        Moves roots;
        for (int i = 0; i < nw; ++i) {
            const auto& cw = wlist[i];
            const auto& g = (*windows.geom)[cw.id];
            const int r = find(g.cells[std::countr_zero(unsigned(cw.empty))]);
            const uint32_t wt = 1u << (5 - cw.gap);
            roots.set(r);
            c_pot[r] += wt;
            if (cw.gap < t) c_prev[r] += wt;
        }
        auto scan_cells = touched;
        for (int m; (m = scan_cells.pop()) >= 0;) {
            const int r = find(m);
            c_max_gain[r] = std::max(c_max_gain[r], cell_gain[m]);
            c_max_cut[r] = std::max(c_max_cut[r], cell_cut[m]);
        }
        int failed_hold1 = 0;
        bool single_failed_hold2 = false;
        bool all_hold1_prev = true;
        Moves live_roots;
        for (int r; (r = roots.pop()) >= 0;) {
            const bool h1 = (c_pot[r] < 16u) || (c_prev[r] < 32u && c_prev[r] + c_max_gain[r] < 32u);
            if (c_prev[r] >= 16u) all_hold1_prev = false;
            if (!h1) {
                ++failed_hold1;
                live_roots.set(r);
                single_failed_hold2 = (c_pot[r] < 32u) || (c_pot[r] - c_max_cut[r] < 16u);
            }
        }
        if (failed_hold1 == 0 || (!attack_turn && failed_hold1 == 1 && single_failed_hold2)) {
            ++stats->component_potential_prunes;
            return {true, false, {}};
        }
        if (attack_turn && all_hold1_prev) {
            ComponentPotResult out{false, true, {}};
            std::array<ExchangeCut, MaxCells> cuts;
            const bool exchange = moves[p][2].empty();
            if (exchange) {
                auto cells = touched;
                for (int b; (b = cells.pop()) >= 0;) {
                    const int r = find(b);
                    if (live_roots.has(r)) cuts[r].add(b, cell_cut_prev);
                }
            }
            const auto linked = [&](int cell) { return links(cell); };
            for (int m; (m = touched.pop()) >= 0;) {
                const int r = find(m);
                if (!live_roots.has(r)) continue;
                if (dedup_enabled(3) && t == 4 && c_prev[r] + cell_gain[m] < 32u) continue;
                if (exchange && !double_fours[p].has(m)) {
                    const auto after_gain = c_prev[r] + cell_gain[m];
                    const int top = cuts[r].except(m);
                    const auto test = [&](int b) {
                        return b >= 0 && b != m && find(b) == r &&
                            uint64_t(after_gain) < 16ull + cell_cut_prev[b] + cell_gain[m] &&
                            exchange_dead(p, m, b, t, after_gain,
                                          cell_cut_prev[b], linked, windows, legal);
                    };
                    if (test(top)) continue;
                    if (moves[p][1].has(m)) {
                        const int b = endpoints(p, m).first;
                        if (b != top && test(b)) continue;
                    }
                }
                out.live_gains.set(m);
            }
            return out;
        }
        return {};
    }

auto GeniusPastimeSolver::Impl::rank_three_gains(Moves gains, int p, int plies) -> Moves {
        if ((plies + 1) / 2 != 3 || (!dedup_enabled(2) && gains.count() < 12)) return gains;
        if (eligible_windows(p, 0) > ThreeGoalCapacity) return gains;
        auto& memo = three_memo(p);
        if (!memo.gain_ready) {
            RankThreeProjection projection;
            if (!rank_three_projection(p, projection)) return gains;
            memo.active = projection.active;
            memo.pass_wins = projection.graph.can_win_after_pass();
            for (int i = 0; i < projection.size; ++i)
                if (!memo.gain_checked.has(projection.cell[i]) &&
                    projection.graph.plan_after_gain(uint64_t{1} << i))
                    memo.gain_wins.set(projection.cell[i]);
            memo.gain_ready = true;
            // An outside pass cannot be stronger than a legal active gain.
            // Leave the existing attack-plan verdict independent.
        }
        const int before = gains.count();
        if (!memo.pass_wins) gains.intersect(memo.active);
        auto lost = memo.active;
        lost.remove(memo.gain_wins);
        gains.remove(lost);
        stats->rank_three_gains_pruned += before - gains.count();
        return gains;
    }

auto GeniusPastimeSolver::Impl::rank_four_gains(Moves gains, int p) -> Moves {
        if (eligible_windows(p, 0) == 0) {
            stats->rank_four_gains_pruned += gains.count();
            return {};
        }
        const int cut = three_goal_verdict(p, /*attack_turn=*/false);
        if (cut < PassThreeCut) return gains;

        // Every new triple is consecutive in the ordered empty cells
        // of its axis. Only windows crossing the core can invalidate an
        // alternating adjacent pairing, so impose constraints just there.
        const auto weak = paired_axis_refutations(gains, p, after_three_goal_cut(p, cut), cut, 1);
        stats->rank_four_gains_pruned += weak.count();
        gains.remove(weak);
        return gains;
    }

auto GeniusPastimeSolver::Impl::rank_five_gains(Moves gains, int p) -> Moves {
        const int preferred = three_goal_verdict(p, /*attack_turn=*/false);
        if (preferred == NoThreeCut) return gains;
        FourGoalProjection projection;
        if (!four_goal_projection(p, projection)) return gains;
        const int cut = four_goal_cut(projection, preferred, p);
        if (cut < PassThreeCut) return gains;

        auto core = projection.active;
        if (cut >= 0) {
            core = {};
            for (int i = 0; i < projection.size; ++i) {
                const unsigned signature = projection.windows[i];
                const auto& w = windows[signature >> 5];
                if (std::find(w.cells.begin(), w.cells.end(), cut) != w.cells.end()) continue;
                for (unsigned empty = signature & 31u; empty; empty &= empty - 1)
                    core.set(w.cells[std::countr_zero(empty)]);
            }
        }
        const auto weak = paired_axis_refutations(gains, p, core, cut, 0);
        stats->rank_five_gains_pruned += weak.count();
        gains.remove(weak);
        return gains;
    }

auto GeniusPastimeSolver::Impl::bilateral_dominance_prune(Moves candidates, int attacker, int remaining, bool attack_turn) -> Moves {
        if (candidates.count() <= 1 || remaining <= 1) return candidates;
        const int defender = 1 - attacker;
        const int att_turns = attack_turn ? (remaining + 1) / 2 : remaining / 2;
        const int def_turns = attack_turn ? remaining / 2 : (remaining + 1) / 2;
        if (att_turns > 5 && def_turns > 5) return candidates;

        if (!dominance_scratch)
            dominance_scratch = std::make_unique_for_overwrite<DominanceCellSig[]>(MaxCells);
        auto* const sigs = dominance_scratch.get();
        const auto list = candidates.list();
        int first_active = -1, first_inert = -1;
        for (const int m : list) {
            auto& s = sigs[m];
            s.n0 = s.n1 = 0;
            for (const auto& link : links(m)) {
                const auto& w = windows[link.window];
                if (!w.stones[defender] && 5 - w.stones[attacker] <= att_turns)
                    s.w0[s.n0++] = link.window;
                if (!w.stones[attacker] && 5 - w.stones[defender] <= def_turns)
                    s.w1[s.n1++] = link.window;
            }
            if (s.n0 + s.n1 > 0) {
                if (first_active < 0) first_active = m;
            } else if (first_inert < 0) {
                first_inert = m;
            }
        }
        auto is_subset = [](const uint16_t* sub, int ns, const uint16_t* sup, int np) {
            if (ns > np) return false;
            int i = 0, j = 0;
            while (i < ns && j < np) {
                if (sub[i] == sup[j]) { ++i; ++j; }
                else if (sub[i] > sup[j]) ++j;
                else return false;
            }
            return i == ns;
        };
        Moves kept = candidates;
        for (const int y : list) {
            const auto& sy = sigs[y];
            const int dy = sy.n0 + sy.n1;
            if (dy == 0) {
                if (first_active >= 0 || y != first_inert) {
                    kept.clear(y);
                    ++stats->dominance_prunes;
                }
                continue;
            }
            const uint16_t wid = sy.n0 ? sy.w0[0] : sy.w1[0];
            const auto& w = windows[wid];
            for (unsigned mask = w.empty; mask; mask &= mask - 1) {
                const int x = w.cells[std::countr_zero(mask)];
                if (x == y || !candidates.has(x)) continue;
                const auto& sx = sigs[x];
                const int dx = sx.n0 + sx.n1;
                if (dx < dy || (dx == dy && x > y)) continue;
                if (is_subset(sy.w0.data(), sy.n0, sx.w0.data(), sx.n0) &&
                    is_subset(sy.w1.data(), sy.n1, sx.w1.data(), sx.n1)) {
                    kept.clear(y);
                    ++stats->dominance_prunes;
                    break;
                }
            }
        }
        return kept;
    }

auto GeniusPastimeSolver::Impl::maximal_defenses(Moves candidates, int defender, int remaining, DefenseDominance& result) const -> void {
        struct Containing {
            std::array<uint16_t, 4> other;
            int count = -1; // No reachable window mentions this cell yet.
        };
        std::array<Containing, MaxCells> common;
        const auto add_window = [&](const Window& w) {
            std::array<uint16_t, 5> points;
            int count = 0;
            for (unsigned empty = w.empty; empty; empty &= empty - 1) {
                const auto m = w.cells[std::countr_zero(empty)];
                if (candidates.has(m)) points[count++] = m;
            }
            for (int i = 0; i < count; ++i) {
                const auto m = points[i];
                auto& c = common[m];
                if (c.count == 0) continue;
                if (c.count < 0) {
                    c.count = 0;
                    for (int j = 0; j < count; ++j)
                        if (j != i) c.other[c.count++] = points[j];
                } else {
                    int kept = 0;
                    for (int j = 0; j < c.count; ++j) {
                        const auto n = c.other[j];
                        if (std::find(points.begin(), points.begin() + count, n) != points.begin() + count)
                            c.other[kept++] = n;
                    }
                    c.count = kept;
                }
            }
        };
        for_bilateral_goals(defender, remaining, add_window);

        int active = -1;
        auto left = candidates;
        for (int m; (m = left.pop()) >= 0;) {
            const auto& c = common[m];
            int next = m;
            if (c.count >= 0) {
                if (active < 0) active = m;
                for (int i = 0; i < c.count; ++i) {
                    const int n = c.other[i];
                    const auto& other = common[n];
                    const bool equivalent = std::find(other.other.begin(), other.other.begin() + other.count, m)
                                            != other.other.begin() + other.count;
                    if (!equivalent || n < m) {
                        next = n;
                        break;
                    }
                }
            }
            result.representative[m] = int16_t(next);
            if (next == m && c.count >= 0) result.kept.set(m);
        }
        if (active < 0) {
            active = candidates.first();
            result.kept.set(active);
        }

        left = candidates;
        for (int m; (m = left.pop()) >= 0;) {
            int r = common[m].count < 0 ? active : m;
            while (result.representative[r] != r) r = result.representative[r];
            result.representative[m] = int16_t(r);
        }
    }

auto GeniusPastimeSolver::Impl::solve_small_kernel(int p, int remaining, bool attack_turn) -> SmallKernelOutcome {
        if (remaining < 3 || remaining > 11 || stopped) return {};
        const int att_turns = attack_turn ? (remaining + 1) / 2 : remaining / 2;
        const int def_turns = attack_turn ? remaining / 2 : (remaining + 1) / 2;
        if (att_turns > 5 || def_turns > 5) return {};
        // The bitmask route is only worthwhile for small geometric frontiers.
        if (legal.count() > 32) {
            if (att_turns > 3 || def_turns > 3) return {};
            auto domain = moves[p][2];
            domain.add(moves[1-p][2]);
            if (att_turns >= 2) domain.add(moves[p][1]);
            if (att_turns >= 3) domain.add(moves[p][0]);
            if (def_turns >= 2) domain.add(moves[1-p][1]);
            if (def_turns >= 3) domain.add(moves[1-p][0]);
            if (domain.count() > 16) return {};
        }
        auto att_ac = reachable_antichain(p, att_turns);
        if (att_ac.empty()) {
            ++stats->small_kernel_solves;
            return {SmallKernelOutcome::Kind::NoWin, -1};
        }
        auto def_ac = reachable_antichain(1 - p, def_turns);
        Moves active_dom;
        for (const auto& s : att_ac) active_dom.add(s);
        for (const auto& t : def_ac) active_dom.add(t);
        const int k = active_dom.count();
        const int inert_count = legal.count() - k;

        if (probe_semantic_disproof(p, remaining, attack_turn, inert_count, active_dom, att_ac, def_ac)) {
            return {SmallKernelOutcome::Kind::NoWin, -1};
        }
        if (k > 16 || att_ac.size() > 32 || def_ac.size() > 32) return {};

        std::array<int, 16> bit_to_cell{};
        std::array<int8_t, MaxCells> cell_to_bit;
        {
            auto copy = active_dom;
            for (int b = 0, m; (m = copy.pop()) >= 0; ++b) {
                bit_to_cell[b] = m;
                cell_to_bit[m] = int8_t(b);
            }
        }
        std::vector<uint32_t> a_masks, d_masks;
        a_masks.reserve(att_ac.size());
        d_masks.reserve(def_ac.size());
        for (auto s : att_ac) {
            uint32_t mask = 0u;
            for (int m; (m = s.pop()) >= 0;) mask |= 1u << cell_to_bit[m];
            a_masks.push_back(mask);
        }
        for (auto t : def_ac) {
            uint32_t mask = 0u;
            for (int m; (m = t.pop()) >= 0;) mask |= 1u << cell_to_bit[m];
            d_masks.push_back(mask);
        }
        // Equal canonical objective lists describe the same bounded game,
        // even if the corresponding cells are unrelated geometrically.
        detail::IncidenceKey incidence;
        detail::IncidenceKey* reuse = nullptr;
        if (remaining >= 5 && k <= 12) {
            incidence = detail::incidence_key(a_masks, d_masks, k, remaining, inert_count, attack_turn);
            if (incidence.vertices) {
                reuse = &cold().incidence_disproofs[detail::incidence_digest(incidence) & (cold().incidence_disproofs.size() - 1)];
                if (*reuse == incidence) {
                    ++stats->incidence_cache_hits;
                    return {SmallKernelOutcome::Kind::NoWin, -1};
                }
            }
        }
        auto inert_cells = legal;
        inert_cells.remove(active_dom);
        const int first_inert = inert_cells.first();
        const uint32_t all_mask = (k == 32) ? ~0u : ((1u << k) - 1u);

        if (kernel_scratch.empty()) kernel_scratch.resize(KernelTTSize);
        if (++kernel_generation == 0) {
            std::fill(kernel_scratch.begin(), kernel_scratch.end(), KernelMemo{});
            ++kernel_generation;
        }
        const auto generation = kernel_generation;
        int knodes = 0;
        bool aborted = false;

        auto rec = [&](auto& self, uint32_t am, uint32_t dm, int inert_left, int rem,
                       bool aturn, int& out_bit) -> int8_t {
            if (++knodes > 12000 || ((knodes & 255) == 0 && Clock::now() >= deadline)) {
                aborted = true;
                return -1;
            }
            for (uint32_t w : a_masks) if ((am & w) == w) return 1;
            for (uint32_t w : d_masks) if ((dm & w) == w) return 0;
            if (rem == 0) return 0;
            const uint32_t free_m = all_mask & ~(am | dm);
            const int eff_inert = std::min(inert_left, rem);
            if (!free_m && eff_inert == 0) return 0;

            const uint64_t kkey = uint64_t(am) | (uint64_t(dm) << 16) |
                                  (uint64_t(eff_inert) << 32) | (uint64_t(rem) << 40) |
                                  (uint64_t(aturn) << 48);
            auto& slot = kernel_scratch[mix(kkey) & (KernelTTSize - 1)];
            if (slot.generation == generation && slot.key == kkey && out_bit == -2) return slot.result;
            const auto record = [&](int8_t result) -> int8_t {
                slot = {kkey, generation, result};
                return result;
            };

            const auto& own_w = aturn ? a_masks : d_masks;
            const auto& opp_w = aturn ? d_masks : a_masks;
            const uint32_t own_m = aturn ? am : dm;
            const uint32_t opp_m = aturn ? dm : am;
            uint32_t own_win = 0u, opp_win = 0u;
            for (uint32_t w : own_w) {
                if (w & opp_m) continue;
                const uint32_t need = w & ~own_m;
                if (need && !(need & (need - 1))) own_win |= need;
            }
            if (own_win) {
                if (aturn && out_bit != -2) out_bit = std::countr_zero(own_win);
                return record(aturn ? 1 : 0);
            }
            if (rem == 1) return record(0);
            for (uint32_t w : opp_w) {
                if (w & own_m) continue;
                const uint32_t need = w & ~opp_m;
                if (need && !(need & (need - 1))) opp_win |= need;
            }
            if (std::popcount(opp_win) >= 2) {
                return record(aturn ? 0 : 1);
            }
            // Fast potential cut inside bitmask kernel.
            const int cur_at = aturn ? (rem + 1) / 2 : rem / 2;
            uint32_t pot = 0u;
            for (uint32_t w : a_masks) {
                if (w & dm) continue;
                const int gap = std::popcount(w & ~am);
                if (gap <= cur_at) pot += 1u << (5 - gap);
            }
            if ((!aturn && pot < 32u) || (aturn && pot < 16u)) {
                return record(0);
            }

            const uint32_t move_mask = opp_win ? opp_win : free_m;
            const bool allow_inert = (!opp_win) && (eff_inert > 0);
            int dummy = -2;
            if (aturn) {
                for (uint32_t iter = move_mask; iter; iter &= iter - 1) {
                    const int b = std::countr_zero(iter);
                    const int8_t r = self(self, am | (1u << b), dm, eff_inert, rem - 1, false, dummy);
                    if (aborted) return -1;
                    if (r == 1) {
                        if (out_bit != -2) out_bit = b;
                        return record(1);
                    }
                }
                if (allow_inert) {
                    const int8_t r = self(self, am, dm, eff_inert - 1, rem - 1, false, dummy);
                    if (aborted) return -1;
                    if (r == 1) {
                        if (out_bit != -2) out_bit = -1;
                        return record(1);
                    }
                }
                return record(0);
            } else {
                for (uint32_t iter = move_mask; iter; iter &= iter - 1) {
                    const int b = std::countr_zero(iter);
                    const int8_t r = self(self, am, dm | (1u << b), eff_inert, rem - 1, true, dummy);
                    if (aborted) return -1;
                    if (r == 0) return record(0);
                }
                if (allow_inert) {
                    const int8_t r = self(self, am, dm, eff_inert - 1, rem - 1, true, dummy);
                    if (aborted) return -1;
                    if (r == 0) return record(0);
                }
                return record(1);
            }
        };

        int win_bit = -1;
        const int8_t ans = rec(rec, 0u, 0u, inert_count, remaining, attack_turn, win_bit);
        if (aborted || ans < 0) return {};
        ++stats->small_kernel_solves;
        if (ans == 0) {
            if (reuse) *reuse = incidence;
            store_semantic_disproof(p, remaining, attack_turn, inert_count, active_dom,
                                    std::move(att_ac), std::move(def_ac));
            return {SmallKernelOutcome::Kind::NoWin, -1};
        }
        const int real_mv = (win_bit >= 0) ? bit_to_cell[win_bit] : first_inert;
        return {SmallKernelOutcome::Kind::Win, real_mv};
    }

}  // namespace gomoku
