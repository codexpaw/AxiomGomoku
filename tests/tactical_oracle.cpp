#include "gomoku_tactics.h"
#include "pairing_cut.h"
#include "incidence_key.h"
#include "rank_three_cut.h"
#include <algorithm>
#include <array>
#include <bit>
#include <random>
#include <cstdlib>
#include <iostream>
#include <vector>

using gomoku::GeniusPastimeSolver;

namespace {
constexpr int Size = 11;
constexpr int Row = 5;
using Line = std::array<int, Size>;

bool has_five(const Line& line, int player) {
    int run = 0;
    for (int cell : line) {
        run = cell == player ? run + 1 : 0;
        if (run >= 5) return true;
    }
    return false;
}

std::vector<int> wins(Line line, int player) {
    std::vector<int> result;
    for (int m = 0; m < Size; ++m) {
        if (line[m] != 0) continue;
        line[m] = player;
        if (has_five(line, player)) result.push_back(m);
        line[m] = 0;
    }
    return result;
}

[[noreturn]] void fail(int state, int player, const char* category) {
    std::cerr << "ternary state " << state << " player " << player << " mismatch: " << category << '\n';
    std::exit(1);
}

std::vector<int> row_moves(const std::vector<int>& points) {
    std::vector<int> result;
    for (auto m : points) if (m / Size == Row) result.push_back(m % Size);
    return result;
}
// Independent bounded minimax with all legal moves. Its representation
// uses whole-board bit masks and never uses tactical categories or cut points.
struct BoundedOracle {
    const int size;
    const uint64_t board_mask;
    std::vector<uint64_t> lines;

    explicit BoundedOracle(int n) : size(n), board_mask(n == 8 ? ~uint64_t{0} : (uint64_t{1} << (n * n)) - 1) {
        constexpr int dr[]{0, 1, 1, 1}, dc[]{1, 0, 1, -1};
        for (int r = 0; r < n; ++r) {
            for (int c = 0; c < n; ++c) {
                for (int d = 0; d < 4; ++d) {
                    const int y = r + 4 * dr[d], x = c + 4 * dc[d];
                    if (y >= n || x < 0 || x >= n) continue;
                    uint64_t line = 0;
                    for (int i = 0; i < 5; ++i)
                        line |= uint64_t{1} << ((r + i * dr[d]) * n + c + i * dc[d]);
                    lines.push_back(line);
                }
            }
        }
    }

    bool won(uint64_t stones) const {
        return std::any_of(lines.begin(), lines.end(), [&](uint64_t line) { return (line & stones) == line; });
    }

    bool wins(uint64_t attacker, uint64_t defender, int depth, bool attack_turn) const {
        if (won(attacker)) return true;
        if (won(defender) || depth == 0) return false;
        auto free = board_mask & ~(attacker | defender);
        if (!free) return false;
        for (; free; free &= free - 1) {
            const uint64_t move = free & -free;
            const auto result = attack_turn ? wins(attacker | move, defender, depth - 1, false)
                                            : wins(attacker, defender | move, depth - 1, true);
            if (result == attack_turn) return result;
        }
        return !attack_turn;
    }
};

void check_pairing_certificates() {
    constexpr uint64_t board = 31;
    std::vector<uint64_t> triples;
    for (uint64_t edge = 1; edge <= board; ++edge)
        if (std::popcount(edge) == 3) triples.push_back(edge);
    int certificates = 0;
    for (uint32_t graph = 1; graph < (uint32_t(1) << triples.size()); ++graph) {
        std::vector<uint64_t> edges;
        for (uint32_t left = graph; left; left &= left - 1)
            edges.push_back(triples[std::countr_zero(left)]);
        int budget = 64;
        const auto uncovered = (uint32_t(1) << edges.size()) - 1;
        if (!gomoku::detail::pairing_cover(edges, uncovered, 0, budget)) continue;
        auto wins = [&](auto self, uint64_t maker, uint64_t breaker, bool attack_turn) -> bool {
            for (auto edge : edges)
                if ((maker & edge) == edge) return true;
            auto free = board & ~(maker | breaker);
            if (!free) return false;
            for (; free; free &= free - 1) {
                const auto bit = free & -free;
                const auto won = attack_turn ? self(self, maker | bit, breaker, false)
                                             : self(self, maker, breaker | bit, true);
                if (won == attack_turn) return won;
            }
            return !attack_turn;
        };
        if (wins(wins, 0, 0, true) || wins(wins, 0, 0, false))
            fail(int(graph), 0, "a pairing certificate admitted a Maker win");
        ++certificates;
    }
    if (certificates < 100) fail(0, 0, "missing matching coverage");
    // Every edge of this triangle requires its own pair; they overlap.
    const std::array<uint64_t, 3> triangle{3, 5, 6};
    int budget = 64;
    if (gomoku::detail::pairing_cover(triangle, 7, 0, budget))
        fail(0, 0, "overlapping pairs were accepted");
    std::cout << certificates << " pairing certificates verified by independent Maker-Breaker minimax\n";
}

void check_adjacent_axis_pairing() {
    constexpr unsigned gain = 1u << 4;
    int configurations = 0;
    for (int state = 0; state < 6561; ++state) {
        unsigned empty = gain, maker = 0, breaker = 0;
        int code = state;
        for (int m = 0; m < 9; ++m) {
            if (m == 4) continue;
            auto& set = code % 3 == 0 ? empty : code % 3 == 1 ? maker : breaker;
            set |= 1u << m;
            code /= 3;
        }
        std::array<unsigned, 8> ordered;
        int count = 0;
        for (auto left = empty ^ gain; left; left &= left - 1)
            ordered[count++] = left & -left;

        for (int start = 0; start <= 4; ++start) {
            const unsigned window = 31u << start;
            if ((breaker & window) || std::popcount(maker & window) != 1) continue;
            const unsigned goal = (empty ^ gain) & window;
            for (unsigned reserve = goal;; reserve = (reserve - 1) & goal) {
                unsigned expected = 0;
                for (int phase : {0, 1}) {
                    for (int i = phase; i + 1 < count; i += 2) {
                        const auto pair = ordered[i] | ordered[i + 1];
                        if ((pair & goal) == pair && !(pair & reserve)) expected |= 1u << phase;
                    }
                }
                const int prefix = std::popcount(empty & ((1u << start) - 1));
                const auto actual = gomoku::detail::adjacent_pair_phases(
                    (empty & window) >> start, gain >> start, reserve >> start, prefix);
                if (actual != expected || (!reserve && actual != 3))
                    fail(state, start, "axis parity differed from actual consecutive-pair coverage");
                ++configurations;
                if (!reserve) break;
            }
        }
    }
    std::cout << configurations << " axial parity constraints checked against explicit pairings\n";
}

void check_pairing_product() {
    std::mt19937 rng(47321);
    constexpr unsigned board = 255, core = 15;
    int certificates = 0;
    for (int sample = 0; sample < 1024; ++sample) {
        gomoku::detail::RankThreeCut inner;
        std::vector<unsigned> edges;
        for (unsigned e = 1; e <= core; ++e)
            if (std::popcount(e) <= 3 && rng() % 7 == 0) {
                edges.push_back(e);
                inner.add(e);
            }
        const auto cut = inner.defense_cut();
        if (!cut) continue;
        // Each outside pair can guard more than one edge, including
        // triples which also contain a vertex of the reserved core.
        for (unsigned pair : {48, 192})
            for (unsigned point = 1; point <= board; point <<= 1)
                if (!(point & pair) && rng() % 2 == 0) edges.push_back(point | pair);
        auto wins = [&](auto self, unsigned att, unsigned def, int turns, bool attack_turn) -> bool {
            for (unsigned e : edges)
                if ((att & e) == e) return true;
            if (!turns) return false;
            auto free = board & ~(att | def);
            if (!free) return false;
            for (; free; free &= free - 1) {
                const auto m = free & -free;
                const bool win = attack_turn ? self(self, att | m, def, turns - 1, false)
                                             : self(self, att, def | m, turns, true);
                if (win == attack_turn) return win;
            }
            return !attack_turn;
        };
        if (wins(wins, 0, unsigned(*cut), 3, true))
            fail(sample, 0, "the reserved core plus disjoint pairings admitted a win");
        ++certificates;
    }
    if (certificates < 300) fail(0, 0, "missing composed-pairing coverage");
    std::cout << certificates << " core-and-axis defensive products checked by independent minimax\n";
}

void check_axial_board_cut() {
    int8_t grid[25][25]{};
    grid[3][3] = 1;
    GeniusPastimeSolver solver(7);
    solver.set_board_fast(grid, 7);
    const auto result = solver.solve_bounded(1, 7, 1000);
    if (result.status != gomoku::TSS_NONE || solver.telemetry.rank_four_gains_pruned != 48 ||
        solver.telemetry.place_count != 0 || solver.telemetry.exhaustive_plies != 7)
        fail(0, 0, "the isolated-axis certificate did not remove every four-turn gain");
}

void check_rank_three_cut() {
    std::mt19937 rng(12971);
    int cases = 0;
    auto compare = [&](const std::vector<uint64_t>& edges, uint64_t board) {
        gomoku::detail::RankThreeCut graph;
        for (const auto e : edges)
            if (!graph.add(e)) fail(cases, 0, "rank-three setup overflow");
        auto exhaustive = [&](auto self, uint64_t maker, uint64_t breaker,
                              int turns, bool attack_turn) -> bool {
            for (auto e : edges)
                if ((maker & e) == e) return true;
            if (turns == 0) return false;
            auto free = board & ~(maker | breaker);
            if (!free) return false;
            for (; free; free &= free - 1) {
                const auto m = free & -free;
                const auto won = attack_turn ? self(self, maker | m, breaker, turns - 1, false)
                                             : self(self, maker, breaker | m, turns, true);
                if (won == attack_turn) return won;
            }
            return !attack_turn;
        };
        if (bool(graph.attack_plan()) != exhaustive(exhaustive, 0, 0, 3, true) ||
            graph.defender_can_hold() == exhaustive(exhaustive, 0, 0, 3, false))
            fail(cases, 0, "rank-three verdict mismatched independent subset minimax");
        uint64_t active = 0;
        for (auto e : edges) active |= e;
        for (auto rest = active; rest; rest &= rest - 1) {
            const auto gain = rest & -rest;
            if (bool(graph.plan_after_gain(gain)) != exhaustive(exhaustive, gain, 0, 2, false))
                fail(cases, 0, "rank-three gain filter mismatched legal alternatives");
        }
        const auto inert = board & ~active;
        if (inert && graph.can_win_after_pass() != exhaustive(exhaustive, inert & -inert, 0, 2, false))
            fail(cases, 0, "rank-three pass filter mismatched legal alternatives");
        const auto support = graph.attack_plan();
        for (auto rest = support ? board & ~support : 0; rest; rest &= rest - 1)
            if (!exhaustive(exhaustive, 0, rest & -rest, 3, true))
                fail(cases, 0, "rank-three proof support omitted a valid cut");
        ++cases;
    };

    std::vector<uint64_t> edges;
    std::vector<uint64_t> pool;
    for (uint64_t e = 1; e < 16; ++e)
        if (std::popcount(e) <= 3) pool.push_back(e);
    for (uint32_t graph = 0; graph < (uint32_t{1} << pool.size()); ++graph) {
        edges.clear();
        for (auto left = graph; left; left &= left - 1)
            edges.push_back(pool[std::countr_zero(left)]);
        compare(edges, (graph % 2) ? 15 : 63);
    }
    for (int sample = 0; sample < 4096; ++sample) {
        const auto board = (uint64_t{1} << (5 + sample % 4)) - 1;
        edges.clear();
        for (auto e = 1ULL; e <= board; ++e)
            if (const int rank = std::popcount(e); rank <= 3 && rng() % (1u << (5 - rank)) == 0)
                edges.push_back(e);
        compare(edges, board);
    }
    std::cout << cases << " independent rank-three graph comparisons\n";
}

void check_incidence_keys() {
    const std::array<uint32_t, 3> attack{0b0011, 0b0101, 0b1110};
    const std::array<uint32_t, 2> defense{0b0110, 0b1001};
    const auto ref = gomoku::detail::incidence_key(attack, defense, 4, 7, 9, true);
    const std::array<int, 4> labels{1, 3, 0, 2};
    auto relabel = [&](auto edges) {
        std::reverse(edges.begin(), edges.end());
        for (auto& edge : edges) {
            uint32_t mapped = 0;
            for (int i = 0; i < 4; ++i)
                if (edge & (1u << i)) mapped |= 1u << labels[i];
            edge = mapped;
        }
        return edges;
    };
    const auto a = relabel(attack);
    const auto d = relabel(defense);
    if (ref != gomoku::detail::incidence_key(a, d, 4, 7, 10, true))
        fail(0, 0, "relabeled objective graph was not recognized");
    if (ref == gomoku::detail::incidence_key(a, d, 4, 7, 1, true) ||
        ref == gomoku::detail::incidence_key(a, d, 4, 7, 10, false) ||
        ref == gomoku::detail::incidence_key(a, d, 4, 6, 10, true) ||
        ref == gomoku::detail::incidence_key(d, a, 4, 7, 10, true))
        fail(0, 0, "different tempo, horizon, turn or objective polarity was conflated");
}

void check_defense_dominance() {
    // Directly test the substitution rule on arbitrary colored goal families.
    std::mt19937 rng(59401);
    constexpr uint32_t board = 63;
    int transfers = 0;
    for (int sample = 0; sample < 4096; ++sample) {
        std::array<std::vector<uint32_t>, 2> goals;
        const int remaining = 4 + sample % 3;
        for (int p : {0, 1})
            for (uint32_t e = 1; e <= board; ++e)
                if (std::popcount(e) <= (remaining + p) / 2 && rng() % 14 == 0) goals[p].push_back(e);
        auto wins = [&](auto&& self, uint32_t attacker, uint32_t defender, int rem, bool aturn) -> bool {
            for (auto e : goals[0]) if ((attacker & e) == e) return true;
            for (auto e : goals[1]) if ((defender & e) == e) return false;
            if (!rem) return false;
            auto free = board & ~(attacker | defender);
            if (!free) return false;
            for (; free; free &= free - 1) {
                const auto m = free & -free;
                const bool result = aturn ? self(self, attacker | m, defender, rem - 1, false)
                                         : self(self, attacker, defender | m, rem - 1, true);
                if (result == aturn) return result;
            }
            return !aturn;
        };
        for (uint32_t r = 1; r <= board; r <<= 1) {
            if (!wins(wins, 0, r, remaining - 1, true)) continue;
            for (uint32_t m = 1; m <= board; m <<= 1) {
                if (r == m) continue;
                bool dominates = true;
                for (const auto& family : goals)
                    for (auto e : family)
                        if ((e & m) && !(e & r)) dominates = false;
                if (!dominates) continue;
                if (!wins(wins, 0, m, remaining - 1, true))
                    fail(sample, 0, "domination omitted a refuting defense");
                ++transfers;
            }
        }
    }
    if (transfers < 100) fail(0, 0, "missing abstract defense transfers");

    // This 11-ply win has a root reply transferred with a 7-ply child proof.
    int8_t grid[25][25]{};
    uint64_t attacker = 0, defender = 0;
    for (int m : {26, 27, 34, 35, 36}) {
        grid[m / 8][m % 8] = 1;
        attacker |= uint64_t{1} << m;
    }
    for (int m : {9, 19, 29, 33, 41}) {
        grid[m / 8][m % 8] = -1;
        defender |= uint64_t{1} << m;
    }
    GeniusPastimeSolver solver(8);
    solver.set_board_fast(grid, 8);
    const auto result = solver.solve_bounded(1, 11, 1000);
    if (result.status != gomoku::TSS_WIN || !result.proof || result.proof->aliases.empty() ||
        solver.telemetry.short_proof_defenses == 0)
        fail(0, 0, "missing depth-sensitive proof transfer");

    const BoundedOracle oracle(8);
    const auto& alias = result.proof->aliases.back();
    const auto& [representative, child] = result.proof->responses[alias.response_index];
    const int reply = solver.query_proof_move(alias.move);
    const int expected = gomoku::swap_proof_move(child->my_move, {representative, alias.move});
    if (reply != expected || (uint64_t{1} << reply) & (attacker | defender | (uint64_t{1} << alias.move)))
        fail(0, 0, "translated proof move was not legal");
    attacker |= (uint64_t{1} << result.best_move) | (uint64_t{1} << reply);
    defender |= uint64_t{1} << alias.move;
    if (!oracle.wins(attacker, defender, child->depth - 1, false))
        fail(0, 0, "lifted proof move failed in the actual position");

    // Two swaps sharing a cell must compose in reverse order on output.
    solver.reset_proof_tree();
    auto root = std::make_shared<gomoku::ProofNode>();
    auto middle = std::make_shared<gomoku::ProofNode>();
    auto leaf = std::make_shared<gomoku::ProofNode>();
    root->my_move = 10; root->depth = 5;
    middle->my_move = 11; middle->depth = 3;
    leaf->my_move = 5; leaf->depth = 1;
    root->responses.emplace_back(3, middle);
    root->aliases.push_back({5, 0});
    middle->responses.emplace_back(7, leaf);
    middle->aliases.push_back({5, 0});
    solver.active_proof = root;
    if (solver.query_proof_move(5) != 11 || solver.query_proof_move(3) != 7)
        fail(0, 0, "nested defense swaps composed incorrectly");
    std::cout << transfers << " bilateral dominance transfers checked by independent minimax\n";
}

void check_bounded() {
    std::mt19937 rng(61049);
    int cases = 0;
    uint64_t cuts = 0, gains = 0, quiet = 0, pot = 0, cnt3 = 0, dom = 0;
    uint64_t comp = 0, pair = 0, sem = 0, kern = 0, vcf = 0, gift = 0, weighted = 0, incidence = 0;
    uint64_t rank_three = 0;
    for (int n : {5, 6, 7}) {
        BoundedOracle reference(n);
        GeniusPastimeSolver solver(n);
        std::vector<int> points(n * n);
        for (int i = 0; i < n * n; ++i) points[i] = i;
        for (int sample = 0; sample < 400;) {
            int8_t board[25][25]{};
            std::array<uint64_t, 2> stones{};
            std::shuffle(points.begin(), points.end(), rng);
            const int empties = 7 + sample % 3;
            for (int i = empties; i < n * n; ++i) {
                const int m = points[i], p = i % 2;
                stones[p] |= uint64_t{1} << m;
                board[m / n][m % n] = p ? -1 : 1;
            }
            if (reference.won(stones[0]) || reference.won(stones[1])) continue;
            ++sample;
            for (const int p : {0, 1}) {
                for (const int horizon : {3, 5, 6, 7, 9}) {
                    solver.set_board_fast(board, n);
                    const auto result = solver.solve_bounded(p ? -1 : 1, horizon, 1000.0);
                    const bool expected = reference.wins(stones[p], stones[1 - p], horizon, true);
                    if (result.status == gomoku::TSS_TIMEOUT || (result.status == gomoku::TSS_WIN) != expected ||
                        (expected && !reference.wins(stones[p] | (uint64_t{1} << result.best_move),
                                                      stones[1 - p], horizon - 1, false))) {
                        std::cerr << "bounded minimax mismatch on " << n << "x" << n << " sample " << sample
                                  << " turn " << p << " horizon " << horizon << '\n';
                        std::exit(1);
                    }
                    cuts += solver.telemetry.window_cut_prunes;
                    gains += solver.telemetry.horizon_prunes;
                    quiet += solver.telemetry.quiet_orbit_prunes;
                    pot += solver.telemetry.potential_prunes;
                    cnt3 += solver.telemetry.three_gap_count_prunes;
                    dom += solver.telemetry.dominance_prunes;
                    comp += solver.telemetry.component_prunes;
                    pair += solver.telemetry.pairing_prunes;
                    gift += solver.telemetry.cut_gift_prunes;
                    vcf += solver.telemetry.vcf_transfer_hits;
                    sem += solver.telemetry.semantic_cache_hits;
                    weighted += solver.telemetry.weighted_defense_prunes;
                    incidence += solver.telemetry.incidence_cache_hits;
                    kern += solver.telemetry.small_kernel_solves;
                    rank_three += solver.telemetry.rank_three_prunes;
                    if (horizon == 7 && sample % 4 == 1) {
                        const auto tactical = solver.solve_dfpn(p ? -1 : 1, horizon, 1000.0, -1);
                        if (tactical.status == gomoku::TSS_WIN &&
                            (!expected || tactical.best_move < 0 || tactical.best_move >= n * n ||
                             !reference.wins(stones[p] | (uint64_t{1} << tactical.best_move),
                                             stones[1 - p], horizon - 1, false)))
                            fail(sample, p, "df-pn proof mismatched exact game tree");
                    }
                    ++cases;
                }
            }
        }
    }
    if (rank_three == 0) fail(0, 0, "missing board coverage for rank-three pruning");
    std::cout << cases << " independent minimax comparisons"
              << " cuts=" << cuts << " gains=" << gains << " quiet=" << quiet
              << " pot=" << pot << " cnt3=" << cnt3 << " dom=" << dom << " comp=" << comp
              << " pair=" << pair << " gift=" << gift << " vcf=" << vcf
              << " sem=" << sem << " kern=" << kern << " weighted=" << weighted << " incidence=" << incidence << " rank-three=" << rank_three << '\n';
    if (!pot || !kern) fail(0, 0, "missing potential or small-kernel coverage");
}
}  // namespace

int main() {
    GeniusPastimeSolver solver(Size);
    int tested = 0;
    for (int state = 0; state < 59049; ++state) {
        Line line{};
        int8_t grid[25][25]{};
        int ternary = state;
        for (int c = 0; c < Size; ++c) {
            if (c == Size / 2) continue;
            line[c] = grid[Row][c] = ternary % 3 - 1;
            ternary /= 3;
        }
        solver.set_board_fast(grid, Size);
        for (int p : {1, -1}) {
            if (has_five(line, p) || has_five(line, -p)) continue;
            const auto initial = wins(line, p);
            const auto opp_initial = wins(line, -p);
            const auto categories = solver.get_parallel_candidate_threats(p);
            if (initial != row_moves(categories.step1_fives)) fail(state, p, "completion");

            if (opp_initial.empty()) {
                std::vector<int> exp_four_blocks, exp_three_blocks;
                for (int m = 0; m < Size; ++m) {
                    if (line[m]) continue;
                    line[m] = -p;
                    const auto endpoints = wins(line, -p);
                    if (!endpoints.empty()) {
                        exp_four_blocks.push_back(m);
                        exp_four_blocks.insert(exp_four_blocks.end(), endpoints.begin(), endpoints.end());
                    } else {
                        for (int f = 0; f < Size; ++f) {
                            if (line[f]) continue;
                            line[f] = -p;
                            const auto after = wins(line, -p);
                            line[f] = 0;
                            if (after.size() >= 2) {
                                line[m] = 0;
                                line[f] = -p;
                                const auto before = wins(line, -p);
                                line[f] = 0;
                                line[m] = -p;
                                if (std::any_of(after.begin(), after.end(), [&](int w) {
                                    return std::find(before.begin(), before.end(), w) == before.end();
                                })) {
                                    exp_three_blocks.push_back(m);
                                    exp_three_blocks.push_back(f);
                                    exp_three_blocks.insert(exp_three_blocks.end(), after.begin(), after.end());
                                }
                            }
                        }
                    }
                    line[m] = 0;
                }
                std::sort(exp_four_blocks.begin(), exp_four_blocks.end());
                exp_four_blocks.erase(std::unique(exp_four_blocks.begin(), exp_four_blocks.end()), exp_four_blocks.end());
                std::sort(exp_three_blocks.begin(), exp_three_blocks.end());
                exp_three_blocks.erase(std::unique(exp_three_blocks.begin(), exp_three_blocks.end()), exp_three_blocks.end());
                if (exp_four_blocks != row_moves(categories.step4_four_blocks)) fail(state, p, "four_blocks");
                if (exp_three_blocks != row_moves(categories.step6_three_blocks)) fail(state, p, "three_blocks");
            }

            if (!initial.empty()) continue;
            std::vector<int> singles, doubles, threes;
            for (int m = 0; m < Size; ++m) {
                if (line[m]) continue;
                line[m] = p;
                const auto endpoints = wins(line, p);
                if (endpoints.size() == 1) singles.push_back(m);
                else if (endpoints.size() > 1) doubles.push_back(m);
                else {
                    for (int f = 0; f < Size; ++f) {
                        if (line[f]) continue;
                        line[f] = p;
                        const bool fork = wins(line, p).size() >= 2;
                        line[f] = 0;
                        if (fork) {
                            line[m] = 0;
                            line[f] = p;
                            const auto before = wins(line, p);
                            line[f] = 0;
                            line[m] = p;
                            const auto after_line = [&] { auto copy = line; copy[f] = p; return copy; }();
                            const auto after = wins(after_line, p);
                            if (std::any_of(after.begin(), after.end(), [&](int w) {
                                return std::find(before.begin(), before.end(), w) == before.end();
                            })) { threes.push_back(m); break; }
                        }
                    }
                }
                line[m] = 0;
            }
            if (singles != row_moves(categories.step3_rush_fours)) fail(state, p, "single four");
            if (doubles != row_moves(categories.step3_my_multi_fours)) fail(state, p, "double four");
            if (threes != row_moves(categories.step5_threes)) fail(state, p, "three");
        }
        ++tested;
    }
    std::cout << tested << " ternary states checked in both colors (attack + defense blocks)\n";
    check_bounded();
    check_pairing_certificates();
    check_incidence_keys();
    check_rank_three_cut();
    check_adjacent_axis_pairing();
    check_axial_board_cut();
    check_pairing_product();
    check_defense_dominance();
}
