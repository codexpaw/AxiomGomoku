#include "native_search.h"
#include "search_score.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <future>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef GOMOKU_WITH_ONNX
#include <onnxruntime_cxx_api.h>
#endif

namespace gomoku {
namespace {
using Clock = std::chrono::steady_clock;

uint64_t splitmix64(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

std::vector<float> encode(const RuleBoard& board, int player, const std::vector<int>& legal) {
    const int n = board.size(), count = n * n;
    std::vector<float> features(10 * count, 0);
    std::vector<int> stones, live;
    constexpr int dr[]{0, 1, 1, 1};
    constexpr int dc[]{1, 0, 1, -1};
    for (int m = 0; m < count; ++m) {
        const int stone = board.at(m);
        features[m] = stone == player;
        features[count + m] = stone == -player;
        features[6 * count + m] = player == 1;
        features[9 * count + m] = 1;
        if (!stone) continue;
        stones.push_back(m);
        for (int axis = 0; axis < 4; ++axis) {
            int span = 1;
            for (const int sign : {-1, 1}) {
                int r = m / n + sign * dr[axis], c = m % n + sign * dc[axis];
                while (r >= 0 && r < n && c >= 0 && c < n && board.at(r * n + c) != -stone) {
                    ++span;
                    r += sign * dr[axis];
                    c += sign * dc[axis];
                }
            }
            if (span >= 5) { live.push_back(m); break; }
        }
    }
    for (const int m : legal) features[7 * count + m] = 1;
    auto density = features.begin() + 8 * count;
    std::fill_n(density, count, stones.empty() ? 0.70f : 0.65f);
    if (live.empty()) live = stones;
    if (live.empty()) live.push_back((n / 2) * n + n / 2);
    for (const int point : live) {
        const int row = point / n, col = point % n;
        const int radius = stones.empty() ? 2 : 3;
        for (int r = std::max(0, row - radius); r <= std::min(n - 1, row + radius); ++r) {
            for (int c = std::max(0, col - radius); c <= std::min(n - 1, col + radius); ++c) {
                const float value = std::max(std::abs(row - r), std::abs(col - c)) <= 2 ? 1.0f : 0.85f;
                density[r * n + c] = std::max(density[r * n + c], value);
            }
        }
    }
    return features;
}

struct Edge {
    int move;
    float prior;
    int visits = 0;
    int target = -1;
};

struct Node {
    std::string position;
    int depth = 0;
    std::vector<Edge> edges;
    std::vector<int> parents;
    int visits = 0;
    float eval = 0.0f;
    float q = 0.0f;
    float q2 = 0.0f;
    float explored_prior = 0.0f;
    int8_t proven = 2;  // -1 loss, 0 draw, 1 win, 2 unknown
    int distance = 0;
    int proof_move = -1;
    bool expanded = false;
    bool dirty = false;
};

struct Shard {
    struct Choice {
        int move;
        float prior;
        int visits;
        float q_sum;
        float q2_sum;
        int8_t child_proven;
    };
    std::vector<Choice> choices;
    int visits = 0;
    int8_t root_proven = 2;
    int root_proof_move = -1;
};
}  // namespace

struct NativeSearch::Impl {
#ifdef GOMOKU_WITH_ONNX
    Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "gomoku"};
    Ort::Session session{nullptr};
    int size = 0;

    explicit Impl(const std::string& path) {
        Ort::SessionOptions options;
        options.SetIntraOpNumThreads(1);
        options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = Ort::Session(env, std::filesystem::path(path).c_str(), options);
        const auto input = session.GetInputTypeInfo(0);
        const auto shape = input.GetTensorTypeAndShapeInfo().GetShape();
        if (session.GetInputCount() != 1 || session.GetOutputCount() != 2 ||
            shape.size() != 4 || shape[1] != 10 || shape[2] < 5 || shape[2] > 25 || shape[2] != shape[3])
            throw std::invalid_argument("expected an exported Gomoku policy/WDL model");
        size = int(shape[2]);
    }

    float evaluate(const RuleBoard& board, int player, const std::vector<int>& legal, std::vector<Edge>& edges) {
        if (board.size() != size) throw std::invalid_argument("ONNX model was exported for another board size");
        auto input = encode(board, player, legal);
        const int64_t shape[]{1, 10, size, size};
        auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        auto tensor = Ort::Value::CreateTensor<float>(memory, input.data(), input.size(), shape, 4);
        const char* inputs[]{"features"};
        const char* outputs[]{"policy", "wdl"};
        const auto values = session.Run(Ort::RunOptions{nullptr}, inputs, &tensor, 1, outputs, 2);
        if (values[0].GetTensorTypeAndShapeInfo().GetElementCount() != size_t(size * size) ||
            values[1].GetTensorTypeAndShapeInfo().GetElementCount() != 3)
            throw std::runtime_error("invalid model output dimensions");
        const auto* policy = values[0].GetTensorData<float>();
        const auto* wdl = values[1].GetTensorData<float>();
        for (const int m : legal) {
            if (!std::isfinite(policy[m]) || policy[m] < 0) throw std::runtime_error("invalid model policy");
            edges.push_back({m, policy[m]});
        }
        const float value = wdl[0] - wdl[2];
        if (!std::isfinite(value) || std::abs(value) > 1.001f) throw std::runtime_error("invalid model WDL");
        return std::clamp(value, -1.0f, 1.0f);
    }
#else
    explicit Impl(const std::string&) { throw std::runtime_error("build with GOMOKU_ONNX_ROOT to use a model"); }
    float evaluate(const RuleBoard&, int, const std::vector<int>&, std::vector<Edge>&) { return 0; }
#endif
};

NativeSearch::NativeSearch(const std::string& path) {
    if (!path.empty()) model = std::make_unique<Impl>(path);
}
NativeSearch::~NativeSearch() = default;
bool NativeSearch::neural() const { return bool(model); }

NativeSearchResult NativeSearch::search(RuleBoard board, int player, int milliseconds, int simulations, int shards,
                                        const NativeEvaluator& evaluator) const {
    if (board.winner()) return {};
    auto root_moves = board.legal(player);
    if (root_moves.empty()) return {};
    const auto immediate = [](int move, float value) {
        // The shortcut selected a concrete action without running a playout.
        // Include it in the public action list, but do not synthesize visits.
        return NativeSearchResult{move, 0, value, {{move, 0, 1.0f, value}}};
    };
    for (const int m : root_moves)
        if (board.judge(m, player) == MoveResult::Win) return immediate(m, 1.0f);
    // A mandatory block can be returned before creating the search graph.
    int opposing_win = -1;
    for (int m = 0; m < board.size() * board.size(); ++m) {
        if (board.judge(m, -player) != MoveResult::Win) continue;
        if (opposing_win >= 0) return immediate(root_moves.front(), -1.0f);
        opposing_win = m;
    }
    if (opposing_win >= 0 && std::find(root_moves.begin(), root_moves.end(), opposing_win) != root_moves.end())
        return immediate(opposing_win, 0.0f);
    if (milliseconds <= 0) {
        const int middle = board.size() / 2;
        const auto distance = [&](int m) {
            return std::abs(m / board.size() - middle) + std::abs(m % board.size() - middle);
        };
        return immediate(*std::min_element(root_moves.begin(), root_moves.end(),
                                           [&](int a, int b) { return distance(a) < distance(b); }), 0.0f);
    }

    const auto deadline = Clock::now() + std::chrono::milliseconds(std::max(0, milliseconds));
    // A shard needs one visit to expand the root and at least one more to
    // explore. With a small budget avoid launching root-only copies.
    // Python evaluators deliberately remain serial (callbacks need the GIL).
    const int jobs = evaluator ? 1 : std::clamp(shards, 1, std::min(8, std::max(1, simulations / 2)));
    const auto play_shard = [&](int shard_id, int budget) {
        const int cells = board.size() * board.size();
        auto board_hash = [&](const RuleBoard& pos, int side) {
            uint64_t h = splitmix64(uint64_t(pos.size()) * 1315423911ULL + uint64_t(side == -1));
            for (int m = 0; m < cells; ++m) {
                const int s = pos.at(m);
                if (s) h ^= splitmix64(uint64_t(2 * m + (s == -1) + 7));
            }
            return h;
        };
        std::vector<Node> nodes;
        std::unordered_multimap<uint64_t, int> state_map;
        nodes.reserve(std::min(budget + 16, 4096));
        state_map.reserve(std::min(budget + 16, 4096));

        const uint64_t turn_key = splitmix64(uint64_t(board.size()) * 1315423911ULL) ^
                                  splitmix64(uint64_t(board.size()) * 1315423911ULL + 1);
        auto get_node = [&](const RuleBoard& pos, int side, uint64_t h) {
            auto key = pos.key(side);
            const auto [first, last] = state_map.equal_range(h);
            for (auto it = first; it != last; ++it)
                if (nodes[it->second].position == key) return it->second;
            const int id = int(nodes.size());
            nodes.push_back({.position = std::move(key), .depth = pos.stones()});
            state_map.emplace(h, id);
            return id;
        };
        auto refresh = [&](int idx) {
            auto& n = nodes[idx];
            if (n.edges.empty()) return;
            float total = n.eval, sq = n.eval * n.eval, explored = 0.0f;
            int visits = 1, shortest = std::numeric_limits<int>::max(), longest = -1;
            int draw_d = std::numeric_limits<int>::max();
            int win_m = -1, draw_m = -1, loss_m = -1;
            bool unknown = false;
            for (const auto& e : n.edges) {
                visits += e.visits;
                if (e.visits) explored += e.prior;
                if (e.target < 0) { unknown = true; continue; }
                const auto& ch = nodes[e.target];
                total -= e.visits * ch.q;
                sq += e.visits * ch.q2;
                const int d = 1 + ch.distance;
                if (ch.proven == -1 && d < shortest) { shortest = d; win_m = e.move; }
                else if (ch.proven == 1 && d > longest) { longest = d; loss_m = e.move; }
                else if (ch.proven == 0 && d < draw_d) { draw_d = d; draw_m = e.move; }
                else if (ch.proven == 2) unknown = true;
            }
            n.visits = visits;
            n.explored_prior = explored;
            n.q = total / visits;
            n.q2 = sq / visits;
            if (win_m >= 0) { n.proven = 1; n.proof_move = win_m; n.distance = shortest; }
            else if (!unknown) {
                n.proven = draw_m >= 0 ? 0 : -1;
                n.proof_move = draw_m >= 0 ? draw_m : loss_m;
                n.distance = draw_m >= 0 ? draw_d : longest;
            }
            if (n.proven != 2) { n.q = float(n.proven); n.q2 = n.q * n.q; }
        };

        const uint64_t root_hash = board_hash(board, player);
        const int root_id = get_node(board, player, root_hash);
        std::vector<int> dirty;
        size_t first_root_probe = 0;
        const uint64_t shard_key = jobs > 1
            ? splitmix64(root_hash ^ (0x9e3779b97f4a7c15ULL * uint64_t(shard_id + 1))) : 0;
        for (int simulation = 0; simulation < budget && (simulation == 0 || Clock::now() < deadline); ++simulation) {
            if (nodes[root_id].proven != 2) break;
            auto pos = board;
            int side = player;
            int curr = root_id;
            uint64_t hash = root_hash;
            std::vector<std::pair<int, size_t>> path;
            for (;;) {
                auto& node = nodes[curr];
                if (!node.expanded) {
                    node.expanded = true;
                    auto choices = path.empty() ? root_moves : pos.legal(side);
                    float value = 0.0f;
                    for (const int m : choices) {
                        if (pos.judge(m, side) == MoveResult::Win) {
                            node.edges.push_back({m, 1.0f});
                            node.proven = 1;
                            node.proof_move = m;
                            node.distance = 1;
                            value = 1.0f;
                            break;
                        }
                    }
                    if (choices.empty()) { node.proven = 0; node.distance = 0; value = 0.0f; }
                    if (!choices.empty() && node.edges.empty()) {
                        if (evaluator) {
                            const auto features = encode(pos, side, choices);
                            auto [policy, prediction] = evaluator(features);
                            if (policy.size() != size_t(pos.size() * pos.size()) || !std::isfinite(prediction) ||
                                std::abs(prediction) > 1.001f)
                                throw std::invalid_argument("invalid rule search evaluation");
                            value = std::clamp(prediction, -1.0f, 1.0f);
                            for (const int m : choices) {
                                if (!std::isfinite(policy[m]) || policy[m] < 0)
                                    throw std::invalid_argument("invalid rule search policy");
                                node.edges.push_back({m, policy[m]});
                            }
                        } else if (model) value = model->evaluate(pos, side, choices, node.edges);
                        else {
                            const auto f = encode(pos, side, choices);
                            const int n = pos.size();
                            for (const int m : choices) {
                                const int distance = std::abs(n / 2 - m / n) + std::abs(n / 2 - m % n);
                                node.edges.push_back({m, f[8 * n * n + m] / (1 + 0.2f * distance)});
                            }
                        }
                        float total = 0;
                        for (const auto& edge : node.edges) total += edge.prior;
                        if (total > 0) for (auto& edge : node.edges) edge.prior /= total;
                        else for (auto& edge : node.edges) edge.prior = 1.0f / node.edges.size();
                    }
                    node.eval = node.q = value;
                    node.q2 = value * value;
                    node.visits = 1;
                    if (curr == root_id && jobs > 1 && !node.edges.empty()) {
                        // Stratify just the opening probe over the top legal
                        // priors. Every edge remains eligible thereafter and
                        // the returned model priors are never perturbed.
                        const size_t roots = std::min<size_t>(jobs, node.edges.size());
                        std::vector<size_t> ranks(node.edges.size());
                        std::iota(ranks.begin(), ranks.end(), size_t(0));
                        std::partial_sort(ranks.begin(), ranks.begin() + roots, ranks.end(),
                            [&](size_t a, size_t b) {
                                const Edge& left = node.edges[a];
                                const Edge& right = node.edges[b];
                                return left.prior != right.prior ? left.prior > right.prior : left.move < right.move;
                            });
                        first_root_probe = ranks[size_t(shard_id) % roots];
                    }
                    break;
                }
                if (node.edges.empty() || node.proven != 2) break;
                const float total_v = float(std::max(1, node.visits - 1));
                const float fpu = search_score::first_play_urgency(node.q, node.explored_prior, false);
                const float var = search_score::variance(node.q2, node.q);
                const float scale = search_score::puct_scale(float(node.visits), var);
                const float expl = search_score::puct_exploration(1.5f, total_v, scale, total_v);
                size_t best = node.edges.size();
                float best_sc = -std::numeric_limits<float>::infinity();
                if (jobs > 1 && curr == root_id && simulation == 1) {
                    best = first_root_probe;
                } else {
                    // Equal PUCT scores can occur for symmetric positions and
                    // zero priors. Use a reproducible, shard-specific order
                    // without changing non-tied scores.
                    const auto tie_key = [&](int move) {
                        return splitmix64(hash ^ shard_key ^ (0xd1b54a32d192ed03ULL * uint64_t(move + 1)));
                    };
                    for (size_t i = 0; i < node.edges.size(); ++i) {
                        const auto& e = node.edges[i];
                        const Node* ch = e.target >= 0 ? &nodes[e.target] : nullptr;
                        if (ch && ch->proven == 1) continue;
                        const float q = (ch && ch->visits) ? -ch->q : fpu;
                        const float sc = search_score::edge_score(q, expl, e.prior, float(e.visits));
                        if (sc > best_sc || (jobs > 1 && best != node.edges.size() && sc == best_sc &&
                            tie_key(e.move) < tie_key(node.edges[best].move))) {
                            best_sc = sc;
                            best = i;
                        }
                    }
                }
                if (best == node.edges.size()) break;
                const int mv = node.edges[best].move;
                const auto status = pos.play(mv, side);
                if (status != MoveResult::Play && status != MoveResult::Win)
                    throw std::logic_error("invalid move in native search graph");
                hash ^= turn_key ^ splitmix64(uint64_t(2 * mv + (side == -1) + 7));
                int child_id = node.edges[best].target;
                if (child_id < 0) {
                    child_id = get_node(pos, -side, hash);
                    nodes[curr].edges[best].target = child_id;
                    auto& ps = nodes[child_id].parents;
                    if (std::find(ps.begin(), ps.end(), curr) == ps.end()) ps.push_back(curr);
                }
                path.emplace_back(curr, best);
                curr = child_id;
                side = -side;
                if (status == MoveResult::Win) {
                    auto& leaf = nodes[curr];
                    leaf.expanded = true;
                    leaf.proven = -1;
                    leaf.distance = 0;
                    leaf.eval = leaf.q = -1.0f;
                    leaf.q2 = 1.0f;
                    leaf.visits = std::max(1, leaf.visits);
                    break;
                }
                // Transposition playout skipping (1/16 leak).
                const auto& e_ref = nodes[path.back().first].edges[best];
                if (nodes[curr].expanded && nodes[curr].proven == 2 &&
                    nodes[curr].visits > e_ref.visits && nodes[curr].parents.size() > 1 &&
                    ((simulation + curr) & 15) != 0) {
                    break;
                }
            }
            dirty.clear();
            auto touch = [&](int idx) {
                if (!nodes[idx].dirty) { nodes[idx].dirty = true; dirty.push_back(idx); }
            };
            for (const auto& [nid, eid] : path) {
                ++nodes[nid].edges[eid].visits;
                touch(nid);
            }
            for (size_t i = 0; i < dirty.size(); ++i)
                for (int par : nodes[dirty[i]].parents) touch(par);
            std::sort(dirty.begin(), dirty.end(), [&](int a, int b) { return nodes[a].depth > nodes[b].depth; });
            for (int idx : dirty) { refresh(idx); nodes[idx].dirty = false; }
        }
        const auto& root = nodes[root_id];
        Shard out;
        out.visits = root.visits;
        out.root_proven = root.proven;
        out.root_proof_move = root.proof_move;
        out.choices.reserve(root.edges.size());
        for (const auto& e : root.edges) {
            const Node* ch = e.target >= 0 ? &nodes[e.target] : nullptr;
            const float q = (ch && ch->visits) ? -ch->q : root.q;
            const float q2 = (ch && ch->visits) ? ch->q2 : root.q2;
            out.choices.push_back({e.move, e.prior, e.visits, e.visits * q, e.visits * q2,
                                   ch ? ch->proven : int8_t(2)});
        }
        return out;
    };

    std::vector<std::future<Shard>> workers;
    workers.reserve(jobs - 1);
    for (int i = 1; i < jobs; ++i)
        workers.push_back(std::async(std::launch::async, play_shard, i, simulations / jobs));
    auto result = play_shard(0, std::max(1, simulations / jobs + simulations % jobs));
    for (auto& worker : workers) {
        auto shard = worker.get();
        result.visits += shard.visits;
        if (result.root_proven == 2 && shard.root_proven != 2) {
            result.root_proven = shard.root_proven;
            result.root_proof_move = shard.root_proof_move;
        }
        for (size_t i = 0; i < result.choices.size(); ++i) {
            result.choices[i].visits += shard.choices[i].visits;
            result.choices[i].q_sum += shard.choices[i].q_sum;
            result.choices[i].q2_sum += shard.choices[i].q2_sum;
            if (result.choices[i].move != shard.choices[i].move)
                throw std::logic_error("inconsistent root actions across native search shards");
            if (shard.choices[i].child_proven != 2)
                result.choices[i].child_proven = shard.choices[i].child_proven;
        }
    }
    int best_idx = 0, max_visits = 0;
    auto prefer = [](const auto& a, const auto& b) {
        if ((a.child_proven == 1) != (b.child_proven == 1)) return a.child_proven != 1;
        if (a.visits != b.visits) return a.visits > b.visits;
        return a.prior > b.prior;
    };
    for (size_t i = 1; i < result.choices.size(); ++i)
        if (prefer(result.choices[i], result.choices[best_idx])) best_idx = int(i);
    max_visits = result.choices[best_idx].visits;
    if (result.root_proven != 2 && result.root_proof_move >= 0) {
        for (size_t i = 0; i < result.choices.size(); ++i)
            if (result.choices[i].move == result.root_proof_move) best_idx = int(i);
    } else if (max_visits >= search_score::lcb_root_min_visits) {
        // LCB selection on well-visited moves
        float best_lcb = -std::numeric_limits<float>::infinity();
        for (size_t i = 0; i < result.choices.size(); ++i) {
            const auto& c = result.choices[i];
            if (c.visits < search_score::lcb_min_candidate_visits(max_visits) || c.child_proven == 1) continue;
            const float q = c.q_sum / c.visits;
            const float var = search_score::variance(c.q2_sum / c.visits, q);
            const float lcb = search_score::lower_confidence_bound(q, var, float(c.visits));
            if (lcb > best_lcb) { best_lcb = lcb; best_idx = int(i); }
        }
    }
    const auto& best = result.choices[best_idx];
    NativeSearchResult out{best.move, result.visits, result.root_proven != 2 ? float(result.root_proven) :
                          (best.visits ? best.q_sum / best.visits : 0.0f)};
    for (const auto& e : result.choices)
        out.actions.push_back({e.move, e.visits, e.prior, e.visits ? e.q_sum / e.visits : 0.0f});
    return out;
}

}  // namespace gomoku
