#include "gomoku_tactics.h"
#include "native_search.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using gomoku::MoveResult;
using gomoku::Rule;
using gomoku::RuleBoard;

class Piskvork {
    int size = 15, turn_ms = 100, time_left = 2147483647, self = 1;
    Rule rule = Rule::Freestyle;
    bool unsupported_rule = false, show_info = false;
    int simulations, shards;
    RuleBoard position{size};
    std::vector<int> history;
    gomoku::NativeSearch search;
    std::unique_ptr<gomoku::GeniusPastimeSolver> tactics = std::make_unique<gomoku::GeniusPastimeSolver>(size);

    struct ProofCursor {
        std::shared_ptr<const gomoku::ProofNode> node;
        std::vector<gomoku::ProofSwap> swaps;
        std::array<int8_t, 625> after_own_move{};
        int width = 0, color = 0;
    } proof;

    void clear() {
        proof = {};
        position = RuleBoard(size, rule);
        tactics = std::make_unique<gomoku::GeniusPastimeSolver>(size);
        history.clear();
        self = 1;
    }

    static bool coordinates(std::istream& line, int& col, int& row) {
        char comma;
        return bool(line >> col >> comma >> row) && comma == ',';
    }

    int index(int col, int row) const {
        return row >= 0 && row < size && col >= 0 && col < size ? row * size + col : -1;
    }

    std::string point(int m) const {
        return std::to_string(m % size) + "," + std::to_string(m / size);
    }

    bool add(int move, int color) {
        if (position.winner()) return false;
        const auto status = position.play(move, color);
        if (status != MoveResult::Play && status != MoveResult::Win) return false;
        history.push_back(move);
        return true;
    }

    // BOARD can replace the whole protocol board. Reuse only if each old stone
    // is unchanged and exactly one new opponent stone was added.
    int verified_reply() const {
        if (!proof.node || proof.width != size || proof.color != self || rule != Rule::Freestyle)
            return -1;
        int reply = -1;
        for (int m = 0; m < size * size; ++m) {
            const int old = proof.after_own_move[m], now = position.at(m);
            if (old == now) continue;
            if (old || now != -self || reply >= 0) return -1;
            reply = m;
        }
        return reply;
    }

    int carry(int reply, int& depth) {
        const auto parent = proof.node;
        if (parent->depth < 3) return -1;
        const int max_depth = parent->depth - 2;
        for (const auto swap : proof.swaps) reply = gomoku::swap_proof_move(reply, swap);
        std::shared_ptr<const gomoku::ProofNode> next;
        auto swaps = proof.swaps;
        for (const auto& [defense, child] : parent->responses) {
            if (defense == reply) { next = child; break; }
        }
        if (!next) for (const auto& alias : parent->aliases) {
            if (alias.move != reply || alias.response_index >= parent->responses.size()) continue;
            const auto& [representative, child] = parent->responses[alias.response_index];
            swaps.emplace_back(representative, reply);
            next = child;
            break;
        }
        if (next && next->depth > 0 && next->depth <= max_depth) {
            const int m = gomoku::proof_move_on_board(next->my_move, swaps);
            if (m >= 0 && m < size * size && position.empty(m) &&
                (next->depth > 1 || position.judge(m, self) == MoveResult::Win)) {
                proof.node = std::move(next);
                proof.swaps = std::move(swaps);
                depth = proof.node->depth;
                return m;
            }
        }

        // A compressed proof can omit replies losing to an immediate five
        // or a recorded fork. A default move is never trusted without checking it.
        const int fallback = gomoku::proof_move_on_board(parent->default_killer_move, proof.swaps);
        auto winning_square = [&](RuleBoard& board, int color) {
            for (int q = 0; q < size * size; ++q)
                if (board.empty(q) && board.judge(q, color) == MoveResult::Win) return q;
            return -1;
        };
        int m = -1;
        if (fallback >= 0 && fallback < size * size && position.empty(fallback) &&
            position.judge(fallback, self) == MoveResult::Win) m = fallback;
        else m = winning_square(position, self);
        if (m >= 0) {
            depth = 1;
            proof = {};
            return m;
        }
        if (max_depth >= 3 && (max_depth == 3 ||
            std::any_of(parent->responses.begin(), parent->responses.end(), [](const auto& entry) {
                return entry.second && entry.second->tag == "local_fork";
            }))) {
            // The compressed local_fork child was for one representative reply,
            // not a promise that its first move survives every omitted reply.
            // In the actual board, each unblocked five-window with two holes
            // contributes an edge between them. A vertex with two DISTINCT
            // neighbors creates two independent immediate wins. An existing
            // enemy winning square must be blocked by that vertex.
            std::array<int,625> first, second;
            std::array<bool,625> enemy{};
            first.fill(-1);
            second.fill(-1);
            constexpr int directions[4][2]{{1,0},{0,1},{1,1},{1,-1}};
            auto edge = [&](int from, int to) {
                if (first[from] < 0) first[from] = to;
                else if (first[from] != to) second[from] = to;
            };
            for (int y=0; y<size; ++y) for (int x=0; x<size; ++x) for (const auto& d:directions) {
                if (index(x+4*d[0], y+4*d[1]) < 0) continue;
                int us=0, them=0, n=0;
                int holes[5];
                for (int k=0; k<5; ++k) {
                    const int q=index(x+k*d[0], y+k*d[1]), c=position.at(q);
                    if (!c) holes[n++]=q;
                    else if (c==self) ++us;
                    else ++them;
                }
                if (us==3 && n==2) { edge(holes[0],holes[1]); edge(holes[1],holes[0]); }
                if (them==4 && n==1) enemy[holes[0]]=true;
            }
            const int opposing_count=std::count(enemy.begin(),enemy.end(),true);
            auto valid_fork = [&](int q) {
                return q>=0 && q<size*size && second[q]>=0 &&
                    (opposing_count==0 || (opposing_count==1 && enemy[q]));
            };
            int fork = valid_fork(fallback) ? fallback : -1;
            for (int q=0; fork<0 && q<size*size; ++q)
                if (valid_fork(q)) fork=q;
            if (fork>=0) {
                auto leaf = [](int q) {
                    auto node = std::make_shared<gomoku::ProofNode>();
                    node->my_move=q;
                    node->depth=1;
                    return node;
                };
                const int a=first[fork], b=second[fork];
                auto branch = std::make_shared<gomoku::ProofNode>();
                branch->my_move=fork;
                branch->depth=3;
                branch->default_killer_move=a;
                branch->responses.emplace_back(a,leaf(b));
                branch->responses.emplace_back(b,leaf(a));
                proof={};
                proof.node=std::move(branch);
                depth=3;
                return fork;
            }
        }
        return -1;
    }

    void play() {
        if (unsupported_rule || position.winner()) {
            proof = {};
            std::cout << (unsupported_rule ? "ERROR Unsupported rule\n" : "ERROR Game is finished\n");
            return;
        }
        const int usable = std::max(0, std::min(turn_ms, time_left) - 3);
        const auto started = std::chrono::steady_clock::now();
        int move = -1, depth = 0;
        auto status = gomoku::TSS_NONE;
        bool carried = false;
        const int reply = verified_reply();
        if (reply >= 0) {
            move = carry(reply, depth);
            if (move >= 0) { status = gomoku::TSS_WIN; carried = true; }
            else std::cout << "MESSAGE PROOF_GAP " << point(reply) << '\n';
        }
        if (!carried) proof = {};
        if (rule == Rule::Renju && position.stones() == 0 && self == 1) move = size / 2 * size + size / 2;
        if (move < 0 && rule == Rule::Freestyle && usable >= 4) {
            int8_t grid[25][25]{};
            for (int m = 0; m < size * size; ++m) grid[m / size][m % size] = int8_t(position.at(m) * self);
            tactics->set_board_fast(grid, size);
            const auto result = tactics->solve_play(1, usable / 3.0);
            if (result.status == gomoku::TSS_WIN || result.status == gomoku::TSS_LOSS) {
                move = result.best_move;
                status = result.status;
                depth = result.depth;
                if (status == gomoku::TSS_WIN && result.proof && result.proof->my_move == move &&
                    result.proof->depth == depth) proof.node = result.proof;
            }
        }
        if (move < 0) {
            status = gomoku::TSS_NONE;
            const int elapsed = int(std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now() - started).count());
            const auto result = search.search(position, self, usable - elapsed, simulations, shards);
            move = result.move;
            if (show_info && move >= 0)
                std::cout << "MESSAGE " << point(move) << " visits=" << result.visits
                          << " value=" << result.value << '\n';
        }
        if (move < 0 || !add(move, self)) {
            proof = {};
            std::cout << "ERROR No legal move\n";
            return;
        }
        if (status == gomoku::TSS_WIN || status == gomoku::TSS_LOSS) {
            std::cout << "MESSAGE " << (status == gomoku::TSS_WIN ? "PROVEN_WIN " : "PROVEN_LOSS ")
                      << depth << (carried ? " CARRIED" : "") << '\n';
        }
        if (proof.node && status == gomoku::TSS_WIN && depth > 1 && !position.winner()) {
            proof.width = size;
            proof.color = self;
            for (int m = 0; m < size * size; ++m) proof.after_own_move[m] = int8_t(position.at(m));
        } else proof = {};
        std::cout << point(move) << '\n';
    }

    std::vector<int> read_board(bool opening, bool& valid) {
        std::vector<int> opening_points;
        RuleBoard staged(size, rule);
        int staged_self = 0;
        std::string text;
        while (std::getline(std::cin, text)) {
            if (!text.empty() && text.back() == '\r') text.pop_back();
            if (text == "DONE") break;
            std::istringstream line(text);
            int col, row;
            if (!coordinates(line, col, row)) { valid = false; continue; }
            const int m = index(col, row);
            if (opening) {
                if (m < 0 || std::find(opening_points.begin(), opening_points.end(), m) != opening_points.end()) {
                    valid = false;
                    continue;
                }
                opening_points.push_back(m);
            } else {
                int field;
                char comma;
                if (!(line >> comma >> field) || comma != ',' || (field != 1 && field != 2)) {
                    valid = false;
                    continue;
                }
                if (staged_self == 0) staged_self = field == 1 ? 1 : -1;
                const int color = field == 1 ? staged_self : -staged_self;
                const auto status = staged.play(m, color);
                if (status == MoveResult::Illegal || status == MoveResult::Forbidden) {
                    valid = false;
                    continue;
                }
                opening_points.push_back(m);
            }
        }
        if (!std::cin) valid = false;
        if (valid && !opening) {
            position = std::move(staged);
            history = opening_points;
            self = staged_self ? staged_self : 1;
        }
        return opening_points;
    }

    void swap2() {
        proof = {};
        bool valid = rule != Rule::Renju && !unsupported_rule;
        const auto opening = read_board(true, valid);
        if (!valid || (opening.size() != 0 && opening.size() != 3 && opening.size() != 5)) {
            std::cout << "ERROR Invalid Swap2 opening\n";
            return;
        }
        const int middle = size / 2;
        if (opening.empty()) {
            std::cout << point(middle * size + middle) << ' ' << point(middle * size + middle + 1)
                      << ' ' << point((middle + 1) * size + middle - 1) << '\n';
            return;
        }
        RuleBoard start(size, rule);
        for (size_t i = 0; i < opening.size(); ++i) start.play(opening[i], i % 2 == 0 ? 1 : -1);
        // The manager assigns the physical colors by sending BOARD afterwards.
        const auto white = search.search(start, -1, std::max(1, turn_ms / 2), simulations / 2, shards);
        if (white.move < 0) std::cout << "ERROR No Swap2 continuation\n";
        else if (opening.size() == 3 && white.value >= -0.10f && white.value <= 0.04f) {
            // Near-balanced 3-stone opening: propose 2 stones (White + Black) so opponent picks color.
            RuleBoard after_w = start;
            after_w.play(white.move, -1);
            const auto black = search.search(after_w, 1, std::max(1, turn_ms / 3),
                                             std::max(16, simulations / 3), shards);
            if (black.move >= 0 && black.move != white.move) {
                std::cout << point(white.move) << ' ' << point(black.move) << '\n';
                return;
            }
            std::cout << point(white.move) << '\n';
        } else if (white.value < -0.05f) {
            std::cout << "SWAP\n";
        } else {
            std::cout << point(white.move) << '\n';
        }
    }

public:
    Piskvork(const std::string& path, int visits, int threads)
        : simulations(visits), shards(threads), search(path) {}

    void run() {
        std::cout << std::unitbuf;
        for (std::string text; std::getline(std::cin, text);) {
            std::istringstream line(text);
            std::string command;
            if (!(line >> command)) continue;
            for (char& ch : command) ch = char(std::toupper(static_cast<unsigned char>(ch)));
            if (command == "END") break;
            try {
                if (command == "START" || command == "RECTSTART") {
                    int width = 0, height = 0;
                    const bool valid = command == "START" ? bool(line >> width) : coordinates(line, width, height);
                    if (!valid || width < 5 || width > 25 || (command == "RECTSTART" && width != height)) {
                        std::cout << "ERROR Expected a square board of size 5 to 25\n";
                        continue;
                    }
                    size = width;
                    clear();
                    std::cout << "OK\n";
                } else if (command == "RESTART") {
                    clear();
                    std::cout << "OK\n";
                } else if (command == "BEGIN") {
                    proof = {};
                    play();
                } else if (command == "TURN" || command == "TAKEBACK") {
                    int col, row;
                    if (!coordinates(line, col, row)) { std::cout << "ERROR Invalid coordinate\n"; continue; }
                    const int m = index(col, row);
                    if (command == "TAKEBACK") {
                        if (history.empty() || history.back() != m) std::cout << "ERROR Can only undo the last move\n";
                        else {
                            proof = {};
                            position.undo(m);
                            history.pop_back();
                            std::cout << "OK\n";
                        }
                    } else {
                        if (history.empty()) self = -1;
                        if (!add(m, -self)) std::cout << "ERROR Illegal move\n";
                        else play();
                    }
                } else if (command == "BOARD") {
                    bool valid = true;
                    read_board(false, valid);
                    if (!valid) { proof = {}; std::cout << "ERROR Invalid BOARD record\n"; }
                    else play();
                } else if (command == "SWAP2BOARD") {
                    swap2();
                } else if (command == "YXSHOWINFO") {
                    int enabled = 1;
                    line >> enabled;
                    show_info = enabled != 0;
                } else if (command == "INFO") {
                    std::string key;
                    int value;
                    if (!(line >> key >> value)) continue;
                    if (key == "timeout_turn" && value >= 0) turn_ms = std::min(value, 60000);
                    else if (key == "time_left") time_left = value;
                    else if (key == "rule") {
                        unsupported_rule = value != 0 && value != 1 && value != 4;
                        if (unsupported_rule) proof = {};
                        const auto selected = value == 4 ? Rule::Renju : value == 1 ? Rule::Standard : Rule::Freestyle;
                        if (!unsupported_rule && rule != selected) { rule = selected; clear(); }
                    }
                } else if (command == "ABOUT") {
                    std::cout << "name=\"Gomoku Native\", version=\"2.0\", country=\"CN\"\n";
                } else {
                    std::cout << "UNKNOWN\n";
                }
            } catch (const std::exception& error) {
                proof = {};
                std::cout << "ERROR " << error.what() << '\n';
            }
        }
    }
};
}  // namespace

int main(int argc, char** argv) {
    try {
        std::string model;
        int simulations = 128, shards = 1;
        for (int i = 1; i < argc; ++i) {
            const std::string arg(argv[i]);
            if (arg == "--help") {
                std::cout << "pbrain-gomoku-tactics [--model path.onnx] [--simulations N] [--shards N]\n";
                return 0;
            }
            if (i + 1 == argc) throw std::invalid_argument("missing value for " + arg);
            if (arg == "--model") model = argv[++i];
            else if (arg == "--simulations") simulations = std::stoi(argv[++i]);
            else if (arg == "--shards") shards = std::stoi(argv[++i]);
            else throw std::invalid_argument("unknown option " + arg);
        }
        if (simulations < 1 || shards < 1 || shards > 8) throw std::invalid_argument("invalid search limits");
        Piskvork engine(model, simulations, shards);
        engine.run();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
