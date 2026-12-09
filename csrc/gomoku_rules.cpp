#include "gomoku_rules.h"

#include <algorithm>
#include <bit>
#include <limits>
#include <stdexcept>
#include <utility>

namespace gomoku {

RuleBoard::RuleBoard(int size, Rule rule) : width(size), variant(rule) {
    if (size < 5 || size > 25) throw std::invalid_argument("board size must be in [5, 25]");
}

bool RuleBoard::empty(int move) const {
    return move >= 0 && move < width * width && cells[move] == 0;
}

void RuleBoard::load(std::span<const int8_t> position) {
    if (position.size() != size_t(width * width) ||
        std::any_of(position.begin(), position.end(), [](int p) { return p < -1 || p > 1; }))
        throw std::invalid_argument("invalid rule board position");
    std::copy(position.begin(), position.end(), cells.begin());
    occupied = int(std::count_if(position.begin(), position.end(), [](int p) { return p != 0; }));
}

int RuleBoard::along(int move, int axis, int offset) const {
    constexpr int dr[]{0, 1, 1, 1};
    constexpr int dc[]{1, 0, 1, -1};
    const int r = move / width + dr[axis] * offset;
    const int c = move % width + dc[axis] * offset;
    return r >= 0 && r < width && c >= 0 && c < width ? r * width + c : -1;
}

int RuleBoard::run(int move, int axis) const {
    int length = 1;
    for (const int dir : {-1, 1}) {
        for (int step = dir;; step += dir) {
            const int point = along(move, axis, step);
            if (point < 0 || cells[point] != cells[move]) break;
            ++length;
        }
    }
    return length;
}

namespace {

// Each 11-bit profile covers offsets [-5, +5] from the just-placed stone.
// White stones and off-board offsets never appear in either mask.
constexpr int Center = 5;
struct Line {
    unsigned black = 1u << Center;
    unsigned empty = 0;
};

std::array<Line, 4> black_lines(const int8_t* cells, int width, int move) {
    const int row = move / width, col = move % width;
    constexpr int dr[]{0, 1, 1, 1};
    constexpr int dc[]{1, 0, 1, -1};
    std::array<Line, 4> lines{};
    for (int axis = 0; axis < 4; ++axis) {
        Line& line = lines[axis];
        for (const int side : {-1, 1}) {
            const int dy = dr[axis] * side, dx = dc[axis] * side;
            const int step = dy * width + dx;
            int y = row + dy, x = col + dx, point = move + step;
            for (int distance = 1; distance <= 5; ++distance, y += dy, x += dx, point += step) {
                if (unsigned(y) >= unsigned(width) || unsigned(x) >= unsigned(width)) break;
                const unsigned bit = 1u << (Center + side * distance);
                const int stone = cells[point];
                if (stone == 1) line.black |= bit;
                else if (stone == 0) line.empty |= bit;
            }
        }
    }
    return lines;
}

int black_run(unsigned black) {
    // Five on either side is sufficient to distinguish exactly five
    // through the center from an overline, regardless of the board size.
    return int(std::countr_one(black >> Center) +
               std::countl_one(black << (std::numeric_limits<unsigned>::digits - Center)));
}

}  // namespace

MoveResult RuleBoard::placed(int move, int player) {
    if (variant == Rule::Renju && player == 1) {
        const auto lines = black_lines(cells.data(), width, move);
        bool overline = false;
        for (const Line& line : lines) {
            const int length = black_run(line.black);
            if (length == 5) return MoveResult::Win;
            overline |= length > 5;
        }
        if (overline) return MoveResult::Forbidden;

        // Deduplicate by axis and exact stone set. A four with both winning
        // endpoints has one stone mask; a second axis is a distinct threat.
        unsigned four_key = 0;
        for (int axis = 0; axis < 4; ++axis) {
            const auto [black, empty] = lines[axis];
            if (std::popcount(black) < 4) continue;
            for (int start = 1; start <= Center; ++start) {
                const unsigned window = 0x1fu << start;
                const unsigned shape = black & window;
                if (std::popcount(shape) != 4 || !(empty & window)) continue;
                const unsigned flanks = (1u << (start - 1)) | (1u << (start + 5));
                if (black & flanks) continue;
                const unsigned key = (unsigned(axis) << 11) | shape;
                if (!four_key) four_key = key;
                else if (four_key != key) return MoveResult::Forbidden;
            }
        }

        // Four length-4 windows may contain the center on each axis. Each
        // qualifying window supplies one candidate extension for its shape.
        struct Three { uint16_t shape, extensions; };
        std::array<std::array<Three, 4>, 4> threes;
        std::array<uint8_t, 4> counts{};
        int total = 0;
        for (int axis = 0; axis < 4; ++axis) {
            const auto [black, empty] = lines[axis];
            if (std::popcount(black) < 3) continue;
            for (int start = 2; start <= Center; ++start) {
                const unsigned window = 0xfu << start;
                const unsigned shape = black & window;
                const unsigned gap = empty & window;
                if (std::popcount(shape) != 3 || !gap) continue;
                const unsigned endpoints = (1u << (start - 1)) | (1u << (start + 4));
                if ((empty & endpoints) != endpoints) continue;
                const unsigned outer = (1u << (start - 2)) | (1u << (start + 5));
                if (black & outer) continue;
                auto& axis_threes = threes[axis];
                const int n = counts[axis];
                int group = 0;
                while (group < n && axis_threes[group].shape != shape) ++group;
                if (group == n) {
                    axis_threes[group] = {uint16_t(shape), uint16_t(gap)};
                    ++counts[axis];
                    ++total;
                } else {
                    axis_threes[group].extensions |= uint16_t(gap);
                }
            }
        }
        if (total < 2) return MoveResult::Play;

        int legal_threes = 0;
        const int step[]{1, width, width + 1, width - 1};
        for (int axis = 0; axis < 4; ++axis) {
            // Noncentral extension squares on different axes are disjoint.
            // Recursion restores the board, so one memo bit per local offset
            // is sufficient to avoid duplicate legality checks in this node.
            unsigned checked = 0, legal_extensions = 0;
            for (int group = 0; group < counts[axis]; ++group) {
                unsigned extensions = threes[axis][group].extensions;
                while (extensions) {
                    const int offset = std::countr_zero(extensions);
                    const unsigned bit = 1u << offset;
                    extensions ^= bit;
                    if (!(checked & bit)) {
                        checked |= bit;
                        const int point = move + step[axis] * (offset - Center);
                        // A simultaneous exact five is not a valid extension.
                        if (judge(point, 1) == MoveResult::Play) legal_extensions |= bit;
                    }
                    if (legal_extensions & bit) {
                        if (++legal_threes >= 2) return MoveResult::Forbidden;
                        break;
                    }
                }
            }
        }
        return MoveResult::Play;
    }
    for (int axis = 0; axis < 4; ++axis) {
        const int length = run(move, axis);
        if (variant == Rule::Standard ? length == 5 : length >= 5) return MoveResult::Win;
    }
    return MoveResult::Play;
}

MoveResult RuleBoard::judge(int move, int player) {
    if (!empty(move) || (player != 1 && player != -1)) return MoveResult::Illegal;
    cells[move] = int8_t(player);
    struct Restore { int8_t& cell; ~Restore() { cell = 0; } } restore{cells[move]};
    return placed(move, player);
}

MoveResult RuleBoard::play(int move, int player) {
    const auto result = judge(move, player);
    if (result == MoveResult::Play || result == MoveResult::Win) {
        cells[move] = int8_t(player);
        ++occupied;
    }
    return result;
}

void RuleBoard::undo(int move) {
    if (move < 0 || move >= width * width || cells[move] == 0)
        throw std::invalid_argument("cannot undo an empty square");
    cells[move] = 0;
    --occupied;
}

std::vector<int> RuleBoard::legal(int player) {
    std::vector<int> result;
    for (int move = 0; move < width * width; ++move) {
        if (!empty(move)) continue;
        if (variant == Rule::Renju && player == 1 && judge(move, player) == MoveResult::Forbidden) continue;
        result.push_back(move);
    }
    return result;
}

std::string RuleBoard::key(int player) const {
    std::string value(reinterpret_cast<const char*>(cells.data()), width * width);
    value.push_back(char(player));
    return value;
}

int RuleBoard::winner() const {
    if (occupied < 5) return 0;
    const int n = width;
    const bool standard = variant == Rule::Standard;
    const bool renju = variant == Rule::Renju;
    // Scan maximal run starts in original row-major order, including
    // positions containing winners of both colors.
    for (int r = 0; r < n; ++r) {
        for (int c = 0; c < n; ++c) {
            const int move = r * n + c;
            const int player = cells[move];
            if (!player) continue;
            const bool exact = standard || (renju && player == 1);
            const auto wins = [&](int step, int room, bool predecessor) {
                if (room < 5 || predecessor) return false;
                if (cells[move + step] != player ||
                    cells[move + 2 * step] != player ||
                    cells[move + 3 * step] != player ||
                    cells[move + 4 * step] != player) return false;
                return !exact || room == 5 || cells[move + 5 * step] != player;
            };
            if (wins(1, n - c, c > 0 && cells[move - 1] == player) ||
                wins(n, n - r, r > 0 && cells[move - n] == player) ||
                wins(n + 1, std::min(n - r, n - c),
                     r > 0 && c > 0 && cells[move - n - 1] == player) ||
                wins(n - 1, std::min(n - r, c + 1),
                     r > 0 && c + 1 < n && cells[move - n + 1] == player))
                return player;
        }
    }
    return 0;
}

}  // namespace gomoku
