#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace gomoku {

enum class Rule { Freestyle, Standard, Renju };
enum class MoveResult { Illegal, Forbidden, Play, Win };

class RuleBoard {
public:
    explicit RuleBoard(int size = 15, Rule rule = Rule::Freestyle);
    int size() const { return width; }
    Rule rule() const { return variant; }
    int at(int move) const { return cells[move]; }
    int stones() const { return occupied; }
    bool empty(int move) const;
    void load(std::span<const int8_t> position);
    MoveResult judge(int move, int player);
    MoveResult play(int move, int player);
    void undo(int move);
    std::vector<int> legal(int player);
    std::string key(int player) const;
    int winner() const;

private:
    int width;
    Rule variant;
    int occupied = 0;
    std::array<int8_t, 625> cells{};

    int along(int move, int axis, int offset) const;
    int run(int move, int axis) const;
    MoveResult placed(int move, int player);
};

}  // namespace gomoku
