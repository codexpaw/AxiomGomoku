#include "gomoku_rules.h"

#include <iostream>
#include <stdexcept>

using namespace gomoku;

namespace {
constexpr int S = 15;
int at(int row, int col) { return row * S + col; }

void expect(bool result, const char* name) {
    if (!result) throw std::runtime_error(name);
}

void stones(RuleBoard& board, std::initializer_list<int> coordinates, int side = 1) {
    for (int m : coordinates) expect(board.play(m, side) == MoveResult::Play, "fixture must be legal");
}
}  // namespace

int main() {
    const auto shape = {at(7, 3), at(7, 4), at(7, 5), at(7, 7), at(7, 8)};
    RuleBoard freestyle(S, Rule::Freestyle), standard(S, Rule::Standard), renju(S, Rule::Renju);
    stones(freestyle, shape);
    stones(standard, shape);
    stones(renju, shape);
    expect(freestyle.judge(at(7, 6), 1) == MoveResult::Win, "freestyle overline");
    expect(standard.judge(at(7, 6), 1) == MoveResult::Play, "standard overline");
    expect(renju.judge(at(7, 6), 1) == MoveResult::Forbidden, "Renju black overline");
    RuleBoard white(S, Rule::Renju);
    stones(white, shape, -1);
    expect(white.judge(at(7, 6), -1) == MoveResult::Win, "Renju white overline");

    RuleBoard cross(S, Rule::Renju);
    stones(cross, {at(7, 6), at(7, 8), at(6, 7), at(8, 7)});
    const auto key = cross.key(1);
    expect(cross.judge(at(7, 7), 1) == MoveResult::Forbidden, "Renju double-three");
    expect(cross.key(1) == key, "Renju recursive evaluation must restore every trial move");
    stones(cross, {at(7, 4), at(7, 10)}, -1);
    expect(cross.judge(at(7, 7), 1) == MoveResult::Play, "pseudo-three lacks two exact completions");

    RuleBoard fours(S, Rule::Renju);
    stones(fours, {at(7, 5), at(7, 6), at(7, 8), at(5, 7), at(6, 7), at(8, 7)});
    expect(fours.judge(at(7, 7), 1) == MoveResult::Forbidden, "Renju double-four");
    stones(fours, {at(7, 9)});
    expect(fours.play(at(7, 7), 1) == MoveResult::Win, "exact five takes precedence");
    expect(fours.winner() == 1, "winning position");
    fours.undo(at(7, 7));
    expect(fours.winner() == 0, "undo clears the terminal state");

    RuleBoard open_four(S, Rule::Renju);
    stones(open_four, {at(7, 6), at(7, 8), at(7, 9)});
    expect(open_four.judge(at(7, 7), 1) == MoveResult::Play,
           "two endpoints of one straight four are one threat");

    RuleBoard same_axis(S, Rule::Renju);
    stones(same_axis, {at(7, 5), at(7, 8), at(7, 9), at(7, 11)});
    expect(same_axis.judge(at(7, 7), 1) == MoveResult::Forbidden,
           "different stone sets on the same line are two fours");

    RuleBoard win_over_overline(S, Rule::Renju);
    stones(win_over_overline, {at(7, 5), at(7, 6), at(7, 8), at(7, 9),
                              at(4, 7), at(5, 7), at(6, 7), at(8, 7), at(9, 7)});
    expect(win_over_overline.judge(at(7, 7), 1) == MoveResult::Win,
           "exact five takes precedence over an overline on another axis");

    // The other extension is still valid when only one makes an exact five.
    RuleBoard win_ext(S, Rule::Renju);
    stones(win_ext, {at(7, 6), at(7, 8), at(6, 7), at(8, 7),
                     at(3, 5), at(4, 5), at(5, 5), at(6, 5)});
    expect(win_ext.judge(at(7, 7), 1) == MoveResult::Forbidden,
           "exclude only the extension that makes a simultaneous five");
    stones(win_ext, {at(3, 9), at(4, 9), at(5, 9), at(6, 9)});
    expect(win_ext.judge(at(7, 7), 1) == MoveResult::Play,
           "both horizontal extensions make an exact five, so only one three remains");
    std::cout << "Freestyle, Standard and Renju rule fixtures passed\n";
}
