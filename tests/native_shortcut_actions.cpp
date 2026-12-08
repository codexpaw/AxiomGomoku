#include "native_search.h"
#include <array>
#include <iostream>
#include <stdexcept>

using namespace gomoku;
static void require(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}
static void check(RuleBoard b, int player, const NativeSearchResult& r, int move, float value) {
    require(r.move == move && r.value == value && r.visits == 0, "unexpected shortcut result");
    require(b.judge(r.move, player) == (value > 0 ? MoveResult::Win : MoveResult::Play), "illegal shortcut");
    require(r.actions.size() == 1, "shortcut action missing");
    const auto& a = r.actions.front();
    require(a.move == r.move && a.visits == 0 && a.prior == 1.0f && a.value == r.value, "inconsistent action row");
}
int main() {
    NativeSearch s("");
    auto eval = [](std::span<const float>) -> std::pair<std::vector<float>, float> {
        throw std::runtime_error("shortcut invoked evaluator");
    };
    for (const auto rule : {Rule::Freestyle, Rule::Standard, Rule::Renju}) {
        RuleBoard b(9, rule);
        check(b, 1, s.search(b, 1, 0, 500, 8, eval), 40, 0.0f);
        for (int m : {37, 38, 39, 40}) require(b.play(m, 1) == MoveResult::Play, "invalid fixture");
        check(b, 1, s.search(b, 1, 2000, 500, 8, eval), 36, 1.0f);
        check(b, -1, s.search(b, -1, 2000, 500, 8, eval), 0, -1.0f);
        require(b.play(36, -1) == MoveResult::Play, "invalid blocker");
        check(b, -1, s.search(b, -1, 2000, 500, 8, eval), 41, 0.0f);
        require(b.play(41, 1) == MoveResult::Win, "invalid terminal");
        const auto terminal = s.search(b, -1, 2000, 500, 8, eval);
        require(terminal.move == -1 && terminal.visits == 0 && terminal.actions.empty(),
                "terminal game invented an action");
    }
    std::cout << "3 rules: immediate win, double threat, forced block, zero budget, terminal; action parity and zero evaluations\n";
}
