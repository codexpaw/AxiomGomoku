#pragma once

#include "rank_three_cut.h"

#include <array>
#include <bit>
#include <cstdint>
#include <span>

namespace gomoku::detail {

struct GoalMask {
    uint64_t words[2]{};
    constexpr GoalMask() = default;
    constexpr GoalMask(uint64_t lo, uint64_t hi = 0) : words{lo, hi} {}
    constexpr explicit operator bool() const { return (words[0] | words[1]) != 0; }
    constexpr bool operator==(const GoalMask&) const = default;
    constexpr GoalMask operator&(GoalMask rhs) const {
        return {words[0] & rhs.words[0], words[1] & rhs.words[1]};
    }
    constexpr GoalMask operator|(GoalMask rhs) const {
        return {words[0] | rhs.words[0], words[1] | rhs.words[1]};
    }
    constexpr GoalMask operator~() const { return {~words[0], ~words[1]}; }
    constexpr void operator|=(GoalMask rhs) { *this = *this | rhs; }
    constexpr void remove(GoalMask rhs) { *this = *this & ~rhs; }
    constexpr void set(int index) { words[index >> 6] |= uint64_t{1} << (index & 63); }
    constexpr int count() const { return std::popcount(words[0]) + std::popcount(words[1]); }
    constexpr int first() const {
        return words[0] ? std::countr_zero(words[0]) : 64 + std::countr_zero(words[1]);
    }
    constexpr GoalMask low() const {
        return words[0] ? GoalMask{words[0] & -words[0]} : GoalMask{0, words[1] & -words[1]};
    }
    constexpr GoalMask pop() {
        const auto bit = low();
        remove(bit);
        return bit;
    }
};

// Maker must finish one goal within a prescribed number of its own moves.
// Breaker may occupy a cell or pass. Positive answers carry the support of
// a complete strategy; they are not statements about the two-sided game.
class ShortGoalSearch {
public:
    using Mask = GoalMask;
    enum class Result : uint8_t { Hold, Win, Unknown };
    struct Answer {
        Result result = Result::Hold;
        Mask support = 0;
        Mask defense = 0;
    };

    static constexpr int MaxGoals = 96;
    static constexpr int MaxCells = 128;

    explicit ShortGoalSearch(int budget) : budget_(budget) {}
    int visited() const { return visited_; }
    int splits() const { return splits_; }
    int skipped_defenses() const { return skipped_defenses_; }

    Answer solve(std::span<const Mask> goals, int turns, bool maker_first,
                 Mask suggested_cut = {}, Mask known_losing_gains = {}) {
        if (goals.size() > MaxGoals || turns > 5) return {Result::Unknown};
        root_turns_ = turns;
        losing_gains_ = known_losing_gains;
        if (maker_first) return attack(goals, turns);
        if (suggested_cut) {
            Storage next;
            const auto candidate = attack(erase(goals, suggested_cut, next), turns);
            if (candidate.result == Result::Hold) return {Result::Hold, 0, suggested_cut};
            if (candidate.result == Result::Unknown) return candidate;
        }
        return defend(goals, turns);
    }

private:
    using Storage = std::array<Mask, MaxGoals>;

    int budget_;
    int visited_ = 0;
    int splits_ = 0;
    int skipped_defenses_ = 0;
    int root_turns_ = 0;
    Mask losing_gains_;

    bool visit() {
        if (budget_ <= 0) return false;
        --budget_;
        ++visited_;
        return true;
    }

    static std::span<const Mask> erase(std::span<const Mask> goals, Mask block, Storage& out) {
        int size = 0;
        for (const auto goal : goals)
            if (!(goal & block)) out[size++] = goal;
        return {out.data(), size_t(size)};
    }

    Answer attack(std::span<const Mask> goals, int turns) {
        if (!visit()) return {Result::Unknown};
        if (goals.empty() || turns <= 0) return {};

        Mask active = 0, singles = 0;
        for (const auto goal : goals) {
            if (goal.count() > turns) continue;
            if (!goal) return {Result::Win};
            if (goal.count() == 1) singles |= goal;
            active |= goal;
        }
        if (!active) return {};
        if (singles) return {Result::Win, singles.low()};
        if (turns <= 3 && active.count() <= 64) return solve_tail(goals, turns, active);

        // Connected components are independent Maker-Breaker games.
        // Breaker replies in the component Maker just played in.
        Mask component = active.low();
        for (Mask previous = 0; component != previous;) {
            previous = component;
            for (const auto goal : goals)
                if ((goal & component) && goal.count() <= turns) component |= goal;
        }
        if (component != active) {
            ++splits_;
            Storage first, rest;
            int count1 = 0, count2 = 0;
            for (const auto goal : goals) {
                if (goal.count() > turns) continue;
                if (goal & component) first[count1++] = goal;
                else rest[count2++] = goal;
            }
            const auto child = attack({first.data(), size_t(count1)}, turns);
            if (child.result != Result::Hold) return child;
            return attack({rest.data(), size_t(count2)}, turns);
        }

        if (turns <= 3) return solve_tail(goals, turns, active);

        // A half-weight bound rejects some attacks without constructing
        // their subgame. Weights are scaled by 32.
        unsigned base = 0;
        std::array<unsigned, MaxCells> weight{};
        for (const auto goal : goals) {
            const int rank = goal.count();
            if (rank > turns) continue;
            const unsigned value = 1u << (5 - rank);
            if (rank < turns) base += value;
            if (base >= 32) break;
            for (auto cells = goal; cells;) weight[cells.pop().first()] += rank < turns ? value : 2 * value;
        }

        // Each remaining target must fit in the reduced horizon, even
        // when the gain is elsewhere in the component.
        auto gains = active;
        if (turns == root_turns_) gains.remove(losing_gains_);
        while (gains) {
            const Mask gain = gains.pop();
            if (base < 32 && base + weight[gain.first()] < 32) continue;
            Storage next;
            int count = 0;
            for (auto goal : goals) {
                goal.remove(gain);
                if (goal.count() < turns) next[count++] = goal;
            }
            const auto child = defend({next.data(), size_t(count)}, turns - 1);
            if (child.result == Result::Win) return {Result::Win, child.support | gain};
            if (child.result == Result::Unknown) return child;
        }
        return {};
    }

    static Answer solve_tail(std::span<const Mask> goals, int turns, Mask active) {
        if (active.count() > 64) return {Result::Unknown};
        RankThreeCut tail;
        if (!active.words[1]) {
            for (const auto goal : goals)
                if (goal.count() <= turns && !tail.add(goal.words[0])) return {Result::Unknown};
            const auto witness = turns == 3 ? tail.attack_plan() : tail.two_turn_attack_plan();
            return witness ? Answer{Result::Win, witness} : Answer{};
        }
        std::array<uint8_t, MaxCells> index;
        std::array<uint8_t, 64> cells;
        int count = 0;
        for (auto left = active; left;) {
            const auto cell = left.first();
            if (cell >= MaxCells) return {Result::Unknown};
            left.pop();
            index[cell] = uint8_t(count);
            cells[count++] = uint8_t(cell);
        }
        for (auto goal : goals) {
            if (goal.count() > turns) continue;
            uint64_t packed = 0;
            for (; goal;) packed |= uint64_t{1} << index[goal.pop().first()];
            if (!tail.add(packed)) return {Result::Unknown};
        }
        auto witness = turns == 3 ? tail.attack_plan() : tail.two_turn_attack_plan();
        if (!witness) return {};
        Mask support;
        for (; witness; witness &= witness - 1) support.set(cells[std::countr_zero(witness)]);
        return {Result::Win, support};
    }

    Answer defend(std::span<const Mask> goals, int turns) {
        if (!visit()) return {Result::Unknown};
        const auto pass = attack(goals, turns);
        if (pass.result != Result::Win) return pass;
        Mask support = pass.support;
        Mask active = 0;
        for (const auto goal : goals)
            if (goal.count() <= turns) active |= goal;

        // A legal block outside the original witness leaves that witness
        // intact. Each hit inside it needs a new witness. Their union
        // certifies the entire universal node and is itself reusable.
        for (Mask cuts = pass.support; cuts;) {
            const auto cut = cuts.pop();
            Storage next;
            const auto child = attack(erase(goals, cut, next), turns);
            if (child.result == Result::Hold) return {Result::Hold, 0, cut};
            if (child.result == Result::Unknown) return child;
            support |= child.support;
        }
        skipped_defenses_ += (active & ~pass.support).count();
        return {Result::Win, support};
    }
};

}  // namespace gomoku::detail
