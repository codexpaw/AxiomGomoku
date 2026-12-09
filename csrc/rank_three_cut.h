#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <optional>

namespace gomoku::detail {

// Exact three-turn Maker-Breaker endgame, with the attacker's remaining
// goals expressed as sets of one, two or three empty cells.
class RankThreeCut {
    using Bits = uint64_t;
    using Rows = std::array<Bits, 64>;
    Rows pairs{}, triples_at{};
    std::array<Bits, 64> triples{};
    Bits singles = 0, pair_cells = 0, pair_centers = 0, triple_cells = 0;
    int triple_count = 0;

    static Bits low(Bits bits) { return bits & -bits; }
    static bool multiple(Bits bits) { return (bits & (bits - 1)) != 0; }

    static Bits fork(const Rows& rows, Bits centers, Bits blocked) {
        for (centers &= ~blocked; centers; centers &= centers - 1) {
            const Bits ends = rows[std::countr_zero(centers)] & ~blocked;
            if (multiple(ends)) return low(centers) | low(ends) | low(ends ^ low(ends));
        }
        return 0;
    }

    static Bits two_turn_plan(const Rows& rows, Bits centers, Bits blocked, Bits wins) {
        // Two singletons survive any one defensive move. With exactly one
        // singleton the defense is forced; otherwise every fork is a path of
        // length two and removing any vertex of one witness is necessary.
        if (multiple(wins)) return low(wins) | low(wins ^ low(wins));
        if (wins) {
            const Bits answer = fork(rows, centers, blocked | wins);
            return answer ? answer | wins : 0;
        }
        const Bits first = fork(rows, centers, blocked);
        if (!first) return 0;
        Bits support = first;
        for (Bits cuts = first; cuts; cuts &= cuts - 1) {
            const Bits answer = fork(rows, centers, blocked | low(cuts));
            if (!answer) return 0;
            support |= answer;
        }
        return support;
    }

public:
    // False means the fixed graph storage is exhausted.
    bool add(Bits goal) {
        const int m = std::countr_zero(goal);
        const Bits rest = goal ^ low(goal);
        if (!rest) {
            singles |= goal;
        } else if (!multiple(rest)) {
            const int n = std::countr_zero(rest);
            pairs[m] |= rest;
            pairs[n] |= low(goal);
            if (multiple(pairs[m])) pair_centers |= low(goal);
            if (multiple(pairs[n])) pair_centers |= rest;
            pair_cells |= goal;
        } else {
            if (triple_count == int(triples.size())) return false;
            const Bits id = Bits{1} << triple_count;
            triples[triple_count++] = goal;
            for (Bits left = goal; left; left &= left - 1)
                triples_at[std::countr_zero(left)] |= id;
            triple_cells |= goal;
        }
        return true;
    }

    Bits plan_after_gain(Bits gain, Bits blocked = 0) const {
        if (gain & singles) return gain;
        const int m = std::countr_zero(gain);
        const Bits wins = (singles | pairs[m]) & ~blocked;
        if (multiple(wins)) return low(wins) | low(wins ^ low(wins));
        const Bits removed = blocked | gain;
        if (!triples_at[m]) return two_turn_plan(pairs, pair_centers, removed, wins);

        Rows rows = pairs;
        Bits centers = pair_centers;
        for (Bits ids = triples_at[m]; ids; ids &= ids - 1) {
            const Bits triple = triples[std::countr_zero(ids)];
            if (triple & blocked) continue;
            const Bits edge = triple ^ gain;
            const Bits left = low(edge), right = edge ^ left;
            auto& a = rows[std::countr_zero(left)];
            auto& b = rows[std::countr_zero(right)];
            a |= right;
            b |= left;
            if (multiple(a)) centers |= left;
            if (multiple(b)) centers |= right;
        }
        return two_turn_plan(rows, centers, removed, wins);
    }

    Bits two_turn_attack_plan() const {
        if (singles) return low(singles);
        return fork(pairs, pair_centers, 0);
    }

    bool can_win_after_pass() const { return two_turn_plan(pairs, pair_centers, 0, singles) != 0; }

    // Returns the cells of a winning strategy against a passive Breaker,
    // or zero if Maker cannot force a goal in at most three Maker moves.
    Bits attack_plan(Bits blocked = 0) const {
        if (const Bits win = singles & ~blocked) return low(win);
        for (Bits gains = (pair_cells | triple_cells) & ~blocked; gains; gains &= gains - 1) {
            const Bits gain = low(gains);
            if (const Bits plan = plan_after_gain(gain, blocked)) return gain | plan;
        }
        return 0;
    }

    // Zero denotes that passing is enough in the relaxed game. Otherwise
    // this is one legal first defensive move, in the projected coordinates.
    std::optional<Bits> defense_cut() const {
        return defense_cut_from_support(attack_plan());
    }

    std::optional<Bits> defense_cut_from_support(Bits support) const {
        if (!support) return Bits{0};
        for (Bits cuts = support; cuts; cuts &= cuts - 1)
            if (!attack_plan(low(cuts))) return low(cuts);
        return std::nullopt;
    }

    bool defender_can_hold() const { return defense_cut().has_value(); }

};

}  // namespace gomoku::detail
