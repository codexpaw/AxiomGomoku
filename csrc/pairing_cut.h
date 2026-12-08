#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>

namespace gomoku::detail {

// A length-five window has four empty cells before gain is played.
// Return the parity phases of consecutive free-cell pairs which cover
// its remaining triplet without using a reserved core vertex.
inline unsigned adjacent_pair_phases(unsigned empty, unsigned gain, unsigned reserved,
                                     int empties_before_window) {
    if (!reserved) return 3;
    if (reserved & (reserved - 1)) return 0;

    const unsigned pair = empty & ~(gain | reserved);
    const unsigned first = pair & -pair;
    if (first < reserved && reserved < (pair ^ first)) return 0;
    const int before = empties_before_window + std::popcount(empty & (first - 1)) - int(gain < first);
    return 1u << (before & 1);
}

// The analogous phase intersection for a wholly empty five-window,
// which leaves four consecutive free cells after the first gain.
inline unsigned quadruple_pair_phases(unsigned gain, unsigned reserved, int prefix) {
    unsigned feasible = 0;
    for (unsigned cells = 31u ^ gain; cells & (cells - 1); cells &= cells - 1, ++prefix) {
        const unsigned first = cells & -cells;
        const unsigned rest = cells ^ first;
        if (!((first | (rest & -rest)) & reserved)) feasible |= 1u << (prefix & 1);
    }
    return feasible;
}

// A pairing gives Breaker a concrete reply: whenever Maker takes
// an endpoint, take its mate. A disjoint pair in every winning set
// suffices. Search only for a witness; exhaustion has no pruning effect.
inline bool pairing_cover(std::span<const uint64_t> edges, uint32_t uncovered,
                          uint64_t used, int& budget) {
    if (!uncovered) return true;
    if (budget <= 0) return false;
    --budget;
    uint64_t pivot = 0;
    int fewest = 6;
    for (auto left = uncovered; left; left &= left - 1) {
        const auto free = edges[std::countr_zero(left)] & ~used;
        const int count = std::popcount(free);
        if (count < 2) return false;
        if (count < fewest) {
            pivot = free;
            fewest = count;
        }
    }
    struct Offer { uint64_t cells; uint32_t hits; };
    std::array<Offer, 10> offers;
    int count = 0;
    for (auto a = pivot; a; a &= a - 1) {
        const auto first = a & -a;
        for (auto b = a & (a - 1); b; b &= b - 1) {
            const auto pair = first | (b & -b);
            uint32_t hits = 0;
            for (auto left = uncovered; left; left &= left - 1) {
                const int i = std::countr_zero(left);
                if ((edges[i] & pair) == pair) hits |= uint32_t(1) << i;
            }
            offers[count++] = {pair, hits};
        }
    }
    std::sort(offers.begin(), offers.begin() + count, [](const Offer& a, const Offer& b) {
        return std::popcount(a.hits) > std::popcount(b.hits);
    });
    for (int i = 0; i < count && budget > 0; ++i) {
        const auto& offer = offers[i];
        if (pairing_cover(edges, uncovered & ~offer.hits, used | offer.cells, budget)) return true;
    }
    return false;
}

}  // namespace gomoku::detail
