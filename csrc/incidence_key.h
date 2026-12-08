#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <utility>

namespace gomoku::detail {

// Fixed small objective graphs. Equality checks the entire colored edge
// list after an explicit bijection; the hash only chooses a table slot.
struct IncidenceKey {
    static constexpr int EdgeLimit = 20;
    std::array<uint16_t, EdgeLimit> edges{};
    uint8_t vertices = 0;
    uint8_t attacks = 0;
    uint8_t objectives = 0;
    uint8_t horizon = 0;
    uint8_t inert = 0;
    bool attacker_turn = false;

    bool operator==(const IncidenceKey&) const = default;
};

inline IncidenceKey incidence_key(std::span<const uint32_t> attacker,
                                 std::span<const uint32_t> defender,
                                 int vertices, int horizon, int inert, bool attacker_turn) {
    IncidenceKey key;
    if (vertices <= 0 || vertices > 16 || attacker.size() + defender.size() > IncidenceKey::EdgeLimit)
        return key;
    key.vertices = uint8_t(vertices);
    key.attacks = uint8_t(attacker.size());
    key.objectives = uint8_t(attacker.size() + defender.size());
    key.horizon = uint8_t(horizon);
    key.inert = uint8_t(std::min(horizon, inert));
    key.attacker_turn = attacker_turn;

    std::array<std::pair<uint64_t, int>, 16> rank{};
    for (int i = 0; i < vertices; ++i) rank[i].second = i;
    auto accumulate = [&](std::span<const uint32_t> goals, int side) {
        for (uint32_t edge : goals) {
            const int col = (side * 5 + std::popcount(edge) - 1) * 6;
            for (auto bits = edge; bits; bits &= bits - 1)
                rank[std::countr_zero(bits)].first += uint64_t(1) << col;
        }
    };
    accumulate(attacker, 0);
    accumulate(defender, 1);
    std::sort(rank.begin(), rank.begin() + vertices);
    std::array<uint16_t, 16> perm;
    for (int i = 0; i < vertices; ++i) perm[rank[i].second] = uint16_t(1u << i);
    auto normalize = [&](std::span<const uint32_t> goals, int offset) {
        for (uint32_t edge : goals) {
            uint16_t mapped = 0;
            for (; edge; edge &= edge - 1) mapped |= perm[std::countr_zero(edge)];
            key.edges[offset++] = mapped;
        }
    };
    normalize(attacker, 0);
    normalize(defender, key.attacks);
    std::sort(key.edges.begin(), key.edges.begin() + key.attacks);
    std::sort(key.edges.begin() + key.attacks, key.edges.begin() + key.objectives);
    return key;
}

inline uint64_t incidence_digest(const IncidenceKey& key) {
    uint64_t hash = key.horizon | (uint64_t(key.inert) << 8) | (uint64_t(key.vertices) << 16) |
                    (uint64_t(key.attacks) << 24) | (uint64_t(key.attacker_turn) << 32);
    for (int i = 0; i < key.objectives; ++i) hash = (hash ^ key.edges[i]) * 1099511628211ull;
    return hash ^ (hash >> 32);
}

}  // namespace gomoku::detail
