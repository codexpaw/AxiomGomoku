#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <atomic>
#include <mutex>

namespace gomoku::detail {

enum class DfpnExit : uint8_t { Continue, Yield, Deadline, NodeLimit, Finished };

enum DfpnFeature : uint32_t {
    FeatureWorkspaceReuse = 1u << 0,  // Items 39 & 42: hot/cold split + persistent worker workspaces
    FeaturePrunerUtility  = 1u << 1,  // Item 26: online cost-utility math pruning scheduler
    FeatureMarginalDrba   = 1u << 2,  // Items 07, 09 + DRBA v2: continuous alpha + marginal hazard
    FeatureRecursiveD4    = 1u << 3,  // Item 40: adaptive-gated recursive D4 TT
    FeatureAll            = FeatureWorkspaceReuse | FeaturePrunerUtility | FeatureMarginalDrba | FeatureRecursiveD4,
};

inline uint32_t dfpn_features() {
    const char* setting = std::getenv("GOMOKU_DFPN_FEATURES");
    if (!setting || !setting[0]) return FeatureAll;
    char* end = nullptr;
    const unsigned long parsed = std::strtoul(setting, &end, 0);
    return (end && *end == '\0') ? (uint32_t(parsed) & FeatureAll) : FeatureAll;
}

inline bool dfpn_feature_enabled(DfpnFeature flag) {
    return (dfpn_features() & uint32_t(flag)) != 0;
}

// Online cost-utility scheduler for sufficient-condition mathematical pruners.
// Skipping a pruner only defers pruning to normal search; it can never affect
// proof soundness. All arithmetic is fixed-point integer on L1-resident state.
enum class PrunerId : uint8_t {
    DefDoubleThree = 0,
    HorizonPairing = 1,
    ComponentEs    = 2,
    ComponentPot   = 3,
    ThreeGoal      = 4,
    Count          = 5,
};

class PrunerBandit {
public:
    static constexpr unsigned NumPruners = static_cast<unsigned>(PrunerId::Count);
    static constexpr unsigned NumRegimes = 12;  // 2 (OR/AND) * 3 (depth bands) * 2 (legal bands)

    PrunerBandit() { reset(); }

    void reset() {
        static constexpr uint16_t PriorCost[NumPruners] = {24, 40, 56, 48, 32};
        for (unsigned r = 0; r < NumRegimes; ++r) {
            for (unsigned p = 0; p < NumPruners; ++p) {
                stats[r][p] = Stat{0, 0, 0, PriorCost[p], 64, 0};
            }
        }
    }

    // Soft decay between consecutive searches on a reused workspace.
    void decay() {
        for (auto& row : stats) {
            for (auto& s : row) {
                s.calls >>= 1;
                s.hits >>= 1;
                s.partial_hits >>= 1;
                s.skips = 0;
            }
        }
    }

    static unsigned regime(bool is_or, int remaining, int legal_count) {
        const unsigned depth_band = remaining <= 6 ? 0u : (remaining <= 12 ? 1u : 2u);
        const unsigned legal_band = legal_count <= 32 ? 0u : 1u;
        return (is_or ? 0u : 6u) + depth_band * 2u + legal_band;
    }

    uint32_t utility(unsigned reg, PrunerId id) const {
        const auto& s = stats[reg][static_cast<unsigned>(id)];
        const uint32_t gain = (4u * s.hits + s.partial_hits + 2u) * uint32_t(s.saved_ema);
        const uint32_t denom = (uint32_t(s.calls) + 16u) * std::max<uint32_t>(4u, s.cost_ema);
        return (gain * 8u) / denom;
    }

    bool should_run(unsigned reg, PrunerId id, bool urgent, bool& sample_clock) {
        auto& s = stats[reg][static_cast<unsigned>(id)];
        if (s.calls < 16u) {
            sample_clock = (s.calls & 7u) == 0u;
            return true;
        }
        const uint32_t min_util = urgent ? 6u : 3u;
        if (utility(reg, id) >= min_util) {
            s.skips = 0;
            sample_clock = (s.calls & 15u) == 0u;
            return true;
        }
        // Periodic probe (1/16) allows immediate recovery when board regime shifts.
        if (++s.skips >= 16u) {
            s.skips = 0;
            sample_clock = true;
            return true;
        }
        sample_clock = false;
        return false;
    }

    void observe(unsigned reg, PrunerId id, bool full_hit, bool partial_hit,
                 int remaining, int legal_count, uint32_t measured_cost_10ns) {
        auto& s = stats[reg][static_cast<unsigned>(id)];
        if (s.calls >= 1024u) {
            s.calls >>= 1;
            s.hits >>= 1;
            s.partial_hits >>= 1;
        }
        ++s.calls;
        if (full_hit) {
            ++s.hits;
            const uint32_t saved = std::clamp<uint32_t>(
                uint32_t(remaining) * 8u + uint32_t(std::min(legal_count, 64)) * 2u, 16u, 1024u);
            s.saved_ema = uint16_t((3u * s.saved_ema + saved) >> 2);
        } else if (partial_hit) {
            ++s.partial_hits;
        }
        if (measured_cost_10ns > 0u) {
            const uint32_t clamped = std::clamp<uint32_t>(measured_cost_10ns, 4u, 4096u);
            s.cost_ema = uint16_t((3u * s.cost_ema + clamped) >> 2);
        }
    }

private:
    struct Stat {
        uint16_t calls;
        uint16_t hits;
        uint16_t partial_hits;
        uint16_t cost_ema;
        uint16_t saved_ema;
        uint16_t skips;
    };
    std::array<std::array<Stat, NumPruners>, NumRegimes> stats{};
};

// Search-local, right-censored observations from leased branches. A completed
// proof and a completed disproof are competing exits. Unfinished work adds
// exposure without being counted as either exit.
class DfpnSurvival {
public:
    static constexpr unsigned NumBuckets = 36;  // 2 (axis) * 6 (focus) * 3 (depth_band)

    struct Sample {
        uint32_t exposure = 0;
        uint32_t success = 0;
        uint32_t opposite = 0;
    };

    static uint64_t pack_sample(uint32_t exp, uint32_t suc, uint32_t opp) {
        return (uint64_t(std::min(exp, 0xFFFFFFu))) |
               (uint64_t(std::min(suc, 0xFFFFFu)) << 24) |
               (uint64_t(std::min(opp, 0xFFFFFu)) << 44);
    }

    static Sample unpack_sample(uint64_t packed) {
        return {uint32_t(packed & 0xFFFFFFu),
                uint32_t((packed >> 24) & 0xFFFFFu),
                uint32_t((packed >> 44) & 0xFFFFFu)};
    }

    static unsigned index(bool proof_axis, uint32_t focus, int remaining = 12) {
        const unsigned fbin = std::min(5u, unsigned(std::bit_width(focus | 1u) - 1));
        const unsigned dbin = remaining <= 6 ? 0u : (remaining <= 14 ? 1u : 2u);
        return (proof_axis ? 18u : 0u) + dbin * 6u + fbin;
    }

    void observe(bool proof_axis, uint32_t focus, uint64_t nodes, bool success, bool opposite) {
        observe_at(proof_axis, focus, 12, nodes, success, opposite, nullptr);
    }

    void observe_at(bool proof_axis, uint32_t focus, int remaining, uint64_t nodes,
                    bool success, bool opposite,
                    std::array<std::atomic<uint64_t>, NumBuckets>* shared) {
        const unsigned idx = index(proof_axis, focus, remaining);
        auto& sample = samples[idx];
        if (sample.exposure >= 2048) {
            sample.exposure /= 2;
            sample.success /= 2;
            sample.opposite /= 2;
        }
        const uint32_t units = std::max(1u, uint32_t((std::min<uint64_t>(nodes, 1024) + 31) / 32));
        sample.exposure += units;
        sample.success += success;
        sample.opposite += opposite;
        if (shared) {
            auto& d = pending_delta[idx];
            d.exposure += units;
            d.success += success;
            d.opposite += opposite;
            if (++flush_counter >= 8u || success || opposite) {
                flush_counter = 0;
                flush_bucket(idx, *shared);
            }
        }
    }

    void flush_all(std::array<std::atomic<uint64_t>, NumBuckets>& shared) {
        for (unsigned i = 0; i < NumBuckets; ++i) flush_bucket(i, shared);
    }

    unsigned multiplier(bool proof_axis, uint32_t focus, bool all_required, uint16_t effort) const {
        const auto& sample = samples[index(proof_axis, focus, 12)];
        if (sample.exposure < 16 || sample.success + sample.opposite < 3) return 256;
        const unsigned exposure = sample.exposure + 32;
        const unsigned positive = sample.success + 2;
        const unsigned exits = positive + sample.opposite + 2;
        const unsigned horizon = 1 + std::min(31u, unsigned(effort) / 32);
        const unsigned marginal = (4096u * positive) / (exposure + exits * horizon);
        const unsigned adjusted = all_required ? (3 * marginal + 4096u / (4 + positive)) / 4 : marginal;
        return std::clamp(224u + (adjusted >> 2), 224u, 288u);
    }

    // Competing-risk marginal proof-utility multiplier (DRBA v2, baseline 256).
    // Reads cross-worker shared counts blended with cross-game prior.
    unsigned marginal_multiplier(
            bool proof_axis, uint32_t focus, uint32_t obstacle, uint16_t effort, int remaining,
            bool all_required, uint16_t open_siblings, uint16_t total_siblings,
            const std::array<std::atomic<uint64_t>, NumBuckets>* shared) const {
        const unsigned idx = index(proof_axis, focus, remaining);
        Sample s = shared ? unpack_sample((*shared)[idx].load(std::memory_order_relaxed)) : samples[idx];
        if (s.exposure < 8u && (s.success + s.opposite) < 2u) return 256u;
        const uint32_t exposure = s.exposure + 32u;
        const uint32_t pos = s.success + 2u;
        const uint32_t opp = s.opposite + 2u;
        const uint32_t exits = pos + opp;
        const uint32_t cost_h = 1u + std::min(31u, (std::min(focus, 128u) + unsigned(effort) / 16u) / 4u);
        // Estimated completion probability p_hat in [0, 1024] and hazard rates h+, h-.
        const uint32_t p_hat = std::min(960u, (1024u * pos) / (exposure + exits * cost_h));
        const uint32_t h_pos = (4096u * pos) / exposure;
        const uint32_t h_opp = (4096u * opp) / exposure;
        uint32_t score = 256u;
        if (!all_required) {
            // OR / competing branch: dP/db proportional to h+ / (1 - p_hat).
            const uint32_t one_minus_p = std::max(64u, 1024u - p_hat);
            const uint32_t marg = (h_pos * 256u) / one_minus_p;
            score = 192u + (marg >> 1);
        } else {
            // AND / collaborative branch: bottleneck clearance (1 / p_hat) weighted by
            // sibling completion ratio, plus fast-refutation hazard (h_opp).
            const uint32_t closure_ratio = (total_siblings > 1u && open_siblings > 0u)
                ? std::clamp<uint32_t>((uint32_t(total_siblings) * 256u) / uint32_t(open_siblings), 256u, 768u)
                : 256u;
            const uint32_t inv_p = (256u * 512u) / std::max(64u, p_hat + std::min(obstacle, 64u) * 4u);
            const uint32_t bottleneck = (inv_p * closure_ratio) >> 8;
            score = 176u + ((bottleneck + (h_opp >> 1)) >> 2);
        }
        return std::clamp(score, 176u, 448u);
    }

    void load_prior(const std::array<Sample, NumBuckets>& prior) {
        samples = prior;
        pending_delta = {};
        flush_counter = 0;
    }

private:
    void flush_bucket(unsigned idx, std::array<std::atomic<uint64_t>, NumBuckets>& shared) {
        auto& d = pending_delta[idx];
        if (!d.exposure && !d.success && !d.opposite) return;
        const uint64_t inc = pack_sample(d.exposure, d.success, d.opposite);
        const uint64_t cur = shared[idx].load(std::memory_order_relaxed);
        const auto s = unpack_sample(cur);
        // Guard against 24/20-bit field overflow in very long searches.
        if (s.exposure < 0xF00000u && s.success < 0xF0000u && s.opposite < 0xF0000u)
            shared[idx].fetch_add(inc, std::memory_order_relaxed);
        d = {};
    }

    std::array<Sample, NumBuckets> samples{};
    std::array<Sample, NumBuckets> pending_delta{};
    unsigned flush_counter = 0;
};

// Process-wide cross-game calibrated survival prior (low-frequency EMA, read once
// on parallel search start and merged once after join).
class SharedSurvivalPrior {
public:
    static SharedSurvivalPrior& instance() {
        static SharedSurvivalPrior prior;
        return prior;
    }

    void seed_into(std::array<std::atomic<uint64_t>, DfpnSurvival::NumBuckets>& dst,
                   std::array<DfpnSurvival::Sample, DfpnSurvival::NumBuckets>& baseline) const {
        std::lock_guard guard(mtx);
        baseline = prior;
        for (unsigned i = 0; i < DfpnSurvival::NumBuckets; ++i)
            dst[i].store(DfpnSurvival::pack_sample(prior[i].exposure, prior[i].success, prior[i].opposite),
                         std::memory_order_relaxed);
    }

    void merge_from(const std::array<std::atomic<uint64_t>, DfpnSurvival::NumBuckets>& finished,
                    const std::array<DfpnSurvival::Sample, DfpnSurvival::NumBuckets>& baseline) {
        std::lock_guard guard(mtx);
        for (unsigned i = 0; i < DfpnSurvival::NumBuckets; ++i) {
            const auto end = DfpnSurvival::unpack_sample(finished[i].load(std::memory_order_relaxed));
            const uint32_t de = end.exposure > baseline[i].exposure ? end.exposure - baseline[i].exposure : 0u;
            const uint32_t ds = end.success > baseline[i].success ? end.success - baseline[i].success : 0u;
            const uint32_t df = end.opposite > baseline[i].opposite ? end.opposite - baseline[i].opposite : 0u;
            if (!de && !ds && !df) continue;
            auto& p = prior[i];
            // Soft-capped EMA keeps total prior weight <= 128 so search-local
            // observations quickly dominate when the current board is unusual.
            p.exposure = std::min(128u, (15u * p.exposure + std::min(de, 256u)) / 16u);
            p.success = std::min(64u, (15u * p.success + std::min(ds, 64u)) / 16u);
            p.opposite = std::min(64u, (15u * p.opposite + std::min(df, 64u)) / 16u);
        }
    }

private:
    SharedSurvivalPrior() {
        for (auto& s : prior) s = {24u, 3u, 3u};
    }
    mutable std::mutex mtx;
    std::array<DfpnSurvival::Sample, DfpnSurvival::NumBuckets> prior{};
};

struct DfpnWork {
    // Updating cost estimates changes only where helpers spend their time.
    // The real PN/DN remain untouched.
    static uint32_t threshold(uint32_t second, uint32_t ceiling, bool broad = false) {
        const auto extra = std::max(1u, second >> (broad ? 1 : 2));
        return uint32_t(std::min<uint64_t>(ceiling, uint64_t(second) + extra));
    }

    // Continuous near-optimal competition window delta(tau), tau in [0..64] (Item 09).
    static uint64_t near_optimal_cap(uint32_t primary, uint32_t ceiling, uint8_t progress) {
        if (progress >= 56u) return std::min<uint64_t>(ceiling - 1, primary);
        // Smoothly decays from +75% (tau=0) down to +0% (tau=56).
        const uint64_t rem = 56u - progress;
        const uint64_t slack = std::max<uint64_t>(rem >= 20u ? 2u : 1u, (uint64_t(primary) * rem * 3u) / 224u);
        return std::min<uint64_t>(ceiling - 1, uint64_t(primary) + slack);
    }

    // Fixed-point continuous concentration power (q/31)^alpha(tau) * 256 (Item 09).
    // Phase 0 (tau 0..15): alpha=0.75 | Phase 1 (16..31): alpha=1.25
    // Phase 2 (32..47):    alpha=2.00 | Phase 3 (48..64): alpha=3.00
    static uint64_t concentrate(uint64_t weight, uint64_t max_weight, uint8_t progress) {
        static constexpr uint16_t AlphaLut[4][32] = {
            // alpha = 0.75 (broad early exploration)
            {0, 19, 33, 44, 55, 65, 74, 83, 92, 100, 109, 117, 125, 132, 140, 147,
             155, 162, 169, 176, 183, 190, 197, 204, 211, 217, 224, 230, 237, 243, 250, 256},
            // alpha = 1.25 (balanced mid-search)
            {0, 4, 8, 14, 20, 26, 33, 40, 47, 55, 62, 70, 78, 86, 95, 103,
             112, 121, 130, 139, 148, 158, 167, 177, 186, 196, 206, 216, 226, 236, 246, 256},
            // alpha = 2.00 (focused exploitation)
            {0, 1, 1, 2, 4, 7, 10, 13, 17, 22, 27, 32, 38, 45, 52, 60,
             68, 77, 86, 96, 107, 117, 129, 141, 154, 167, 181, 195, 209, 224, 240, 256},
            // alpha = 3.00 (late-budget sprint concentration)
            {0, 1, 1, 1, 1, 1, 2, 3, 4, 6, 9, 11, 15, 19, 24, 29,
             35, 42, 50, 59, 69, 80, 91, 105, 119, 134, 151, 169, 189, 210, 232, 256},
        };
        if (!weight || !max_weight) return 0;
        const unsigned phase = std::min<unsigned>(3u, progress >> 4);
        const unsigned q = unsigned(std::min<uint64_t>(31u, (weight * 31u + (max_weight >> 1)) / max_weight));
        return std::max<uint64_t>(1u, AlphaLut[phase][q]);
    }

    static uint64_t marginal_lease(uint64_t available, uint64_t selected, uint64_t total,
                                   uint8_t progress) {
        if (!available || !total) return 0;
        // Tighten the lease in the late-budget sprint.
        const uint64_t cap = progress >= 48u ? 320u : 384u;
        const uint64_t pool = std::min<uint64_t>(available, 768u);
        const uint64_t share = (pool * selected) / total;
        return std::min(available, std::clamp<uint64_t>(share, 48u, cap));
    }

    static uint32_t claim(uint64_t available, unsigned workers) {
        return unsigned(std::min<uint64_t>(available,
            std::clamp<uint64_t>(available / (8 * std::max(1u, workers)), 4, 64)));
    }

    static uint32_t estimate(uint32_t proof, uint32_t disproof, uint32_t effort, bool all_required) {
        const auto focus = std::min(proof, 4096u);
        const auto obstacle = std::min(disproof, 128u);
        const auto work = std::min(effort, 2048u);
        return 8u + 3 * focus + (all_required ? 2 * obstacle : obstacle) + work / 8;
    }

    static uint64_t priority(uint32_t estimate, unsigned owners, uint16_t visits, bool all_required) {
        const uint32_t ageing = std::min(estimate / 2, uint32_t(visits));
        // Competing tasks favour inexpensive first completions. When all
        // sibling tasks matter, a long unowned task can be the critical path.
        const uint64_t useful = all_required ? (estimate + ageing) * 16ull
                                            : 65536ull / (estimate - ageing);
        return useful / (1u + 3u * owners);
    }

    static uint64_t lease(uint64_t available, uint64_t selected, uint64_t total) {
        if (!available || !total) return 0;
        const auto share = (std::min<uint64_t>(available, 768) * selected) / total;
        return std::min(available, std::clamp<uint64_t>(share, 48, 384));
    }
};
}  // namespace gomoku::detail
