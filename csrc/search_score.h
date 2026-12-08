#pragma once

#include <algorithm>
#include <cmath>

namespace gomoku::search_score {

// Search topology, legality and proof handling are owned by each engine.
// These scalar formulas share their coefficients, not engine-specific policy.
inline float first_play_urgency(float value, float explored_prior, bool noisy) {
    return noisy ? std::max(-1.0f, value) :
                   std::max(-1.0f, value - 0.2f * std::sqrt(explored_prior));
}

inline float variance(float second_moment, float mean) {
    return std::max(0.0f, second_moment - mean * mean);
}

// Count stays an int for FastMCGS, and a float for NativeSearch. In particular
// denominator additions retain their original integer/FP32 rounding order.
template <class Count>
inline float puct_scale(Count visits, float var) {
    const float sd = std::sqrt((visits * var + 2 * 0.16f) / (visits + Count{2}));
    return std::clamp(0.75f + 0.625f * sd, 0.75f, 1.5f);
}

inline float puct_exploration(float cpuct, float total, float scale, float sqrt_total) {
    return (cpuct + 0.25f * std::log1p(total / 500.0f)) * scale * std::sqrt(sqrt_total);
}

template <class Count>
inline float edge_score(float q, float exploration, float prior, Count effective_visits) {
    return q + exploration * prior / (Count{1} + effective_visits);
}

inline constexpr int lcb_root_min_visits = 12;

inline int lcb_min_candidate_visits(int best_visits) {
    return std::max(6, best_visits / 4);
}

template <class Count>
inline float lower_confidence_bound(float value, float var, Count visits) {
    return value - 1.5f * std::sqrt((var + 0.03f) / (Count{1} + visits));
}

}  // namespace gomoku::search_score
