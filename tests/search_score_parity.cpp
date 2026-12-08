#include "search_score.h"

#include <bit>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>

namespace s = gomoku::search_score;

void same(float a, float b, const char* label) {
    if (std::bit_cast<uint32_t>(a) != std::bit_cast<uint32_t>(b))
        throw std::runtime_error(label);
}

int main() {
    std::mt19937 rng(8495);
    for (int i = 0; i < 90000; ++i) {
        const int count = int(rng() % (i & 1 ? 256u : 50000000u));
        const float count_f = float(count);
        const float q = float(int(rng() % 8193) - 4096) / 4096.f;
        const float q2 = float(rng() % 4097) / 4096.f;
        const float prior = float(rng() % 4097) / 4096.f;
        const float var = std::max(0.0f, q2 - q * q);
        const float total = float(std::max(1, count - 1));
        const float plus_flight = total + float(rng() % 60);
        same(s::variance(q2,q), var, "variance");
        same(s::first_play_urgency(q, prior, false), std::max(-1.f,q-.2f*std::sqrt(prior)), "FPU");
        same(s::first_play_urgency(q, prior, true), std::max(-1.f,q), "noisy FPU");

        const float old_rule_sd = std::sqrt((count * var + 2.f * .16f)/(count + 2.f));
        const float old_graph_sd = std::sqrt((count * var + 2 * .16f)/(count + 2));
        const auto scale = [](float sd) { return std::clamp(.75f + .625f * sd, .75f, 1.5f); };
        same(s::puct_scale(count_f,var),scale(old_rule_sd),"native scale");
        same(s::puct_scale(count,var),scale(old_graph_sd),"graph scale");
        const float explore = (1.5f+.25f*std::log1p(total/500.f))*scale(old_graph_sd)*std::sqrt(plus_flight);
        same(s::puct_exploration(1.5f,total,scale(old_graph_sd),plus_flight), explore,"exploration");
        same(s::edge_score(q,explore,prior,count_f),q+explore*prior/(1.f+count),"native PUCT");
        same(s::edge_score(q,explore,prior,count),q+explore*prior/(1+count),"graph PUCT");
        same(s::lower_confidence_bound(q,var,count_f),q-1.5f*std::sqrt((var+.03f)/(1.f+count)),"native LCB");
        same(s::lower_confidence_bound(-q,var,count),-q-1.5f*std::sqrt((var+.03f)/(1+count)),"graph LCB");
        if (s::lcb_min_candidate_visits(count) != std::max(6,count/4)) throw std::runtime_error("LCB threshold");
    }
    std::cout << "90000 scalar cases (including integer and float visit-count rounding) matched exactly\n";
}
