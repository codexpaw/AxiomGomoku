#pragma once

#include "gomoku_rules.h"

#include <memory>
#include <functional>
#include <string>

namespace gomoku {

struct NativeSearchResult {
    int move = -1;
    int visits = 0;
    float value = 0;
    struct Action { int move; int visits; float prior; float value; };
    std::vector<Action> actions;
};

using NativeEvaluator = std::function<std::pair<std::vector<float>, float>(std::span<const float>)>;

class NativeSearch {
public:
    explicit NativeSearch(const std::string& model_path);
    ~NativeSearch();
    bool neural() const;
    NativeSearchResult search(RuleBoard board, int player, int milliseconds, int simulations, int shards,
                              const NativeEvaluator& evaluator = {}) const;

private:
    struct Impl;
    std::unique_ptr<Impl> model;
};

}  // namespace gomoku
