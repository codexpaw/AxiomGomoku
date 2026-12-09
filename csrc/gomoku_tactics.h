#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace gomoku {

enum TSSStatus : int8_t { TSS_LOSS = -1, TSS_NONE, TSS_WIN, TSS_TIMEOUT, TSS_NONE_TIMEOUT, TSS_DRAW };

struct ProofAlias {
    uint16_t move;
    uint16_t response_index;
};

using ProofSwap = std::pair<int, int>;

inline int swap_proof_move(int move, ProofSwap swap) {
    if (move == swap.first) return swap.second;
    if (move == swap.second) return swap.first;
    return move;
}

inline int proof_move_on_board(int move, std::span<const ProofSwap> swaps) {
    for (auto i = swaps.rbegin(); i != swaps.rend(); ++i) move = swap_proof_move(move, *i);
    return move;
}

struct ProofNode {
    int my_move = -1;
    int default_killer_move = -1;
    int depth = 0;
    int subtree_nodes = 1;
    std::string tag;
    std::vector<std::pair<int, std::shared_ptr<ProofNode>>> responses;
    std::vector<ProofAlias> aliases;
};

struct TSSResult {
    TSSStatus status = TSS_NONE;
    int best_move = -1;
    int depth = 0;
    std::vector<int> path;
    bool is_unsolvable_loss = false;
    std::shared_ptr<ProofNode> proof;
};

class WinningContinuation {
public:
    void clear();
    void remember(const int8_t board[25][25], int size, int player, const TSSResult& proof);
    TSSResult resume(const int8_t board[25][25], int size, int player);

private:
    struct Track {
        int size = 0;
        int move = -1;
        std::shared_ptr<ProofNode> node;
        std::vector<ProofSwap> swaps;
        std::vector<int8_t> after_own_move;
    };
    Track tracks[2];
};

struct SolverTelemetry {
    uint64_t total_nodes = 0;
    int max_depth_reached = 0;
    uint64_t eval_threat_count = 0;
    uint64_t place_count = 0;
    uint64_t undo_count = 0;
    uint64_t tt_lookups = 0;
    uint64_t tt_hits_win_loss = 0;
    uint64_t tt_depth_hits = 0;
    uint64_t skipped_defenses = 0;
    uint64_t window_cut_prunes = 0;
    uint64_t horizon_prunes = 0;
    uint64_t quiet_orbit_prunes = 0;
    uint64_t local_lemma_lookups = 0;
    uint64_t local_lemma_learned = 0;
    uint64_t local_lemma_hits = 0;
    uint64_t local_lemma_rejected = 0;
    uint64_t local_disproof_lookups = 0;
    uint64_t local_disproof_learned = 0;
    uint64_t local_disproof_hits = 0;
    uint64_t dfpn_nodes = 0;
    uint64_t raw_roots = 0, extract_misses = 0;
    uint64_t dfpn_shared_reads = 0, dfpn_shared_hits = 0, dfpn_shared_writes = 0;
    uint64_t dfpn_shared_reservations = 0;
    uint64_t dfpn_speculations = 0, dfpn_yields = 0, dfpn_shared_refreshes = 0;
    uint64_t dfpn_probe_skips = 0, dfpn_returned_credit = 0, dfpn_forced_steps = 0;
    uint64_t dfpn_proofs = 0, dfpn_symmetric_proofs = 0, dfpn_parallel_certificates = 0;
    uint64_t dfpn_root_wins = 0;
    uint64_t exact_proof_hits = 0;
    uint64_t potential_prunes = 0;
    uint64_t weighted_defense_prunes = 0;
    uint64_t incidence_cache_hits = 0;
    uint64_t three_gap_count_prunes = 0;
    uint64_t vcf_transfer_hits = 0;
    uint64_t dominance_prunes = 0;
    uint64_t component_prunes = 0;
    uint64_t pairing_prunes = 0;
    uint64_t exact_pairing_prunes = 0;
    uint64_t cut_gift_prunes = 0;
    uint64_t semantic_cache_hits = 0;
    uint64_t small_kernel_solves = 0;
    uint64_t rank_three_prunes = 0;
    uint64_t rank_three_gains_pruned = 0;
    uint64_t rank_four_gains_pruned = 0;
    uint64_t rank_five_gains_pruned = 0;
    uint64_t goal_search_nodes = 0;
    uint64_t four_goal_cache_hits = 0;
    uint64_t goal_search_holds = 0;
    uint64_t goal_component_splits = 0;
    uint64_t goal_support_skips = 0;
    uint64_t three_goal_cache_hits = 0;
    uint64_t dominated_defenses = 0;
    uint64_t short_proof_defenses = 0;
    uint64_t opp_fork_prunes = 0;
    uint64_t def_double_four_prunes = 0;
    uint64_t def_double_three_prunes = 0;
    uint64_t es_component_gains_pruned = 0;
    uint64_t or_cand_cache_lookups = 0;
    uint64_t or_cand_cache_hits = 0;
    uint64_t vct_transfer_hits = 0;
    uint64_t dead_cell_prunes = 0;
    uint64_t double_three_axiom_wins = 0;
    uint64_t support_probe_calls = 0;
    uint64_t support_probe_nodes = 0;
    uint64_t support_probe_us = 0;
    uint64_t retroactive_support_hits = 0;
    uint64_t retroactive_replies_pruned = 0;
    uint64_t unilateral_dead_prunes = 0;
    uint64_t root_symmetry_prunes = 0;
    uint64_t horizon_free_pairing_prunes = 0;
    uint64_t es_horizon_free_prunes = 0;
    uint64_t component_potential_prunes = 0;
    uint64_t component_gains_pruned = 0;
    uint64_t vcf_zone_extensions = 0;
    uint64_t parallel_setup_us = 0;
    uint64_t workspace_reuses = 0;
    uint64_t workspace_delta_syncs = 0;
    uint64_t pruner_skips = 0;
    uint64_t d4_tt_lookups = 0;
    uint64_t d4_tt_hits = 0;
    int exhaustive_plies = 0;
};

struct ParallelCandidates {
    std::vector<int> step1_fives, step2_opp_double_fives, step2_opp_single_five, step2_forced_blocks;
    std::vector<int> step3_my_multi_fours, step3_my_single_rush_fours, step3_rush_fours;
    std::vector<int> step4_opp_multi_fours, step4_opp_single_multi_four_cross;
    std::vector<int> step4_opp_live_fours, step4_opp_rush_fours, step4_four_blocks;
    std::vector<int> step5_my_multi_threes, step5_my_single_threes, step5_threes;
    std::vector<int> step6_opp_multi_threes, step6_opp_single_threes, step6_three_blocks;
    std::vector<int> candidate_moves;
    std::vector<float> feature_planes;
    // Four tactical-only overlays for base channels 2..5.
    std::vector<float> auxiliary_planes;
    bool is_immediate_win = false;
    bool is_immediate_loss = false;
    int immediate_win_move = -1;
    int immediate_loss_move = -1;
    int immediate_win_depth = 0;
    int immediate_loss_depth = 0;
};

struct ProofGuidance {
    std::vector<float> policy;
    float win_probability = 0.5f;
};
using ProofGuide = std::function<ProofGuidance(std::span<const int8_t>, int)>;

struct RootTactics {
    std::vector<int> required_replies;
    TSSStatus status = TSS_NONE;
    int move = -1;
    int depth = 0;
    bool sharp = false;
};

class GeniusPastimeSolver {
public:
    explicit GeniusPastimeSolver(int size = 15);
    ~GeniusPastimeSolver();
    GeniusPastimeSolver(const GeniusPastimeSolver&) = delete;
    GeniusPastimeSolver& operator=(const GeniusPastimeSolver&) = delete;

    void set_board_fast(const int8_t input[25][25], int size);
    TSSResult solve(int current_player = 1, double limit_ms = 200.0);
    // TSS_NONE is unilateral: no forced win for player. It does not imply
    // either draw or loss. The opt-in overload adjudicates all three outcomes
    // under the same time/node budget; unresolved outcomes return TSS_TIMEOUT.
    TSSResult solve_play(int player, double limit_ms);
    TSSResult solve_play(int player, double limit_ms, bool prove_loss);
    TSSResult solve_bounded(int current_player, int max_plies, double limit_ms = 200.0);
    // -1: Full bounded search; a nonnegative defense_moves requests selective Hidden.
    // Only exhaustive_plies > 0 certifies a bounded no-win on a nonterminal board.
    TSSResult solve_dfpn(int current_player, int max_plies, double limit_ms = 200.0, int defense_moves = -1);
    TSSResult solve_dfpn_guided(int current_player, int max_plies, double limit_ms, int defense_moves,
                                ProofGuide guide, int evaluations);
    RootTactics root_tactics(int player);
    TSSResult shallow_win(int player, int max_plies = 3);
    ParallelCandidates get_parallel_candidate_threats(int player, bool include_sleeping_threes = false);
    std::vector<int> get_threat_list(int player, int category);
    int size() const;
    void clear_cache();
    // Number of two-way DFPN transposition-table slots; 2^12 through 2^19,
    // a power of two. Changing capacity discards only the DFPN cache.
    size_t dfpn_tt_capacity() const;
    void set_dfpn_tt_capacity(size_t slots);
    std::vector<uint64_t> tt_stats() const;
    void reset_proof_tree();
    bool has_proven_win() const { return bool(active_proof); }
    int query_proof_move(int response);
    std::span<const ProofSwap> proof_swaps() const { return active_proof_swaps; }

    int node_budget = 2000000;
    SolverTelemetry telemetry;
    std::shared_ptr<ProofNode> active_proof;

private:
    std::vector<ProofSwap> active_proof_swaps;
    std::vector<int> active_proof_visited;
    struct Impl;
    std::unique_ptr<Impl> impl;
};

}  // namespace gomoku
