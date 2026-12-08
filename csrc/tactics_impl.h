#pragma once

#include "gomoku_tactics.h"
#include "dfpn_delta.h"
#include "pairing_cut.h"
#include "incidence_key.h"
#include "rank_three_cut.h"
#include "short_goal_search.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <thread>
#include <bit>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <optional>
#include <span>
#include <stdexcept>

namespace gomoku {
namespace tactics_detail {

inline constexpr int MaxSize = 25;
inline constexpr int MaxCells = MaxSize * MaxSize;
inline constexpr int SetWords = (MaxCells + 63) / 64;
inline constexpr int MaxWindows = 2 * (MaxSize - 4) * (2 * MaxSize - 4);
static_assert(MaxWindows <= 1 << 11);
using Clock = std::chrono::steady_clock;

inline uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline int side(int player) {
    if (player != 1 && player != -1) throw std::invalid_argument("player must be 1 or -1");
    return player == -1;
}

struct Moves {
    std::array<uint64_t, SetWords> words{};
    bool operator==(const Moves&) const = default;
    void set(int m) { words[m / 64] |= 1ULL << (m % 64); }
    void clear(int m) { words[m / 64] &= ~(1ULL << (m % 64)); }
    bool has(int m) const { return (words[m / 64] >> (m % 64)) & 1; }
    bool empty() const {
        for (const auto w : words) if (w) return false;
        return true;
    }
    int pop() {
        for (int i = 0; i < SetWords; ++i) {
            if (words[i]) {
                const int m = i * 64 + std::countr_zero(words[i]);
                words[i] &= words[i] - 1;
                return m;
            }
        }
        return -1;
    }
    int first() const {
        for (int i = 0; i < SetWords; ++i)
            if (words[i]) return i * 64 + std::countr_zero(words[i]);
        return -1;
    }
    bool multiple() const {
        bool seen = false;
        for (const auto word : words) {
            if (!word) continue;
            if (seen || (word & (word - 1))) return true;
            seen = true;
        }
        return false;
    }
    int count() const {
        int total = 0;
        for (const auto word : words) total += std::popcount(word);
        return total;
    }
    void add(const Moves& other) {
        for (int i = 0; i < SetWords; ++i) words[i] |= other.words[i];
    }
    void intersect(const Moves& other) {
        for (int i = 0; i < SetWords; ++i) words[i] &= other.words[i];
    }
    void remove(const Moves& other) {
        for (int i = 0; i < SetWords; ++i) words[i] &= ~other.words[i];
    }
    bool intersects(const Moves& other) const {
        for (int i = 0; i < SetWords; ++i)
            if (words[i] & other.words[i]) return true;
        return false;
    }
    bool subset_of(const Moves& sup) const {
        for (int i = 0; i < SetWords; ++i) {
            if (words[i] & ~sup.words[i]) return false;
        }
        return true;
    }
    bool masked_subset_of(const Moves& mask, const Moves& sup) const {
        for (int i = 0; i < SetWords; ++i) {
            if ((words[i] & mask.words[i]) & ~sup.words[i]) return false;
        }
        return true;
    }
    std::vector<int> list() const {
        std::vector<int> result;
        auto copy = *this;
        for (int m; (m = copy.pop()) >= 0;) result.push_back(m);
        return result;
    }
};

struct WindowGeom {
    std::array<uint16_t,5> cells{};
    std::array<uint8_t,5> local{};
    uint8_t direction=0;
};
struct WindowState {
    std::array<uint8_t,2> stones{};
    uint8_t empty=31;
};
static_assert(sizeof(WindowGeom)==16 && sizeof(WindowState)<=4);
struct Window {
    const std::array<uint16_t,5>& cells;
    const std::array<uint8_t,5>& local;
    uint8_t direction;
    const std::array<uint8_t,2>& stones;
    const uint8_t& empty;
    unsigned id;
};
struct Windows {
    std::shared_ptr<const std::vector<WindowGeom>> geom;
    std::vector<WindowState> state;
    auto size() const { return state.size(); }
    Window operator[](unsigned i) const {
        const auto& g=(*geom)[i]; const auto& w=state[i];
        return {g.cells,g.local,g.direction,w.stones,w.empty,i};
    }
    struct Iterator {
        const Windows* self;
        unsigned i;
        Window operator*()const{return (*self)[i];}
        Iterator& operator++(){++i;return *this;}
        bool operator!=(const Iterator& rhs)const{return i!=rhs.i;}
    };
    Iterator begin()const{return {this,0};}
    Iterator end()const{return {this,unsigned(size())};}
};

struct Link {
    uint16_t window;
    uint8_t bit;
};

// Primary 512 KB fixed-size POD TT (preserves 16B * 32768 == 512KB invariant).
struct Memo {
    uint64_t key = 0;
    int16_t winning_move = -1;
    uint16_t failed_plies = 0;
    uint8_t valid = 0;
};
static_assert(sizeof(Memo) == 16);
inline constexpr int TableSize = 1 << 15;
inline constexpr int VcfLemmaCapacity = 31;
inline constexpr int UnlimitedDefense = 15;
inline constexpr int LemmaBuckets = 2 * 5 * 5;
inline constexpr int LemmaWays = 4;

// Two adjacent 32-byte entries form a 64-byte TT group. Total slot count
// and the exact-identity sidecar capacity are unchanged.
inline constexpr uint32_t INF_PN = 1'000'000'000u;
inline constexpr size_t DfpnTableSize = 1 << 17;
inline constexpr size_t DfpnMinEntries = 1 << 12;
inline constexpr size_t DfpnMaxEntries = 1 << 19;
static_assert(sizeof(std::atomic<uint32_t>) == 2 * sizeof(std::atomic<uint16_t>));
struct DfpnEntry {
    uint64_t key = 0;
    uint32_t pn = 1;
    uint32_t dn = 1;
    int16_t best_move = -1;
    uint16_t epoch = 0;
    uint8_t meta = 0;   // bits: [mode:2 | is_or:1 | was_defense:1 | def_budget:4]
    uint8_t flags = 0;  // bit0: hit_depth_cap, bit1: best_move_is_defense, bit2: exact disproof
    uint16_t horizon = 0;
    uint16_t proved_plies = 0;
    uint32_t check = 0;
};
static_assert(sizeof(DfpnEntry) == 32);
// One search budget and cache for all workers. Reservation counters in a
// separate, bounded array are hints only: even slot collisions cannot affect
// proof/disproof values or validity. Table slots still check the original key.
struct ParallelDfpn {
    static constexpr size_t Shards = 1024;
    static constexpr size_t GroupWays = 2;
    static_assert(2 * sizeof(DfpnEntry) == 64 && DfpnTableSize % GroupWays == 0);
    struct alignas(64) Stripe {
        std::atomic_flag busy{};
        void lock() noexcept {
            unsigned spins=0;
            while(busy.test_and_set(std::memory_order_acquire)) {
                while(busy.test(std::memory_order_relaxed)) {
                    if (++spins==64) { spins=0; std::this_thread::yield(); }
#if defined(__x86_64__)
                    else __builtin_ia32_pause();
#endif
                }
            }
        }
        void unlock() noexcept { busy.clear(std::memory_order_release); }
    };
    std::array<Stripe, Shards> stripes;
    const size_t mask;
    std::unique_ptr<std::atomic<uint16_t>[]> reservations;
    // Presence/finality filter: no proofs or proof numbers are read from this
    // approximate index. An old hint causes at most a missed lookup.
    // Pack both fingerprints into one non-authoritative atomic snapshot.
    std::unique_ptr<std::atomic<uint32_t>[]> hints;
    static uint16_t tag(uint64_t key) { return uint16_t((key >> 50) | 0x4000u); }
    bool possibly_cached(uint64_t key, bool terminal_only) const {
        const uint32_t packed = hints[slot(key) / GroupWays].load(std::memory_order_relaxed);
        const uint16_t mask = terminal_only ? 0xffffu : 0x7fffu;
        const uint16_t stamp = tag(key) | (terminal_only ? 0x8000u : 0u);
        return (uint16_t(packed) & mask) == stamp || (uint16_t(packed >> 16) & mask) == stamp;
    }
    // These are notification stamps only; proof data remains under the
    // original full-key, epoch, horizon and stripe-lock checks.
    std::array<std::atomic<uint64_t>,MaxCells+1> terminal_revision{};
    // Called with the group stripe held: the sibling fingerprint must not
    // be dropped or data-raced on a replacement.
    void publish(size_t index, uint64_t key, bool terminal, int remaining) {
        auto& h = hints[index / GroupWays];
        const unsigned shift = unsigned(index % GroupWays) * 16;
        const uint32_t stamp = uint32_t(tag(key) | (terminal ? 0x8000u : 0u)) << shift;
        const uint32_t old = h.load(std::memory_order_relaxed);
        const uint32_t next = (old & ~(0xffffu << shift)) | stamp;
        if (old != next) h.store(next, std::memory_order_relaxed);
        if (terminal) terminal_revision[remaining].fetch_add(1, std::memory_order_release);
    }
    std::vector<DfpnEntry>& table;
    std::vector<uint64_t>& identities;
    const uint64_t node_limit;
    std::atomic<uint64_t> nodes{0};
    std::atomic<bool> finished{false};

    ParallelDfpn(std::vector<DfpnEntry>& table, std::vector<uint64_t>& identities, uint64_t limit, size_t slots)
      : mask(slots - 1), reservations(std::make_unique<std::atomic<uint16_t>[]>(slots)),
        hints(std::make_unique<std::atomic<uint32_t>[]>(slots / GroupWays)),
        table(table), identities(identities), node_limit(limit) {}
    size_t slot(uint64_t key) const { return key & mask; }
    Stripe& lock(uint64_t key) { return stripes[(slot(key) / GroupWays) & (Shards - 1)]; }
    unsigned busy(uint64_t key) const {
        return reservations[slot(key)].load(std::memory_order_relaxed);
    }
    unsigned take_nodes() {
        uint64_t n = nodes.load(std::memory_order_relaxed);
        while (n < node_limit) {
            const auto amount = unsigned(std::min<uint64_t>(32,node_limit-n));
            if (nodes.compare_exchange_weak(n, n + amount, std::memory_order_relaxed)) return amount;
        }
        return 0;
    }
    struct Reservation {
        std::atomic<uint16_t>* count;
        Reservation(ParallelDfpn* p, uint64_t key) : count(p ? &p->reservations[p->slot(key)] : nullptr) {
            if (count) count->fetch_add(1, std::memory_order_relaxed);
        }
        ~Reservation() { if (count) count->fetch_sub(1, std::memory_order_relaxed); }
    };
};

inline int dfpn_worker_count() {
    // Six workers total, including the caller. The short-budget guard in
    // run_full_dfpn_parallel still uses the original single-worker path.
    return int(std::min(6u, std::max(1u, std::thread::hardware_concurrency())));
}


// Move-indexed 4-way associative local disproof banks (O(4) lookup, zero pseudo-inheritance).
inline constexpr int DisproofWays = 4;
struct LocalDisproofEntry {
    Moves zone;          // 1-hop (VCF) or 2-hop (VCT/Hidden) 5-window closure of failed subtree
    Moves att_in_zone;   // A_0 & zone
    Moves def_in_zone;   // D_0 & zone
    Moves root_threats;  // active attacker threats at root of B_0
    uint16_t limit = 0;  // failed_plies (VCF) or AttackMode (VCT/Hidden)
    uint8_t attacker = 0;
    bool valid = false;
};
struct DisproofBucket {
    std::array<LocalDisproofEntry, DisproofWays> entries{};
    uint8_t next = 0;
};

// 57.67 KB (3^10 = 59,049 bytes) L1/L2-resident compact base-3 11-cell center LUT.
// bit0: five, bit1: line double-four/live-four, bit2: single rush-four, bit3: true line live-three.
inline constexpr uint8_t B3[32] = {
    0, 1, 3, 4, 9, 10, 12, 13, 27, 28, 30, 31, 36, 37, 39, 40,
    81, 82, 84, 85, 90, 91, 93, 94, 108, 109, 111, 112, 117, 118, 120, 121
};
alignas(64) inline uint8_t g_line11_lut[59049]{};
inline std::once_flag g_line11_once;

void ensure_line11_lut();

struct Offset {
    int8_t row = 0;
    int8_t col = 0;
    bool operator==(const Offset&) const = default;
};

struct VcfLemma {
    std::array<Offset, VcfLemmaCapacity - 2> path{};
    uint8_t length = 0;
    bool operator==(const VcfLemma&) const = default;
};

struct LemmaBucket {
    std::array<VcfLemma, LemmaWays> entries{};
    unsigned next = 0;
};

inline constexpr int WindowFrames[4][2] = {{0, 2}, {1, 5}, {0, 1}, {4, 5}};

inline Offset orient(Offset delta, int frame, bool inverse = false) {
    if (!inverse && (frame & 1)) std::swap(delta.row, delta.col);
    if (frame & 2) delta.row = -delta.row;
    if (frame & 4) delta.col = -delta.col;
    if (inverse && (frame & 1)) std::swap(delta.row, delta.col);
    return delta;
}

inline int lemma_bucket(int direction, int gain, int end, bool reverse) {
    if (reverse) {
        gain = 4 - gain;
        end = 4 - end;
    }
    return 25 * (direction >= 2) + 5 * gain + end;
}

using Proof = std::shared_ptr<ProofNode>;
// Expanded ExactMemo (4096 slots) eliminates thrashing during Full endgame search.
inline constexpr int ExactTableSize = 4096;
inline constexpr int MaxStoredProofNodes = 256;

struct ExactMemo {
    uint64_t key = 0;
    std::array<Moves, 2> stones;
    Proof proof;
    int failed_plies = 0;
    bool valid = false;

    bool matches(uint64_t position, const std::array<Moves, 2>& occupied) const {
        return valid && key == position && stones == occupied;
    }
};

struct Defense {
    std::vector<std::pair<int, Proof>> replies;
    std::vector<ProofAlias> aliases;
    int skipped_reply = -1;
    int skipped_move = -1;
    int plies = 0;
};

enum class AttackMode : uint8_t { Vcf = 0, Vct = 1, Hidden = 2, Full = 3 };

struct Forks {
    Moves proof_responses;
    int first_fork = -1;
};

// DFPN has many forced/shallow nodes. Keep their small child state on
// the stack; large positions fall back to the vector with the same order.
template<typename T, size_t N = 12> struct DfpnChildren {
    std::array<T,N> small;
    std::vector<T> large;
    size_t count=0;
    void push_back(T x) {
        if (count < N) small[count] = x;
        else {
            if (count == N) { large.reserve(2*N); large.assign(small.begin(),small.end()); }
            large.push_back(x);
        }
        ++count;
    }
    void clear() { count = 0; large.clear(); }
    size_t size() const { return count; }
    bool empty() const { return count==0; }
    T* begin() { return count<=N ? small.data() : large.data(); }
    T* end() { return begin()+count; }
    T& operator[](size_t i) { return begin()[i]; }
    T& front() { return (*this)[0]; }
    T& back() { return (*this)[count-1]; }
};

// Recursion borrows one frame per active call. Pointers into ancestor frames
// stay valid when the owner vector grows; sibling calls reuse allocations.
template<class Frame> struct SearchFrames {
    std::vector<std::unique_ptr<Frame>> slots;
    size_t active = 0;

    struct Lease {
        SearchFrames& owner;
        Frame& frame;
        explicit Lease(SearchFrames& o) : owner(o), frame(o.take()) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        ~Lease() { --owner.active; }
    };

    Frame& take() {
        if (active == slots.size())
            slots.emplace_back(std::make_unique_for_overwrite<Frame>());
        return *slots[active++];
    }
    Lease borrow() { return Lease(*this); }
};

struct DfpnChildState {
    uint64_t key;
    uint32_t check,pn,dn;
    uint16_t depth;
    uint8_t cap,meta;
};

template <auto M> struct DfpnColumn {
    DfpnChildren<DfpnChildState>& rows;
    auto size() const { return rows.size(); }
    auto empty() const { return rows.empty(); }
    auto& operator[](unsigned i) { return rows[i].*M; }
};

struct DfpnResult {
    uint32_t pn = 1;
    uint32_t dn = 1;
    int best_move = -1;
    bool hit_depth_cap = false;
    bool used_tt = false;
    bool used_defense = false;
    int proved_plies = 0;
};

// Appendix D-8: Exact bilateral minimal-window antichain disproof entry.
inline constexpr int SemanticCacheSize = 64;
struct SemanticDisproofEntry {
    int attacker = 0;
    int remaining = 0;
    int inert_count = 0;
    bool attack_turn = false;
    bool valid = false;
    Moves active_domain;
    std::vector<Moves> att_antichain;
    std::vector<Moves> def_antichain;
};

// Appendix D-9: Bilateral active-bitmask exact small-kernel result.
inline constexpr size_t KernelTTSize = 4096;
struct KernelMemo {
    uint64_t key = 0;
    uint32_t generation = 0;
    int8_t result = -1;
};
static_assert(sizeof(KernelMemo) == 16);

struct SmallKernelOutcome {
    enum class Kind : uint8_t { Unknown, NoWin, Win } kind = Kind::Unknown;
    int best_move = -1;
};

}  // namespace tactics_detail

using namespace tactics_detail;

struct BoardGeometry {
    std::shared_ptr<const std::vector<WindowGeom>> window_geom;
    std::vector<Link> linked_windows;
    std::array<uint16_t, MaxCells + 1> link_offsets{};
    std::array<Moves, MaxCells> window_footprints;
    std::array<Moves, MaxCells> line_dependents;
    std::array<std::array<uint64_t, 2>, MaxCells> placement_keys{};
    std::array<std::array<uint32_t, 2>, MaxCells> placement_keys2{};
    std::array<int, 32> endpoint_offsets{};
    std::array<std::array<uint8_t, 4>, MaxCells> cell_line{};
    std::array<std::array<uint8_t, 4>, MaxCells> cell_pos{};
    std::array<std::array<uint8_t, 4>, MaxCells> cell_len{};
};
std::shared_ptr<const BoardGeometry> geometry_for(int size);

struct GeniusPastimeSolver::Impl {
    int size;
    int cells;
    std::shared_ptr<const BoardGeometry> geometry;
    Windows windows;
    const decltype(BoardGeometry::linked_windows)& linked_windows;
    const decltype(BoardGeometry::link_offsets)& link_offsets;
    const decltype(BoardGeometry::window_footprints)& window_footprints;
    struct ThreeDelta {
        struct Gain {
            Moves blockers;
            uint8_t kind=0;
        };
        std::vector<Gain> gains;
        std::array<uint16_t, MaxCells> blocker_refs{};
        Moves singles,multis,blocks,dirty, follow_class;
        std::vector<uint8_t> fork_counts;
        Moves dirty_counts,follow_count;
        void reset() { *this={}; }
    };
    std::array<ThreeDelta,2> three_delta;
    bool delta_full_play = false;
    std::array<std::array<uint32_t,MaxCells>,2> active_two{};
    bool active_two_valid=false;
    const decltype(BoardGeometry::line_dependents)& line_dependents;
    std::array<Moves, 2> line_live_threes, dirty_line_threes;
    std::array<bool, 2> line_three_tracking{};
    const decltype(BoardGeometry::placement_keys)& placement_keys;
    const decltype(BoardGeometry::placement_keys2)& placement_keys2;
    std::array<int8_t, MaxCells> grid{};
    Moves legal, dead_cells;
    std::array<uint8_t, MaxCells> live_window_count{};
    std::array<Moves, 2> occupied;
    std::array<int, 2> completed{};
    std::array<int, 2> live_windows{};
    static constexpr uint32_t window_weight(int own_stones, int opp_stones) {
        return opp_stones == 0 && own_stones < 5 ? (1u << own_stones) : 0u;
    }
    std::array<std::array<Moves, 3>, 2> moves;
    std::array<std::array<int, 3>, 2> open_windows{};
    std::array<std::array<uint64_t, (MaxWindows + 63) / 64>, 2> goal_windows{};
    bool track_goal_windows = false;
    std::array<std::array<std::array<uint8_t, MaxCells>, 3>, 2> counts{};
    std::array<std::array<std::array<uint8_t, 32>, MaxCells>, 2> endpoint_refs{};
    std::array<std::array<uint32_t, MaxCells>, 2> endpoint_bits{};
    std::array<Moves, 2> double_fours;
    const decltype(BoardGeometry::endpoint_offsets)& endpoint_offsets;
    std::array<std::array<std::array<uint32_t, 49>, 4>, 2> line_bits{};
    const decltype(BoardGeometry::cell_line)& cell_line;
    const decltype(BoardGeometry::cell_pos)& cell_pos;
    const decltype(BoardGeometry::cell_len)& cell_len;

    std::vector<Memo> table;
    std::vector<ExactMemo> exact;
    size_t dfpn_slot_mask = DfpnTableSize - 1;
    std::vector<DfpnEntry> dfpn_table;
    // Occupancy sidecar only read or filled for terminal values. Each slot
    // stores both colors, without hashes, under the same stripe lock.
    std::vector<uint64_t> dfpn_identities;
    uint16_t dfpn_epoch = 1;
    ParallelDfpn* parallel_dfpn = nullptr;
    bool dfpn_helper = false;
    uint32_t dfpn_credit = 0;
    struct SupportPlan {
        std::array<Moves, 2> board;
        Moves replies;
        Proof proof;
        int remaining;
        uint8_t meta;
    };
    using SupportPlans = std::unordered_multimap<uint64_t,SupportPlan>;
    SupportPlans support_plans;
    Clock::duration full_probe_time{};
    uint64_t full_probe_nodes = 0;
    std::array<uint64_t,256> full_probe_tried{};
    struct ProofLedger {
        struct Shard {
            std::mutex lock;
            struct Witness {
                DfpnEntry entry;
                std::array<Moves,2> stones;
            };
            std::unordered_map<uint64_t,Witness> wins;
            SupportPlans plans;
        };
        std::array<Shard,64> shards;
    };
    ProofLedger* ledger = nullptr;

    std::array<LemmaBucket, LemmaBuckets> lemmas{};
    bool has_lemmas = false;

    std::vector<DisproofBucket> vcf_disproof_bank;
    bool has_vcf_disproofs = false;

    std::vector<DisproofBucket> vct_disproof_bank;
    bool has_vct_disproofs = false;
    std::array<SemanticDisproofEntry, SemanticCacheSize> semantic_cache{};
    unsigned semantic_next = 0;
    bool has_semantic_cache = false;
    std::array<detail::IncidenceKey, 128> incidence_disproofs{};
    std::vector<KernelMemo> kernel_scratch;
    uint32_t kernel_generation = 0;

    uint64_t hash = 0;
    uint32_t hash2 = 0;
    Clock::time_point deadline;
    Clock::time_point hard_deadline;
    SolverTelemetry* stats;
    uint64_t phase_node_limit = 0;
    uint64_t total_node_budget = 0;
    bool stopped = false;
    int root_cap = 0;
    int lemma_attempts_remaining = 0;
    ProofGuide proof_guide;
    int guide_evaluations = 0;

    Impl(int size, SolverTelemetry& stats)
        : Impl(size,stats,geometry_for(size)) {}
    Impl(int size, SolverTelemetry& stats, std::shared_ptr<const BoardGeometry> shape)
        : size(size), cells(size*size), geometry(std::move(shape)),
          windows{geometry->window_geom,std::vector<WindowState>(geometry->window_geom->size())},
          linked_windows(geometry->linked_windows),
          link_offsets(geometry->link_offsets),
          window_footprints(geometry->window_footprints),
          line_dependents(geometry->line_dependents),
          placement_keys(geometry->placement_keys),
          placement_keys2(geometry->placement_keys2),
          endpoint_offsets(geometry->endpoint_offsets),
          cell_line(geometry->cell_line),
          cell_pos(geometry->cell_pos),
          cell_len(geometry->cell_len), stats(&stats) { ensure_line11_lut(); }

    std::unique_ptr<Impl> parallel_clone(SolverTelemetry& out,ParallelDfpn& context) const {
        auto b=std::make_unique<Impl>(size,out,geometry);
        b->windows.state=windows.state;
        b->grid=grid;
        b->legal=legal;
        b->dead_cells=dead_cells;
        b->live_window_count=live_window_count;
        b->occupied=occupied;
        b->completed=completed;
        b->live_windows=live_windows;
        b->moves=moves;
        b->open_windows=open_windows;
        b->goal_windows=goal_windows;
        b->track_goal_windows=track_goal_windows;
        b->counts=counts;
        b->endpoint_refs=endpoint_refs;
        b->endpoint_bits=endpoint_bits;
        b->double_fours=double_fours;
        b->line_bits=line_bits;
        b->active_two=active_two;
        b->active_two_valid=active_two_valid;
        b->delta_full_play=delta_full_play;
        b->line_live_threes=line_live_threes;
        b->dirty_line_threes=dirty_line_threes;
        b->line_three_tracking=line_three_tracking;
        b->hash=hash;
        b->hash2=hash2;
        b->deadline=deadline;
        b->hard_deadline=hard_deadline;
        b->phase_node_limit=phase_node_limit;
        b->total_node_budget=total_node_budget;
        b->root_cap=root_cap;
        b->dfpn_epoch=dfpn_epoch;
        b->dfpn_slot_mask=dfpn_slot_mask;
        b->ledger=ledger;
        b->full_probe_time=full_probe_time;
        b->full_probe_nodes=full_probe_nodes;
        b->has_vct_disproofs=has_vct_disproofs;
        b->vct_disproof_bank=vct_disproof_bank;
        b->dfpn_helper=true; b->parallel_dfpn=&context;
        return b;
    }

    std::span<const Link> links(int move) const {
        const int first = link_offsets[move];
        return std::span(linked_windows).subspan(first, link_offsets[move + 1] - first);
    }

    static int endpoint_slot(int direction, int distance) {
        return 8 * direction + distance + 4 - (distance > 0);
    }

    static bool multiple_endpoints(uint32_t mask) { return (mask & (mask - 1)) != 0; }

    void update_endpoint(int p, int gain, int slot, int delta) {
        auto& refs = endpoint_refs[p][gain][slot];
        const bool existed = refs != 0;
        refs += delta;
        if (existed == (refs != 0)) return;
        auto& bits = endpoint_bits[p][gain];
        const bool old_fork = multiple_endpoints(bits);
        bits ^= uint32_t(1) << slot;
        // Other gains can read this followup's endpoint mask, even if
        // the original five-window of the gain does not contain this stone.
        auto& tc=three_delta[p];
        if (delta_full_play) {
            if (!tc.gains.empty())tc.follow_class.set(gain);
            if (!tc.fork_counts.empty())tc.follow_count.set(gain);
        }
        if (old_fork == multiple_endpoints(bits)) return;
        if (old_fork) double_fours[p].clear(gain);
        else double_fours[p].set(gain);
    }

    void toggle_two(const Window& w,int p) {
        for(unsigned bits=w.empty;bits;bits&=bits-1){
            const auto i=std::countr_zero(bits);
            const auto cell=w.cells[i];
            active_two[p][cell]^=uint32_t(1)<<w.local[i];
            if(delta_full_play){
                auto& c=three_delta[p];
                if(!c.gains.empty())c.dirty.set(cell);
                if(!c.fork_counts.empty())c.dirty_counts.set(cell);
            }
        }
    }
    void build_two() {
        active_two={};
        for(const auto& w:windows) {
            if(w.stones[0]==2 && !w.stones[1])toggle_two(w,0);
            if(w.stones[1]==2 && !w.stones[0])toggle_two(w,1);
        }
        active_two_valid=true;
    }
    void contribution(const Window& w, int delta) {
        const int p = w.stones[0] > 0 ? 0 : 1;
        const int n = w.stones[p];
        if (n < 2 || w.stones[1 - p]) return;
        if(delta==1)apply_open_window<1>(w,p,n);
        else apply_open_window<-1>(w,p,n);
    }
    template<int Delta>
    void apply_open_window(const Window& w,int p,int n) {
        if(n==5){completed[p]+=Delta;return;}
        auto& count=counts[p][n-2]; auto& set=moves[p][n-2];
        auto& tc=three_delta[p];
        ++open_windows[p][n-2]; if constexpr(Delta<0) open_windows[p][n-2]-=2;
        const auto adjust=[&](int m) {
            if constexpr(Delta>0) {if(count[m]++==0)set.set(m);}
            else {if(--count[m]==0)set.clear(m);}
        };
        const int a=std::countr_zero(unsigned(w.empty));
        if(n==4) {
            const int m=w.cells[a];
            if(delta_full_play&&!tc.gains.empty())tc.dirty.set(m);
            adjust(m); return;
        }
        if(n==3) {
            const int b=std::countr_zero(unsigned(w.empty&(w.empty-1)));
            const int x=w.cells[a],y=w.cells[b],slot=endpoint_slot(w.direction,b-a);
            update_endpoint(p,x,slot,Delta);update_endpoint(p,y,slot^7,Delta);
            if(delta_full_play&&!tc.gains.empty()){tc.dirty.set(x);tc.dirty.set(y);}
            adjust(x);adjust(y);return;
        }
        const bool mark_gains=active_two_valid&&delta_full_play&&!tc.gains.empty();
        const bool mark_counts=active_two_valid&&delta_full_play&&!tc.fork_counts.empty();
        for(unsigned bits=w.empty;bits;bits&=bits-1){
            const int i=std::countr_zero(bits),m=w.cells[i];
            if(active_two_valid) {
                active_two[p][m]^=uint32_t(1)<<w.local[i];
                if(mark_gains)tc.dirty.set(m);
                if(mark_counts)tc.dirty_counts.set(m);
            }
            adjust(m);
        }
    }

    void toggle_goal_window(int p, unsigned id) {
        goal_windows[p][id / 64] ^= uint64_t{1} << (id % 64);
    }

    struct ScopedGoalIndex {
        Impl& board;
        explicit ScopedGoalIndex(Impl& board) : board(board) {
            board.goal_windows = {};
            for (unsigned id = 0; id < board.windows.size(); ++id) {
                const auto& w = board.windows[id];
                const int p = w.stones[0] ? 0 : 1;
                if (!w.stones[1 - p] && w.stones[p] >= 2 && w.stones[p] < 5)
                    board.toggle_goal_window(p, id);
            }
            board.track_goal_windows = true;
        }
        ~ScopedGoalIndex() { board.track_goal_windows = false; }
    };

    template<class Visitor>
    void for_goal_windows(int p, Visitor visit) const {
        if (track_goal_windows) {
            const auto& words = goal_windows[p];
            const unsigned used = (windows.size() + 63) / 64;
            for (unsigned i = 0; i < used; ++i)
                for (auto bits = words[i]; bits; bits &= bits - 1)
                    visit(windows[64 * i + std::countr_zero(bits)]);
            return;
        }
        auto anchors = moves[p][0];
        anchors.add(moves[p][1]);
        anchors.add(moves[p][2]);
        for (int m; (m = anchors.pop()) >= 0;)
            for (const auto& link : links(m)) {
                const auto& w = windows[link.window];
                const unsigned rest = w.empty;
                if (!w.stones[1 - p] && w.stones[p] >= 2 && w.stones[p] < 5 &&
                    link.bit == (rest & -rest)) visit(w);
            }
    }

    void load(const int8_t input[25][25]);

    void load_neighbor(const int8_t input[25][25]);

    void change(int m, int p, bool play, bool measure = true);

    struct ScopedMove {
        Impl& board;
        int move;
        int player;
        ScopedMove(Impl& board, int move, int player)
            : board(board), move(move), player(player) { board.change(move, player, true); }
        ~ScopedMove() { board.change(move, player, false); }
    };

    bool take_parallel_credit() {
        if (!dfpn_credit) dfpn_credit=parallel_dfpn->take_nodes();
        if (!dfpn_credit) return false;
        --dfpn_credit;
        return true;
    }

    bool tick(int depth_val) {
        if (stopped) return false;
        if (stats->total_nodes >= phase_node_limit || stats->total_nodes >= total_node_budget ||
            ((stats->total_nodes & (parallel_dfpn ? 15u : 63u)) == 0 && Clock::now() >= deadline) ||
            (parallel_dfpn && (parallel_dfpn->finished.load(std::memory_order_relaxed) ||
                               !take_parallel_credit()))) {
            stopped = true;
            return false;
        }
        ++stats->total_nodes;
        if (depth_val > stats->max_depth_reached) stats->max_depth_reached = depth_val;
        return true;
    }

    Moves five_window_closure(Moves seeds) const {
        Moves out = seeds;
        for (int m; (m = seeds.pop()) >= 0;) out.add(window_footprints[m]);
        return out;
    }

    // O(1) compact 57.67 KB base-3 single-line classifier (4 cycles per direction).
    uint8_t line11_class(int p, int m, int d) const {
        const int len = cell_len[m][d];
        if (len < 5) return 0;
        const int lid = cell_line[m][d];
        const int pos = cell_pos[m][d];
        const uint64_t inside = (1ULL << len) - 1ULL;
        const uint64_t my_pad = uint64_t(line_bits[p][d][lid]) << 5;
        const uint64_t opp_pad = ((uint64_t(line_bits[1 - p][d][lid]) | ~inside) << 5) | 0x1FULL;
        const uint32_t my_11 = uint32_t((my_pad >> pos) & 0x7FFULL);
        const uint32_t opp_11 = uint32_t((opp_pad >> pos) & 0x7FFULL);
        const uint32_t idx = (B3[my_11 & 0x1Fu] + 2u * B3[opp_11 & 0x1Fu]) +
                             243u * (B3[(my_11 >> 6) & 0x1Fu] + 2u * B3[(opp_11 >> 6) & 0x1Fu]);
        return g_line11_lut[idx];
    }

    // Fast exact 2D VCT three-candidate filter: O(1) line-LUT live-3s U 2-stone windows touching moves[p][1].
    std::pair<Moves,Moves> wide_and_cross_two_builders(int p) const;
    Moves open_two_builders(int p) const;

    Moves fast_three_candidates(int p);

    // Cross-board negative matches are ordering hints. Only an exact board
    // memo can skip an unproved attack.
    bool probe_vcf_move_disproof(int p, int move, int remaining, const Moves& cur_threats) {
        if (!has_vcf_disproofs || !moves[1 - p][2].empty() || vcf_disproof_bank.empty()) return false;
        ++stats->local_disproof_lookups;
        for (const auto& entry : vcf_disproof_bank[move].entries) {
            if (!entry.valid || entry.attacker != p || entry.limit < remaining) continue;
            if (!entry.def_in_zone.subset_of(occupied[1 - p])) continue;
            if (!occupied[p].masked_subset_of(entry.zone, entry.att_in_zone)) continue;
            if (!cur_threats.subset_of(entry.root_threats)) continue;
            ++stats->local_disproof_hits;
            return true;
        }
        return false;
    }

    void learn_vcf_move_disproof(int p, int move, int remaining, const Moves& touched, const Moves& root_threats) {
        if (remaining < 3 || touched.empty()) return;
        if (vcf_disproof_bank.empty()) vcf_disproof_bank.resize(cells);
        Moves zone = five_window_closure(touched);
        Moves att_z = occupied[p];
        att_z.intersect(zone);
        Moves def_z = occupied[1 - p];
        def_z.intersect(zone);
        auto& bucket = vcf_disproof_bank[move];
        bucket.entries[bucket.next++ % DisproofWays] = {
            zone, att_z, def_z, root_threats, uint16_t(remaining), uint8_t(p), true
        };
        has_vcf_disproofs = true;
        ++stats->local_disproof_learned;
    }

    // The wider VCT footprint is also an ordering hint.
    bool probe_vct_move_disproof(int p, AttackMode mode, int move, const Moves& cur_threats) {
        if (!has_vct_disproofs || !moves[1 - p][2].empty() || vct_disproof_bank.empty()) return false;
        ++stats->local_disproof_lookups;
        const uint8_t m_code = static_cast<uint8_t>(mode);
        for (const auto& entry : vct_disproof_bank[move].entries) {
            if (!entry.valid || entry.attacker != p || entry.limit < m_code) continue;
            if (!entry.def_in_zone.subset_of(occupied[1 - p])) continue;
            if (!occupied[p].masked_subset_of(entry.zone, entry.att_in_zone)) continue;
            if (!cur_threats.subset_of(entry.root_threats)) continue;
            ++stats->local_disproof_hits;
            return true;
        }
        return false;
    }

    void learn_vct_move_disproof(int p, AttackMode mode, int move, const Moves& touched, const Moves& root_threats) {
        if (touched.empty()) return;
        if (vct_disproof_bank.empty()) vct_disproof_bank.resize(cells);
        Moves z2 = five_window_closure(five_window_closure(touched));
        Moves att_z = occupied[p];
        att_z.intersect(z2);
        Moves def_z = occupied[1 - p];
        def_z.intersect(z2);
        auto& bucket = vct_disproof_bank[move];
        bucket.entries[bucket.next++ % DisproofWays] = {
            z2, att_z, def_z, root_threats, static_cast<uint8_t>(mode), uint8_t(p), true
        };
        has_vct_disproofs = true;
        ++stats->local_disproof_learned;
    }

    std::pair<int, int> endpoints(int p, int m) {
        ++stats->eval_threat_count;
        const auto bits = endpoint_bits[p][m];
        if (!bits) return {-1, -1};
        const auto rest = bits & (bits - 1);
        return {m + endpoint_offsets[std::countr_zero(bits)],
                rest ? m + endpoint_offsets[std::countr_zero(rest)] : -1};
    }

    Forks forks(int p, Moves candidate_fours) {
        Forks result{legal, -1};
        candidate_fours.intersect(double_fours[p]);
        for (int m; (m = candidate_fours.pop()) >= 0;) {
            if (result.first_fork < 0) result.first_fork = m;
            Moves cut;
            cut.set(m);
            // With three or more distinct completions, removing any one
            // endpoint still leaves a double four.
            if (std::popcount(endpoint_bits[p][m]) == 2) {
                const auto [one, two] = endpoints(p, m);
                cut.set(one);
                cut.set(two);
            }
            result.proof_responses.intersect(cut);
            if (result.proof_responses.first() < 0) break;
        }
        return result;
    }

    int eligible_windows(int p, int rank) const {
        const auto& open = open_windows[p];
        return open[2] + (rank <= 1 ? open[1] : 0) + (rank == 0 ? open[0] : 0);
    }

    // Any common cut must lie in one witness window. Per-cell incidence
    // counts already include every eligible window, including overlapping ones.
    Moves common_window_cuts(int p, int rank, int total) const {
        if (total == 0 || total > 20) return {};
        const auto& open = open_windows[p];
        const int witness_rank = open[2] ? 2 : open[1] ? 1 : 0;
        const int anchor = moves[p][witness_rank].first();
        for (const auto& link : links(anchor)) {
            const auto& w = windows[link.window];
            if (w.stones[1 - p] || w.stones[p] != witness_rank + 2) continue;
            Moves result;
            const auto& degree = counts[p];
            for (unsigned bits = w.empty; bits; bits &= bits - 1) {
                const int m = w.cells[std::countr_zero(bits)];
                const int covered = degree[2][m] + (rank <= 1 ? degree[1][m] : 0) +
                                    (rank == 0 ? degree[0][m] : 0);
                if (covered == total) result.set(m);
            }
            return result;
        }
        return {};
    }

    bool has_window_refutation(int p, int plies) const {
        // Defender to move. Every winning five needs at most this many
        // future attacker stones. A single defender move can kill all such windows.
        const int turns = plies / 2;
        if (turns != 2 && turns != 3) return false;
        const int rank = 3 - turns;
        const int total = eligible_windows(p, rank);
        return total == 0 || !common_window_cuts(p, rank, total).empty();
    }

    // -------------------------------------------------------------------------
    // Appendix D-1: Exact Integer Finite-Window Potential Function (scale 32 = 1.0)
    // Weight per reachable attacker window of gap d is 2^(5-d). Strictly < 32 => no forced win.
    // -------------------------------------------------------------------------
    uint32_t potential_int(int p, int att_turns) const {
        if (att_turns <= 0) return 0u;
        if (att_turns <= 3) {
            return 16u * open_windows[p][2] +
                   (att_turns >= 2 ? 8u * open_windows[p][1] : 0u) +
                   (att_turns >= 3 ? 4u * open_windows[p][0] : 0u);
        }
        if (legal.count() > 28) return 32u;
        uint32_t total = 0u;
        for (const auto& w : windows) {
            if (w.stones[1 - p]) continue;
            const int gap = 5 - w.stones[p];
            if (gap >= 1 && gap <= att_turns) {
                total += 1u << (5 - gap);
                if (total >= 32u) return total;
            }
        }
        return total;
    }

    uint32_t move_potential_after(int p, int m, int att_turns) const {
        if (att_turns <= 1) return counts[p][2][m] ? 32u : 0u;
        if (att_turns <= 3) {
            const uint32_t p_keep = 16u * open_windows[p][2] +
                                    (att_turns == 3 ? 8u * open_windows[p][1] : 0u);
            const uint32_t w_keep = 16u * counts[p][2][m] +
                                    (att_turns == 3 ? 8u * counts[p][1][m] : 0u);
            const uint32_t w_edge = (att_turns == 2 ? 8u * counts[p][1][m] : 4u * counts[p][0][m]);
            return p_keep + w_keep + 2u * w_edge;
        }
        return 32u;
    }

    bool weighted_defense_cut(int p, int turns, uint32_t potential) const {
        if (turns < 2 || turns > 3) return false;
        // After occupying a legal cut, Maker moves first with the same
        // number of stones left. A residual potential below 1/2 suffices.
        const uint32_t need = potential - 15u;
        const auto& five = moves[p][2];
        if (five.multiple() || need > (five.empty() ? 20u * 8u : 20u * 16u)) return false;
        const auto& degree = counts[p];
        auto covers = [&](int m) {
            return 16u * degree[2][m] + 8u * degree[1][m] + (turns == 3 ? 4u * degree[0][m] : 0u);
        };
        if (const int forced = five.first(); forced >= 0) return covers(forced) >= need;
        auto options = moves[p][1];
        if (turns == 3) options.add(moves[p][0]);
        for (int m; (m = options.pop()) >= 0;)
            if (covers(m) >= need) return true;
        return false;
    }

    static constexpr int ThreeGoalCapacity = 40;
    static constexpr int UnqueriedThreeCut = -3;
    static constexpr int NoThreeCut = -2;
    static constexpr int PassThreeCut = -1;

    struct ThreeGoalKey {
        std::array<uint16_t, ThreeGoalCapacity> windows;
        uint64_t hash = 0x65eadead;
        int count = 0;
    };

    struct ThreeGoalMemo {
        ThreeGoalKey key;
        int cut = UnqueriedThreeCut;
        int attack = -1;
    };

    std::vector<ThreeGoalMemo> three_goal_memo;

    struct RankThreeProjection {
        detail::RankThreeCut graph;
        std::array<int, 64> cell;
        Moves active;
        int size = 0;
    };

    bool rank_three_projection(int p, RankThreeProjection& projection) const {
        if (eligible_windows(p, 0) > ThreeGoalCapacity) return false;
        projection.active = moves[p][0];
        projection.active.add(moves[p][1]);
        projection.active.add(moves[p][2]);
        if (projection.active.count() > 64) return false;

        std::array<uint8_t, MaxCells> index;
        auto anchors = projection.active;
        for (int m; (m = anchors.pop()) >= 0;) {
            index[m] = uint8_t(projection.size);
            projection.cell[projection.size++] = m;
        }
        // The capacity above guarantees space for every triple.
        for_goal_windows(p, [&](const Window& w) {
            uint64_t edge = 0;
            for (unsigned rest = w.empty; rest; rest &= rest - 1)
                edge |= uint64_t{1} << index[w.cells[std::countr_zero(rest)]];
            projection.graph.add(edge);
        });
        return true;
    }

    ThreeGoalMemo& three_memo(int p) {
        ThreeGoalKey key;
        for_goal_windows(p, [&](const Window& w) {
            const auto packed = uint16_t(w.id * 32 + w.empty);
            key.windows[key.count++] = packed;
            key.hash = (key.hash ^ packed) * 0x100000001b3ULL;
        });
        constexpr unsigned TableCapacity = 1024;
        if (three_goal_memo.empty()) three_goal_memo.resize(TableCapacity);
        auto& entry = three_goal_memo[mix(key.hash) & (TableCapacity - 1)];
        if (entry.key.count != key.count || entry.key.hash != key.hash ||
            !std::equal(key.windows.begin(), key.windows.begin() + key.count, entry.key.windows.begin())) {
            entry.key.hash = key.hash;
            entry.key.count = key.count;
            std::copy_n(key.windows.begin(), key.count, entry.key.windows.begin());
            entry.cut = UnqueriedThreeCut;
            entry.attack = -1;
        }
        return entry;
    }

    int three_goal_verdict(int p, bool attack_turn) {
        // The cache is keyed by the exact rank-three goal family. Moves
        // outside the family can change the four-turn problem but cannot
        // change the cached three-turn result.
        if (eligible_windows(p, 0) > ThreeGoalCapacity) return UnqueriedThreeCut;
        auto& entry = three_memo(p);
        if (attack_turn && entry.attack >= 0) {
            ++stats->three_goal_cache_hits;
            return entry.attack;
        }
        if (!attack_turn && entry.cut != UnqueriedThreeCut) {
            ++stats->three_goal_cache_hits;
            return entry.cut;
        }
        RankThreeProjection projection;
        if (!rank_three_projection(p, projection)) return UnqueriedThreeCut;
        if (attack_turn) {
            entry.attack = projection.graph.attack_plan() != 0;
            return entry.attack;
        }
        const auto defense = projection.graph.defense_cut();
        entry.cut = !defense ? NoThreeCut : !*defense ? PassThreeCut
                                                      : projection.cell[std::countr_zero(*defense)];
        return entry.cut;
    }

    bool rank_three_refutation(int p, int remaining) {
        if (remaining / 2 != 3) return false;
        RankThreeProjection projection;
        if (!rank_three_projection(p, projection) || !projection.graph.defender_can_hold()) return false;
        ++stats->rank_three_prunes;
        return true;
    }

    Moves rank_three_gains(Moves gains, int p, int plies);

    Moves coupled_weak_gains(Moves weak, int p, const Moves& core, int cut, int own_stones) const {
        std::array<uint64_t, (MaxWindows + 63) / 64> seen{};
        std::array<std::array<Moves, 2>, 4> forbidden;
        Moves coupled;
        auto anchors = core;
        for (int anchor; (anchor = anchors.pop()) >= 0;) {
            for (const auto& link : links(anchor)) {
                const auto& w = windows[link.window];
                if (w.stones[p] != own_stones || w.stones[1 - p]) continue;
                const auto bit = uint64_t{1} << (link.window % 64);
                auto& word = seen[link.window / 64];
                if (word & bit) continue;
                word |= bit;

                unsigned options = 0, in_core = 0;
                bool already_blocked = false;
                for (unsigned empty = w.empty; empty; empty &= empty - 1) {
                    const unsigned slot = empty & -empty;
                    const int m = w.cells[std::countr_zero(slot)];
                    if (m == cut) { already_blocked = true; break; }
                    if (weak.has(m)) options |= slot;
                    else if (core.has(m)) in_core |= slot;
                }
                if (already_blocked || !options || !in_core) continue;

                auto& phase = forbidden[w.direction];
                const int end = w.cells[std::countr_zero(unsigned(w.empty))];
                const int pos = cell_pos[end][w.direction];
                const int line = cell_line[end][w.direction];
                const auto stones = line_bits[0][w.direction][line] | line_bits[1][w.direction][line];
                const int before_window = pos - std::popcount(stones & ((1u << pos) - 1));
                for (; options; options &= options - 1) {
                    const unsigned gain = options & -options;
                    const int m = w.cells[std::countr_zero(gain)];
                    if (coupled.has(m)) continue;
                    const unsigned allowed = own_stones
                        ? detail::adjacent_pair_phases(w.empty, gain, in_core, before_window)
                        : detail::quadruple_pair_phases(gain, in_core, before_window);
                    if (!allowed) {
                        coupled.set(m);
                    } else if (allowed != 3) {
                        const int keep = std::countr_zero(allowed);
                        phase[1 - keep].set(m);
                        if (phase[keep].has(m)) coupled.set(m);
                    }
                }
            }
        }
        return coupled;
    }

    Moves after_three_goal_cut(int p, int cut) const {
        Moves core;
        if (cut < 0) {
            core = moves[p][0];
            core.add(moves[p][1]);
            core.add(moves[p][2]);
        } else {
            for_goal_windows(p, [&](const auto& w) {
                if (std::find(w.cells.begin(), w.cells.end(), cut) != w.cells.end()) return;
                for (unsigned empty = w.empty; empty; empty &= empty - 1)
                    core.set(w.cells[std::countr_zero(empty)]);
            });
        }
        return core;
    }

    Moves paired_axis_refutations(Moves gains, int p, const Moves& core, int cut, int own_stones) const {
        gains.remove(core);
        if (cut >= 0) gains.clear(cut);
        if (!gains.empty()) gains.remove(coupled_weak_gains(gains, p, core, cut, own_stones));
        return gains;
    }

    Moves rank_four_gains(Moves gains, int p);

    struct FourGoalProjection {
        std::array<uint16_t, detail::ShortGoalSearch::MaxGoals> windows;
        Moves active;
        uint64_t hash = 0x1b5429f3;
        int size = 0;
    };

    struct FourGoalMemo {
        std::array<uint16_t, detail::ShortGoalSearch::MaxGoals> windows;
        uint64_t hash = 0;
        int size = -1;
        int cut = NoThreeCut;
    };

    std::vector<FourGoalMemo> four_goal_memo;

    bool four_goal_projection(int p, FourGoalProjection& projection) const {
        const auto add = [&](const Window& w) {
            if (projection.size == int(projection.windows.size())) return false;
            const auto signature = uint16_t(w.id * 32 + w.empty);
            projection.windows[projection.size++] = signature;
            projection.hash = (projection.hash ^ signature) * 0x100000001b3ULL;
            for (unsigned empty = w.empty; empty; empty &= empty - 1)
                projection.active.set(w.cells[std::countr_zero(empty)]);
            return true;
        };
        if (eligible_windows(p, 0) > detail::ShortGoalSearch::MaxGoals) return false;
        for_goal_windows(p, add);
        auto seeds = occupied[p];
        for (int m; (m = seeds.pop()) >= 0;)
            for (const auto& link : links(m)) {
                const auto& w = windows[link.window];
                if (w.stones[p] == 1 && !w.stones[1 - p] && !add(w)) return false;
            }
        return projection.active.count() <= detail::ShortGoalSearch::MaxCells;
    }

    int four_goal_cut(const FourGoalProjection& projection, int preferred, int p) {
        constexpr unsigned MemoCapacity = 1024;
        if (four_goal_memo.empty()) four_goal_memo.resize(MemoCapacity);
        auto& entry = four_goal_memo[mix(projection.hash) & (MemoCapacity - 1)];
        if (entry.hash == projection.hash && entry.size == projection.size &&
            std::equal(projection.windows.begin(), projection.windows.begin() + projection.size, entry.windows.begin())) {
            ++stats->four_goal_cache_hits;
            return entry.cut;
        }

        std::array<int, detail::ShortGoalSearch::MaxCells> cells;
        std::array<uint8_t, MaxCells> index;
        int count = 0;
        auto left = projection.active;
        for (int m; (m = left.pop()) >= 0;) {
            cells[count] = m;
            index[m] = uint8_t(count++);
        }
        std::array<detail::GoalMask, detail::ShortGoalSearch::MaxGoals> packed;
        for (int i = 0; i < projection.size; ++i) {
            const unsigned signature = projection.windows[i];
            const auto& w = windows[signature >> 5];
            for (unsigned empty = signature & 31u; empty; empty &= empty - 1)
                packed[i].set(index[w.cells[std::countr_zero(empty)]]);
        }
        detail::GoalMask suggested, excluded;
        if (preferred >= 0) suggested.set(index[preferred]);
        if (preferred >= PassThreeCut) {
            // Any gain refuted before an extra defender stone is still
            // refuted after it. Apply the four-turn certificate once for
            // all of the root support's candidate defensive replies.
            auto failed = paired_axis_refutations(projection.active, p,
                                                  after_three_goal_cut(p, preferred), preferred, 1);
            for (int m; (m = failed.pop()) >= 0;) excluded.set(index[m]);
        }
        detail::ShortGoalSearch solver(192);
        const auto result = solver.solve({packed.data(), size_t(projection.size)}, 4,
                                         /*maker_first=*/false, suggested, excluded);
        stats->goal_search_nodes += solver.visited();
        stats->goal_component_splits += solver.splits();
        stats->goal_support_skips += solver.skipped_defenses();
        entry.hash = projection.hash;
        entry.size = projection.size;
        std::copy_n(projection.windows.begin(), projection.size, entry.windows.begin());
        entry.cut = NoThreeCut;
        if (result.result == detail::ShortGoalSearch::Result::Hold) {
            ++stats->goal_search_holds;
            entry.cut = result.defense ? cells[result.defense.first()] : PassThreeCut;
        }
        return entry.cut;
    }

    Moves rank_five_gains(Moves gains, int p);

    bool potential_no_win(int p, int remaining, bool attack_turn);

    // -------------------------------------------------------------------------
    // Appendix D-8 helper: Minimal window antichain extraction for one player.
    // -------------------------------------------------------------------------
    static void reduce_antichain_u64(std::vector<uint64_t>& edges) {
        std::sort(edges.begin(), edges.end(), [](uint64_t a, uint64_t b) {
            const int pa = std::popcount(a), pb = std::popcount(b);
            return pa != pb ? pa < pb : a < b;
        });
        edges.erase(std::unique(edges.begin(), edges.end()), edges.end());
        size_t keep = 0;
        for (size_t i = 0; i < edges.size(); ++i) {
            bool redundant = false;
            for (size_t j = 0; j < keep; ++j) {
                if ((edges[i] & edges[j]) == edges[j]) { redundant = true; break; }
            }
            if (!redundant) edges[keep++] = edges[i];
        }
        edges.resize(keep);
    }

    std::vector<Moves> reachable_antichain(int p, int turns) const {
        if (turns <= 0) return {};
        struct Goal { Moves cells; uint8_t gap; };
        std::vector<Goal> goals;
        auto collect = [&](const Window& w, int gap) {
            Moves cells;
            for (unsigned mask = w.empty; mask; mask &= mask - 1)
                cells.set(w.cells[std::countr_zero(mask)]);
            goals.push_back({cells, uint8_t(gap)});
        };
        if (turns <= 3) {
            for_goal_windows(p, [&](const Window& w) {
                const int gap = 5 - w.stones[p];
                if (gap <= turns) collect(w, gap);
            });
        } else {
            for (const auto& w : windows) {
                const int gap = 5 - w.stones[p];
                if (!w.stones[1 - p] && gap >= 1 && gap <= turns) collect(w, gap);
            }
        }
        std::sort(goals.begin(), goals.end(), [](const Goal& a, const Goal& b) {
            return a.gap != b.gap ? a.gap < b.gap : a.cells.words < b.cells.words;
        });
        goals.erase(std::unique(goals.begin(), goals.end(),
                               [](const Goal& a, const Goal& b) { return a.cells == b.cells; }), goals.end());
        std::vector<Moves> result;
        result.reserve(goals.size());
        for (const auto& goal : goals) {
            if (!std::any_of(result.begin(), result.end(),
                             [&](const Moves& kept) { return kept.subset_of(goal.cells); }))
                result.push_back(goal.cells);
        }
        return result;
    }

    // -------------------------------------------------------------------------
    // Appendix D-5, D-6, D-7: Maker-Breaker Structural Defense Certificates
    // -------------------------------------------------------------------------
    static bool mb_potential_no_win(const std::vector<uint64_t>& edges, int att_turns, bool att_first) {
        if (edges.empty() || att_turns <= 0) return true;
        uint32_t total = 0u, p_keep = 0u;
        uint64_t active = 0ULL;
        for (uint64_t e : edges) {
            const int d = std::popcount(e);
            if (d == 0) return false;
            if (d > att_turns) continue;
            active |= e;
            const uint32_t wt = 1u << (5 - d);
            total += wt;
            if (d < att_turns) p_keep += wt;
        }
        if (!att_first) return total < 32u;
        if (total < 16u) return true;
        if (p_keep >= 32u) return false;
        for (uint64_t rem = active; rem; rem &= rem - 1) {
            const uint64_t bit = rem & -rem;
            uint32_t after = p_keep;
            for (uint64_t e : edges) {
                if (!(e & bit)) continue;
                const int d = std::popcount(e);
                if (d == 1) return false;
                if (d <= att_turns) {
                    const uint32_t wt = 1u << (5 - d);
                    after += (d == att_turns) ? (2u * wt) : wt;
                }
            }
            if (after >= 32u) return false;
        }
        return true;
    }

    static bool mb_can_defend_exact(const std::vector<uint64_t>& edges, int att_turns,
                                    bool att_first, int& budget) {
        if (edges.empty() || att_turns <= 0) return true;
        if (mb_potential_no_win(edges, att_turns, att_first)) return true;
        if (budget <= 0) return false;
        --budget;

        uint64_t singles = 0ULL, active = 0ULL;
        for (uint64_t e : edges) {
            const int d = std::popcount(e);
            if (d == 0) return false;
            if (d > att_turns) continue;
            active |= e;
            if (d == 1) singles |= e;
        }
        if (att_first && singles) return false;
        if (!att_first && singles) {
            if (singles & (singles - 1)) return false;
            std::vector<uint64_t> next;
            for (uint64_t e : edges) {
                if (!(e & singles) && std::popcount(e) <= att_turns) next.push_back(e);
            }
            return mb_can_defend_exact(next, att_turns, true, budget);
        }
        if (std::popcount(active) > 12 || edges.size() > 20) return false;

        std::array<std::pair<uint32_t, int>, 64> ranked;
        int n_ranked = 0;
        for (uint64_t rem = active; rem; rem &= rem - 1) {
            const int b = std::countr_zero(rem);
            uint32_t sc = 0u;
            for (uint64_t e : edges) {
                if (e & (1ULL << b)) sc += 1u << (5 - std::min(5, std::popcount(e)));
            }
            ranked[n_ranked++] = {sc, b};
        }
        std::sort(ranked.begin(), ranked.begin() + n_ranked,
                  [](const auto& a, const auto& b) { return a.first > b.first; });

        if (!att_first) {
            const int try_n = std::min(n_ranked, 4);
            for (int i = 0; i < try_n; ++i) {
                const uint64_t bit = 1ULL << ranked[i].second;
                std::vector<uint64_t> next;
                for (uint64_t e : edges) {
                    if (!(e & bit) && std::popcount(e) <= att_turns) next.push_back(e);
                }
                if (mb_can_defend_exact(next, att_turns, true, budget)) return true;
            }
            return false;
        }
        for (int i = 0; i < n_ranked; ++i) {
            const uint64_t bit = 1ULL << ranked[i].second;
            std::vector<uint64_t> next;
            for (uint64_t e : edges) {
                if (e & bit) {
                    const uint64_t shrunk = e & ~bit;
                    if (!shrunk) return false;
                    if (std::popcount(shrunk) <= att_turns - 1) next.push_back(shrunk);
                } else if (std::popcount(e) <= att_turns - 1) {
                    next.push_back(e);
                }
            }
            reduce_antichain_u64(next);
            if (!mb_can_defend_exact(next, att_turns - 1, false, budget)) return false;
        }
        return true;
    }

    static std::vector<std::vector<uint64_t>> split_components_u64(const std::vector<uint64_t>& edges) {
        std::vector<std::vector<uint64_t>> comps;
        std::vector<uint8_t> vis(edges.size(), 0);
        for (size_t i = 0; i < edges.size(); ++i) {
            if (vis[i]) continue;
            vis[i] = 1;
            std::vector<uint64_t> comp{edges[i]};
            uint64_t mask = edges[i];
            bool grew = true;
            while (grew) {
                grew = false;
                for (size_t j = 0; j < edges.size(); ++j) {
                    if (!vis[j] && (edges[j] & mask)) {
                        vis[j] = 1;
                        mask |= edges[j];
                        comp.push_back(edges[j]);
                        grew = true;
                    }
                }
            }
            comps.push_back(std::move(comp));
        }
        return comps;
    }

    bool certify_mb_component(const std::vector<uint64_t>& edges, int att_turns,
                              bool att_first, bool allow_gift) {
        if (Clock::now() >= deadline) return false;
        if (edges.empty() || att_turns <= 0) return true;
        if (mb_potential_no_win(edges, att_turns, att_first)) return true;
        if (att_turns == 3) {
            detail::RankThreeCut graph;
            for (const auto edge : edges)
                if (!graph.add(edge)) return false;
            const bool hold = att_first ? !graph.attack_plan() : graph.defender_can_hold();
            if (hold) ++stats->rank_three_prunes;
            return hold;
        }

        // Appendix D-6: Disjoint Defensive Pairing + Residual Small Core
        {
            uint64_t used = 0ULL;
            std::vector<uint64_t> cur = edges;
            bool paired_any = false;
            for (int step = 0; step < 6 && !cur.empty(); ++step) {
                uint64_t best_pair = 0ULL;
                int best_score = 0;
                for (uint64_t e : cur) {
                    const uint64_t avail = e & ~used;
                    if (std::popcount(avail) < 2) continue;
                    const int d = std::popcount(e);
                    for (uint64_t a = avail; a; a &= a - 1) {
                        const uint64_t ba = a & -a;
                        for (uint64_t b = a & (a - 1); b; b &= b - 1) {
                            const uint64_t pair = ba | (b & -b);
                            int score = 0;
                            bool creates_empty = false;
                            for (uint64_t f : cur) {
                                if ((f & pair) == pair) score += (d == 2 ? 16 : 4);
                                else if ((f & ~pair) == 0) { creates_empty = true; break; }
                            }
                            if (!creates_empty && score > best_score) {
                                best_score = score;
                                best_pair = pair;
                            }
                        }
                    }
                    if (d == 2 && best_pair) break;
                }
                if (!best_pair) break;
                used |= best_pair;
                paired_any = true;
                std::vector<uint64_t> next;
                for (uint64_t f : cur) {
                    if ((f & best_pair) == best_pair) continue;
                    const uint64_t rem = f & ~best_pair;
                    if (rem) next.push_back(rem);
                }
                reduce_antichain_u64(next);
                cur.swap(next);
                if (cur.empty()) {
                    ++stats->pairing_prunes;
                    return true;
                }
                int micro_budget = 160;
                if (mb_can_defend_exact(cur, att_turns, att_first, micro_budget)) {
                    ++stats->pairing_prunes;
                    return true;
                }
            }
            (void)paired_any;
        }

        if (allow_gift && edges.size() >= 3 && edges.size() <= 20) {
            uint64_t domain = 0;
            bool eligible = true;
            for (auto edge : edges) {
                domain |= edge;
                eligible &= std::popcount(edge) >= 2;
            }
            if (eligible && std::popcount(domain) <= 18) {
                int budget = 64;
                const auto uncovered = (uint32_t(1) << edges.size()) - 1;
                if (detail::pairing_cover(edges, uncovered, 0, budget)) {
                    ++stats->exact_pairing_prunes;
                    return true;
                }
            }
        }

        // Appendix D-7: Free Gift of a Separator Cell + Disjoint Component Split
        if (allow_gift && edges.size() >= 2) {
            uint64_t active = 0ULL, blocked = 0ULL;
            for (uint64_t e : edges) {
                active |= e;
                if (std::popcount(e) == 1) blocked |= e;
            }
            const uint64_t candidates = active & ~blocked;
            std::array<std::pair<int, int>, 64> degs;
            int n_deg = 0;
            for (uint64_t rem = candidates; rem; rem &= rem - 1) {
                const int b = std::countr_zero(rem);
                int d = 0;
                for (uint64_t e : edges) d += bool(e & (1ULL << b));
                if (d >= 2) degs[n_deg++] = {d, b};
            }
            std::sort(degs.begin(), degs.begin() + n_deg,
                      [](const auto& a, const auto& b) { return a.first > b.first; });
            const int try_g = std::min(n_deg, 3);
            for (int i = 0; i < try_g; ++i) {
                const uint64_t gbit = 1ULL << degs[i].second;
                std::vector<uint64_t> stripped;
                bool empty_hit = false;
                for (uint64_t e : edges) {
                    const uint64_t s = e & ~gbit;
                    if (!s) { empty_hit = true; break; }
                    stripped.push_back(s);
                }
                if (empty_hit) continue;
                reduce_antichain_u64(stripped);
                const auto parts = split_components_u64(stripped);
                if (parts.size() < 2) continue;
                bool all_ok = true;
                for (const auto& part : parts) {
                    if (!certify_mb_component(part, att_turns, /*att_first=*/true, /*allow_gift=*/false)) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) {
                    ++stats->cut_gift_prunes;
                    return true;
                }
            }
        }
        return false;
    }

    bool cell_has_live_window(int p, int m) const {
        for (const auto& link : links(m)) {
            if (!windows[link.window].stones[1 - p]) return true;
        }
        return false;
    }

    // A live window contributes at least 1 (completed attacker windows
    // are handled before calling). Existing 2/3/4-stone counters give
    // tighter bounds: E = live + n1 + 3*n2 + 7*n3 + 15*n4.
    // Return the exact E below cap and cap otherwise. No per-move writes.
    uint32_t capped_live_potential(int p, uint32_t cap, uint32_t lower,
                                   uint32_t unknown_ones) const {
        if (lower >= cap) return cap;
        if (!unknown_ones) return lower;
        const int d = 1 - p;
        uint32_t value = lower;
        for (const auto& w : windows.state) {
            value += w.stones[p] == 1 && !w.stones[d];
            if (value >= cap) return cap;
        }
        return value;
    }

    bool es_window_disproof(int p, bool attack_turn) const;

    // 定理（地平线无关配对防守）：若进攻方全部未阻挡 5-窗能被一组两两不相交的空位对覆盖，
    // 则无论地平线多长、无论先手是谁，防守方均有必不败配对策略（严格精确否证）。
    bool def_double_three_disproof(int attacker) {
        const int defender = 1 - attacker;
        if (!moves[attacker][2].empty() || !moves[attacker][1].empty() || moves[defender][0].empty())
            return false;
        auto threes = fast_three_candidates(defender);
        threes.remove(moves[defender][1]);
        for (int m; (m = threes.pop()) >= 0;) {
            bool has_fork = false;
            Moves common_cut;
            for_new_forks(defender, m, [&](int follow, int, uint32_t ends) {
                Moves cut;
                cut.set(follow);
                if (std::popcount(ends) == 2) {
                    for (; ends; ends &= ends - 1)
                        cut.set(follow + endpoint_offsets[std::countr_zero(ends)]);
                }
                if (has_fork) common_cut.intersect(cut);
                else { has_fork = true; common_cut = cut; }
            });
            if (has_fork && common_cut.empty()) {
                ++stats->def_double_three_prunes;
                return true;
            }
        }
        return false;
    }

    struct ComponentEsResult {
        bool no_win = false;
        bool has_losing_gains = false;
        Moves losing_gains;
    };

    ComponentEsResult component_es_horizon_free(int attacker, bool attack_turn);

    bool horizon_free_pairing_disproof(int attacker, bool attack_turn);

    // 范式二：有限地平线 (t = 3, 4) 连通分量 Erdős-Selfridge 势能分解与精确 OR 选点压缩
    struct ComponentPotResult {
        bool no_win = false;
        bool filter_gains = false;
        Moves live_gains;
    };

    ComponentPotResult component_potential_analysis(int p, int remaining, bool attack_turn);

    bool certify_no_win(int p, int remaining, bool attack_turn, bool structural = false) {
        if (potential_no_win(p, remaining, attack_turn)) return true;
        if (!structural || Clock::now() >= deadline) return false;
        const int att_turns = attack_turn ? (remaining + 1) / 2 : remaining / 2;
        if (att_turns <= 1 || att_turns > 4) return false;
        if (att_turns == 2) {
            const auto& singles = moves[p][2];
            if (attack_turn) return singles.empty() && double_fours[p].empty();
            if (singles.multiple()) return false;
            const auto threat = forks(p, double_fours[p]);
            if (threat.first_fork < 0) return true;
            return singles.empty() ? !threat.proof_responses.empty()
                : threat.proof_responses.has(singles.first());
        }
        if (att_turns == 3) {
            const int verdict = three_goal_verdict(p, attack_turn);
            if (verdict != UnqueriedThreeCut) {
                const bool hold = attack_turn ? verdict == 0 : verdict != NoThreeCut;
                if (hold) ++stats->rank_three_prunes;
                return hold;
            }
        }
        const int reachable_est = att_turns <= 3 ? eligible_windows(p, 3 - att_turns) : 0;
        if (att_turns <= 3 && reachable_est > 48) return false;
        if (att_turns == 4 && legal.count() > 24) return false;

        const auto antichain = reachable_antichain(p, att_turns);
        if (antichain.empty()) {
            ++stats->potential_prunes;
            return true;
        }
        if (antichain.size() > 48) return false;

        // Appendix D-5: Partition attacker reachable windows into disjoint connected components.
        std::vector<std::vector<int>> comps;
        std::vector<uint8_t> vis(antichain.size(), 0);
        for (size_t i = 0; i < antichain.size(); ++i) {
            if (vis[i]) continue;
            vis[i] = 1;
            std::vector<int> comp{int(i)};
            Moves mask = antichain[i];
            bool grew = true;
            while (grew) {
                grew = false;
                for (size_t j = 0; j < antichain.size(); ++j) {
                    if (!vis[j] && antichain[j].intersects(mask)) {
                        vis[j] = 1;
                        mask.add(antichain[j]);
                        comp.push_back(int(j));
                        grew = true;
                    }
                }
            }
            comps.push_back(std::move(comp));
        }

        auto to_u64 = [&](const std::vector<int>& idxs, std::vector<uint64_t>& out) -> bool {
            Moves dom;
            for (int id : idxs) dom.add(antichain[id]);
            if (dom.count() > 64) return false;
            std::array<int8_t, MaxCells> cell_to_bit;
            cell_to_bit.fill(-1);
            int b = 0;
            for (int m; (m = dom.pop()) >= 0;) cell_to_bit[m] = int8_t(b++);
            out.clear();
            out.reserve(idxs.size());
            for (int id : idxs) {
                uint64_t mask = 0ULL;
                auto copy = antichain[id];
                for (int m; (m = copy.pop()) >= 0;) mask |= 1ULL << cell_to_bit[m];
                out.push_back(mask);
            }
            return true;
        };

        if (comps.size() == 1) {
            std::vector<uint64_t> bits;
            return to_u64(comps[0], bits) && certify_mb_component(bits, att_turns, attack_turn, true);
        }

        int failed_idx = -1;
        int failed_count = 0;
        for (size_t ci = 0; ci < comps.size(); ++ci) {
            std::vector<uint64_t> bits;
            const bool ok = to_u64(comps[ci], bits) &&
                            certify_mb_component(bits, att_turns, /*att_first=*/true, true);
            if (!ok) {
                failed_idx = int(ci);
                if (++failed_count > (attack_turn ? 0 : 1)) return false;
            }
        }
        if (failed_count == 0) {
            ++stats->component_prunes;
            return true;
        }
        std::vector<uint64_t> bits;
        if (!attack_turn && failed_count == 1 && to_u64(comps[failed_idx], bits) &&
            certify_mb_component(bits, att_turns, /*att_first=*/false, true)) {
            ++stats->component_prunes;
            return true;
        }
        return false;
    }

    // -------------------------------------------------------------------------
    // Appendix D-4: Bilateral Window Incidence Dominance (O(K) linear witness check)
    // -------------------------------------------------------------------------
    struct DominanceCellSig {
        std::array<uint16_t, 20> w0, w1;
        uint8_t n0, n1;
    };
    // A non-recursive prune call borrows this scratch only until it returns.
    // Each search worker owns an Impl; parallel_clone never shares this array.
    std::unique_ptr<DominanceCellSig[]> dominance_scratch;
    Moves bilateral_dominance_prune(Moves candidates, int attacker, int remaining, bool attack_turn);

    template<class Visitor>
    void for_bilateral_goals(int defender, int remaining, Visitor visit) const {
        for (int p : {defender, 1 - defender}) {
            const int turns = (remaining + (p == defender)) / 2;
            for_goal_windows(p, [&](const Window& w) {
                if (5 - w.stones[p] <= turns) visit(w);
            });
            if (turns == 4) {
                // Each such window has one unique owner stone.
                auto stones = occupied[p];
                for (int m; (m = stones.pop()) >= 0;)
                    for (const auto& link : links(m)) {
                        const auto& w = windows[link.window];
                        if (w.stones[p] == 1 && !w.stones[1 - p]) visit(w);
                    }
            }
        }
    }

    struct DefenseDominance {
        Moves kept;
        std::array<int16_t, MaxCells> representative;
    };

    struct DefenseFrame {
        DefenseDominance dominance;
        std::array<uint16_t, MaxCells> response_index;
    };
    SearchFrames<DefenseFrame> defense_frames;

    void maximal_defenses(Moves candidates, int defender, int remaining, DefenseDominance& result) const;

    Moves covered_by_defense(Moves candidates, int defender, int proof_plies, int representative) const {
        candidates.clear(representative);
        for_bilateral_goals(defender, proof_plies, [&](const Window& w) {
            if (std::find(w.cells.begin(), w.cells.end(), representative) != w.cells.end()) return;
            for (unsigned empty = w.empty; empty; empty &= empty - 1)
                candidates.clear(w.cells[std::countr_zero(empty)]);
        });
        return candidates;
    }

    // -------------------------------------------------------------------------
    // Appendix D-8 & D-9: Directed Semantic Disproof Cache + Bilateral Bitmask Small Kernel
    // -------------------------------------------------------------------------
    bool probe_semantic_disproof(int p, int remaining, bool attack_turn, int inert_count,
                                 const Moves& active_dom, const std::vector<Moves>& att_ac,
                                 const std::vector<Moves>& def_ac) {
        if (!has_semantic_cache) return false;
        for (const auto& e : semantic_cache) {
            if (!e.valid || e.attacker != p || e.attack_turn != attack_turn || e.remaining != remaining)
                continue;
            // The physical cell labels are the explicit bijection on the active domain.
            if (active_dom != e.active_domain ||
                std::min(inert_count, remaining) != std::min(e.inert_count, remaining)) continue;
            // Current attacker goals must be NO EASIER than ref (every S_cur has S_ref <= S_cur).
            bool att_harder = true;
            for (const auto& s_cur : att_ac) {
                if (!std::any_of(e.att_antichain.begin(), e.att_antichain.end(),
                                 [&](const Moves& s_ref) { return s_ref.subset_of(s_cur); })) {
                    att_harder = false;
                    break;
                }
            }
            if (!att_harder) continue;
            // Current defender goals must be NO HARDER than ref (every T_ref has T_cur <= T_ref).
            bool def_easier = true;
            for (const auto& t_ref : e.def_antichain) {
                if (!std::any_of(def_ac.begin(), def_ac.end(),
                                 [&](const Moves& t_cur) { return t_cur.subset_of(t_ref); })) {
                    def_easier = false;
                    break;
                }
            }
            if (def_easier) {
                ++stats->semantic_cache_hits;
                return true;
            }
        }
        return false;
    }

    void store_semantic_disproof(int p, int remaining, bool attack_turn, int inert_count,
                                 const Moves& active_dom, std::vector<Moves> att_ac,
                                 std::vector<Moves> def_ac) {
        if (att_ac.size() > 32 || def_ac.size() > 32) return;
        semantic_cache[semantic_next++ % SemanticCacheSize] = {
            p, remaining, inert_count, attack_turn, true, active_dom, std::move(att_ac), std::move(def_ac)
        };
        has_semantic_cache = true;
    }

    SmallKernelOutcome solve_small_kernel(int p, int remaining, bool attack_turn);

    Moves bounded_gains(int p, int plies) const {
        // Called after checking immediate wins. With two turns only a
        // double four can survive the intervening reply.
        const int turns = (plies + 1) / 2;
        if (turns == 2) return double_fours[p];
        if (turns != 3) return legal;

        const int ready = eligible_windows(p, 1);
        if (!ready) {
            // Appendix D-2: With only 3-gap windows reachable, a first move
            // covering k < 4 windows leaves defender-first potential k/4 < 1.
            Moves gains;
            auto frontier = moves[p][0];
            for (int m; (m = frontier.pop()) >= 0;) {
                if (counts[p][0][m] >= 4) gains.set(m);
                else ++stats->three_gap_count_prunes;
            }
            return gains;
        }
        const auto shared = common_window_cuts(p, 1, ready);
        if (shared.empty()) return legal;
        // A move outside the frontier must remove every existing shared
        // cut. One stone can do that only when there is a unique such cell.
        auto gains = moves[p][0];
        if (!shared.multiple()) gains.add(shared);
        return gains;
    }

    Moves distinct_quiet_gains(Moves quiet, int p, int plies) {
        if (plies < 5 || plies > 6) return quiet;
        // Full search's quiet set already excludes every attainable
        // attacker window. Outside the defender's corresponding set too,
        // swapping any two cells preserves all win/draw outcomes within the horizon.
        const auto& threat = moves[1 - p];
        auto interchangeable = quiet;
        interchangeable.remove(threat[2]);
        interchangeable.remove(threat[1]);
        if (plies == 6) interchangeable.remove(threat[0]);
        if (interchangeable.multiple()) {
            interchangeable.clear(interchangeable.first());
            stats->quiet_orbit_prunes += interchangeable.count();
            quiet.remove(interchangeable);
        }
        return quiet;
    }

    Moves defensive_gains(int attacker, bool incremental = false, Moves* single = nullptr) {
        const int opponent = 1 - attacker;
        const auto threat = forks(opponent, moves[opponent][1]);
        if (threat.first_fork >= 0) return threat.proof_responses;
#ifdef AUDIT_THREAT_DELTA
        if (incremental && delta_full_play) verify_delta_classes();
#endif
        const auto classes = incremental && delta_full_play ? classify_delta(opponent) : classify(opponent);
        auto replies = classes.four_blocks;
        if (!classes.multi_three.empty()) replies.add(classes.three_blocks);
        else if (single && !classes.single_three.empty()) *single = classes.three_blocks;
        return replies;
    }

    static int after_defense(int budget) {
        return budget == UnlimitedDefense ? budget : budget - 1;
    }

    int transform_move(int move, int frame) const {
        int row = move / size, col = move % size;
        if (frame & 1) std::swap(row, col);
        if (frame & 2) row = size - 1 - row;
        if (frame & 4) col = size - 1 - col;
        return row * size + col;
    }

    Moves distinct_attacks(Moves candidates) const {
        if (candidates.count() < 2) return candidates;
        Moves representatives = candidates;
        for (int frame = 1; frame < 8; ++frame) {
            bool invariant = true;
            for (const auto& stones : occupied) {
                auto remaining = stones;
                for (int m; (m = remaining.pop()) >= 0;) {
                    if (stones.has(transform_move(m, frame))) continue;
                    invariant = false;
                    break;
                }
                if (!invariant) break;
            }
            if (!invariant) continue;
            auto options = representatives;
            for (int m; (m = options.pop()) >= 0;) {
                const int other = transform_move(m, frame);
                if (other < m && candidates.has(other)) representatives.clear(m);
            }
        }
        return representatives;
    }

    static Proof make_proof(int m, int depth, const char* tag) {
        auto proof = std::make_shared<ProofNode>();
        proof->my_move = m;
        proof->depth = depth;
        proof->tag = tag;
        return proof;
    }

    static Proof combine(int m, Defense&& defense) {
        auto proof = make_proof(m, 1 + defense.plies, "forcing_move");
        proof->responses = std::move(defense.replies);
        proof->aliases = std::move(defense.aliases);
        proof->default_killer_move = defense.skipped_move;
        if (defense.skipped_reply >= 0) {
            proof->responses.emplace_back(defense.skipped_reply, make_proof(defense.skipped_move, 1, "five"));
        }
        for (const auto& [reply, child] : proof->responses) {
            proof->subtree_nodes = std::min(MaxStoredProofNodes + 1,
                                            proof->subtree_nodes + child->subtree_nodes);
        }
        return proof;
    }

    // Appendix D-3: Strictly validated VCF support extraction (including defender
    // 3-stone counter-threat support at every defense turn along the forced chain).
    bool extract_vcf_support(const Proof& proof, int attacker, Moves& support) {
        if (!proof || proof->my_move < 0 || !legal.has(proof->my_move)) return false;
        const int defender = 1 - attacker;
        if (!moves[defender][2].empty()) return false;
        const int move = proof->my_move;
        support.set(move);
        support.add(window_footprints[move]);
        support.add(moves[defender][1]);
        support.add(moves[defender][2]);
        if (moves[attacker][2].has(move)) return proof->depth == 1;
        if (proof->depth <= 1 || !moves[attacker][1].has(move)) return false;
        ScopedMove play(*this, move, attacker);
        support.add(moves[defender][1]);
        support.add(moves[defender][2]);
        const auto fives = moves[attacker][2];
        if (fives.empty()) return false;
        support.add(fives);
        if (fives.multiple()) return true;
        const int forced = fives.first();
        support.add(window_footprints[forced]);
        for (const auto& [reply, child] : proof->responses) {
            if (reply != forced) continue;
            ScopedMove block(*this, reply, defender);
            return extract_vcf_support(child, attacker, support);
        }
        return false;
    }

    bool verified_vcf_replies(const Proof& proof, int attacker, int remaining, Moves& replies) {
        if (!extract_vcf_support(proof, attacker, replies)) return false;
        replies.intersect(legal);
        auto omitted = legal;
        omitted.remove(replies);
        if (omitted.empty()) return true;
        const int defender = 1 - attacker;
        ScopedMove play(*this, omitted.first(), defender);
        const auto path = principal(proof);
        return bool(replay_lemma(attacker, remaining - 1, path));
    }

    // A promising reply order for a VCT proof. Its compact tree may omit
    // legal replies, so the footprint alone does not certify their safety.
    void vct_footprint(const Proof& proof, int attacker, Moves& support) {
        const int defender = 1 - attacker;
        const int move = proof->my_move;
        if (move < 0 || !legal.has(move)) return;
        support.set(move);
        support.add(window_footprints[move]);
        support.add(moves[defender][0]);
        support.add(moves[defender][1]);
        support.add(moves[defender][2]);
        if (proof->depth == 1) return;
        ScopedMove play(*this, move, attacker);
        support.add(moves[defender][0]);
        support.add(moves[defender][1]);
        support.add(moves[defender][2]);
        support.add(moves[attacker][2]);
        for (const auto& [reply, child] : proof->responses) {
            if (reply < 0 || !legal.has(reply)) continue;
            support.set(reply);
            support.add(window_footprints[reply]);
            ScopedMove block(*this, reply, defender);
            vct_footprint(child, attacker, support);
        }
    }

    int first_tactical_reply(Moves replies, int defender) const {
        auto relevant = moves[defender][1];
        relevant.add(moves[defender][0]);
        relevant.add(moves[1 - defender][1]);
        relevant.add(moves[1 - defender][0]);
        relevant.intersect(replies);
        int best = -1, best_score = 0;
        for (int m; (m = relevant.pop()) >= 0;) {
            const int own = 8 * counts[defender][1][m] + counts[defender][0][m];
            const int enemy = 8 * counts[1 - defender][1][m] + counts[1 - defender][0][m];
            const int score = 3 * own + 2 * enemy;
            if (score > best_score) {
                best = m;
                best_score = score;
            }
        }
        return best;
    }

    std::vector<int> ordered(Moves candidates, int player, bool defending) const {
        auto result = candidates.list();
        if (result.size() > 1) {
            constexpr int MoveStride = std::bit_ceil(unsigned(MaxCells));
            for (auto& m : result) {
                const int own = 8 * counts[player][1][m] + counts[player][0][m];
                const int enemy = 8 * counts[1 - player][1][m] + counts[1 - player][0][m];
                int prox = 0;
                if (!own && !enemy) {
                    const int r = m / size, c = m % size;
                    for (int nr = std::max(0, r - 2); nr <= std::min(size - 1, r + 2) && prox < 6; ++nr)
                        for (int nc = std::max(0, c - 2); nc <= std::min(size - 1, c + 2) && prox < 6; ++nc)
                            prox += grid[nr * size + nc] != 0;
                }
                m -= MoveStride * (4 * (3 * own + (defending ? 2 * enemy : enemy)) + prox);
            }
            std::sort(result.begin(), result.end());
            for (auto& m : result) m &= MoveStride - 1;
        }
        return result;
    }

    struct OrderEntry {
        uint64_t key=0;
        std::array<Moves,2> board;
        Moves query;
        uint8_t tag=255,count=0;
        std::array<uint16_t,32> order;
    };
    mutable std::vector<OrderEntry> dfpn_order_cache;
    DfpnChildren<int> dfpn_ordered(Moves candidates, int player, bool defending) const {
        OrderEntry* slot=nullptr;
        const auto query=candidates;
        const uint8_t tag=uint8_t(player+2*defending);
        if(delta_full_play && !defending && candidates.multiple()) {
            ++stats->or_cand_cache_lookups;
            if(dfpn_order_cache.empty())dfpn_order_cache.resize(128);
            const uint64_t key=hash ^ mix(uint64_t(candidates.first()+1)*8+tag);
            auto& entry=dfpn_order_cache[key&127];
            if(entry.key==key && entry.tag==tag && entry.board==occupied && entry.query==query) {
                ++stats->or_cand_cache_hits;
                DfpnChildren<int> hit;
                for(unsigned i=0;i<entry.count;++i)hit.push_back(entry.order[i]);
                return hit;
            }
            slot=&entry;
            slot->key=key;
        }
        DfpnChildren<int> result;
        for (int m; (m=candidates.pop())>=0;) result.push_back(m);
        if (result.size() > 1) {
            constexpr int MoveStride = std::bit_ceil(unsigned(MaxCells));
            for (auto& m : result) {
                const int own = 8 * counts[player][1][m] + counts[player][0][m];
                const int enemy = 8 * counts[1 - player][1][m] + counts[1 - player][0][m];
                int prox = 0;
                if (!own && !enemy) {
                    // Horizontal bitboards give the exact clipped 5x5 occupancy.
                    const int r = cell_line[m][0], c = cell_pos[m][0];
                    const unsigned lo = unsigned(std::max(0,c-2));
                    const unsigned hi = unsigned(std::min(size,c+3));
                    const unsigned mask = ((1u<<hi)-1) ^ ((1u<<lo)-1);
                    for(int nr=std::max(0,r-2);nr<std::min(size,r+3)&&prox<6;++nr)
                        prox += std::popcount((line_bits[0][0][nr] | line_bits[1][0][nr]) & mask);
                    prox=std::min(6,prox);
                }
                m -= MoveStride * (4 * (3 * own + (defending ? 2 * enemy : enemy)) + prox);
            }
            std::sort(result.begin(), result.end());
            for (auto& m : result) m &= MoveStride - 1;
        }
        if(slot) {
            slot->tag=255;
            if(result.size()<=slot->order.size()) {
                slot->board=occupied; slot->query=query; slot->tag=tag;
                slot->count=uint8_t(result.size());
                std::copy(result.begin(),result.end(),slot->order.begin());
            }
        }
        return result;
    }

    template <class Visit>
    void for_new_forks(int p, int m, Visit visit) const {
        std::array<uint32_t, 32> created{};
        uint32_t followups = 0;
        // Only two-stone windows containing m can add an endpoint. Collect
        // both directions of each new (followup, endpoint) pair in one pass.
        const auto add=[&](const Link& link,const Window& w) {
            const unsigned empty = w.empty ^ link.bit;
            const int gain = std::countr_zero(unsigned(link.bit));
            const int a = std::countr_zero(empty);
            const int b = std::countr_zero(empty & (empty - 1));
            const int a_slot = endpoint_slot(w.direction, a - gain);
            const int b_slot = endpoint_slot(w.direction, b - gain);
            const int pair_slot = endpoint_slot(w.direction, b - a);
            followups |= (uint32_t(1) << a_slot) | (uint32_t(1) << b_slot);
            created[a_slot] |= uint32_t(1) << pair_slot;
            created[b_slot] |= uint32_t(1) << (pair_slot ^ 7);
        };
        if(active_two_valid){
            const auto first=link_offsets[m];
            for(auto bits=active_two[p][m];bits;bits&=bits-1){
                const auto link=linked_windows[first+std::countr_zero(bits)];
                add(link,windows[link.window]);
            }
        }else for(const auto& link:links(m)){
            const auto& w=windows[link.window];
            if(w.stones[p]==2 && !w.stones[1-p])add(link,w);
        }
        for (; followups; followups &= followups - 1) {
            const int slot = std::countr_zero(followups);
            const int follow = m + endpoint_offsets[slot];
            const auto prior = endpoint_bits[p][follow] & ~(uint32_t(1) << (slot ^ 7));
            const auto ends = prior | created[slot];
            if ((created[slot] & ~prior) && multiple_endpoints(ends))
                visit(follow, slot / 8, ends);
        }
    }

    int three_fork_count(int p, int m) const {
        int witnesses = 0;
        for_new_forks(p, m, [&](int, int, uint32_t) { ++witnesses; });
        return witnesses;
    }

    void dirty_endpoint_users(int p, int follow, Moves& dirty) const {
        // Only surviving two-stone windows can currently read this
        // followup. Removed windows already dirtied their three empty
        // gains in toggle_two(), so the old edges need not be retained.
        const auto start=link_offsets[follow];
        for(auto bits=active_two[p][follow];bits;bits&=bits-1){
            const auto link=linked_windows[start+std::countr_zero(bits)];
            const auto& w=windows[link.window];
            for(unsigned rest=w.empty^link.bit;rest;rest&=rest-1)
                dirty.set(w.cells[std::countr_zero(rest)]);
        }
    }

    int three_fork_count_delta(int p,int m) {
        if(!delta_full_play)return three_fork_count(p,m);
        auto& tc=three_delta[p];
        if(tc.fork_counts.empty())tc.fork_counts.resize(cells,UINT8_MAX);
        for(int f;(f=tc.follow_count.pop())>=0;)dirty_endpoint_users(p,f,tc.dirty_counts);
        auto& count=tc.fork_counts[m];
        if(count==UINT8_MAX || tc.dirty_counts.has(m)){
            count=uint8_t(three_fork_count(p,m));
            tc.dirty_counts.clear(m);
        }
#ifdef AUDIT_THREAT_DELTA
        if(count!=three_fork_count(p,m))throw std::runtime_error("incremental fork count differs");
#endif
        return count;
    }

    // -------------------------------------------------------------------------
    // VCF & Exact Full Search (with recursive VcfLemma + Local VCF Disproofs)
    // -------------------------------------------------------------------------

    // Certify a known sibling strategy with the parent reply removed.
    // The proof survives ONE additional defender stone outside support.
    // No new attack is searched, and no result is cached as a disproof.
    Proof certify_sibling_zone(const Proof& source, int attacker, int horizon,
                               Moves& support, unsigned& quota, Clock::time_point cutoff);

    std::optional<SupportPlan> support_plan(int attacker, int remaining, AttackMode mode);

    bool publish_support_plan(int attacker, int remaining, AttackMode mode, const Moves& replies, const Proof& proof) {
        const uint8_t tag = uint8_t(2*static_cast<int>(mode)+attacker);
        const uint64_t key = hash ^ mix(0x70f12u+tag);
        auto write = [&](SupportPlans& plans, size_t capacity) {
            // Retain all plans used by the search until extraction. Full
            // capacity disables new reductions; it cannot invalidate old ones.
            const auto [begin,end] = plans.equal_range(key);
            for (auto it=begin;it!=end;++it) {
                const auto& p=it->second;
                if (p.meta==tag && p.board==occupied) return false;
            }
            if (plans.size()>=capacity) return false;
            plans.emplace(key,SupportPlan{occupied,replies,proof,remaining,tag});
            return true;
        };
        if (!ledger) return write(support_plans,512);
        auto& shard=ledger->shards[(key>>17)&63];
        std::lock_guard lock(shard.lock);
        return write(shard.plans,32);
    }

    Proof certified_vct_zone(const Proof& candidate, int attacker, int remaining, Moves& replies) {
        if (!candidate || candidate->depth >= remaining || remaining < 2 || Clock::now() >= deadline) return {};
        unsigned quota = 128;
        Moves support;
        const auto cutoff = std::min(deadline,Clock::now()+std::chrono::microseconds(100));
        auto proof = certify_sibling_zone(candidate,attacker,remaining-1,support,quota,cutoff);
        if (!proof) return {};
        support.intersect(legal);
        auto dead_sensitive = support;
        dead_sensitive.intersect(dead_cells);
        if (support == legal || !dead_sensitive.empty()) return {};
        replies = support;
        return proof;
    }

    std::optional<SupportPlan> try_support_plan(int attacker, int remaining, AttackMode mode) {
        if (remaining < 6 || (moves[attacker][0].empty() && moves[attacker][1].empty())) return std::nullopt;
        if (auto cached = support_plan(attacker,remaining,mode)) return cached;
        // The no-move probe is only a hint. The 256-node slice includes
        // nested attack() calls, and a slice miss says nothing about the game.
        const auto started = Clock::now();
        if (stopped || started >= deadline || stats->total_nodes >= phase_node_limit) return std::nullopt;
        const auto saved_limit=phase_node_limit;
        const auto saved_deadline=deadline;
        const int saved_cap=root_cap;
        const uint64_t before=stats->total_nodes;
        uint64_t slice=256;
        if (mode == AttackMode::Full) {
            if (full_probe_time <= std::chrono::microseconds(8) || !full_probe_nodes) return std::nullopt;
            // 不混入 remaining：同一盘面在不同地平线无需重复试探
            const auto stamp=(hash ^ mix(uint64_t(attacker) + 0x9e3779b9ULL)) | 1;
            auto& tried=full_probe_tried[(stamp>>1)&255];
            if (tried==stamp) return std::nullopt;
            tried=stamp;
            slice=std::min(slice, full_probe_nodes);
            deadline=std::min(saved_deadline, started+std::min(full_probe_time,
                Clock::duration(std::chrono::microseconds(72))));
        }
        ++stats->support_probe_calls;
        phase_node_limit=std::min(saved_limit,before+slice);
        Proof hint;
        bool vct=false;
        if (!moves[attacker][1].empty()) {
            root_cap=remaining-1;
            hint=attack(attacker,root_cap,AttackMode::Vcf,true);
        }
        if (!hint && !stopped && Clock::now()<deadline && !fast_three_candidates(attacker).empty()) {
            vct=true;
            root_cap=remaining-1;
            hint=attack(attacker,root_cap,AttackMode::Vct);
        }
        root_cap=saved_cap;
        phase_node_limit=saved_limit;
        deadline=saved_deadline;
        stopped=Clock::now()>=deadline || stats->total_nodes>=saved_limit ||
            (parallel_dfpn && parallel_dfpn->finished.load(std::memory_order_relaxed));
        Moves replies;
        auto proof = stopped ? Proof{} : certified_vct_zone(hint,attacker,remaining,replies);
        const auto cost = Clock::now() - started;
        stats->support_probe_nodes += stats->total_nodes - before;
        stats->support_probe_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(cost).count());
        if (mode == AttackMode::Full) {
            full_probe_time-=std::min(full_probe_time,cost);
            full_probe_nodes-=std::min(full_probe_nodes,stats->total_nodes-before);
        }
        if (proof && publish_support_plan(attacker,remaining,mode,replies,proof)) {
            if (vct) ++stats->vct_transfer_hits;
            else ++stats->vcf_transfer_hits;
            return SupportPlan{occupied,replies,std::move(proof),remaining,0};
        }
        return proof ? support_plan(attacker,remaining,mode) : std::nullopt;
    }

    template <class Prove>
    std::optional<Defense> defend_with(int attacker, int remaining, AttackMode mode, Prove prove,
                                       Moves* trace_touched = nullptr, bool was_defense = false,
                                       bool more_defenses = false,
                                       bool certificate_only = false) {
        const int defender = 1 - attacker;
        if (remaining < 2 || !tick(root_cap - remaining) || legal.first() < 0) return std::nullopt;
        if (moves[defender][2].first() >= 0) {
            if (trace_touched) trace_touched->add(moves[defender][2]);
            return std::nullopt;
        }
        Defense proof;
        Moves replies;
        const auto& wins = moves[attacker][2];
        const int first = wins.first();
        Proof latent;
        Proof vct_hint, support_proof;
        Moves priority;
        if (first >= 0) {
            proof.plies = 2;
            if (!wins.multiple()) {
                if (trace_touched) trace_touched->set(first);
                {
                    ScopedMove block(*this, first, defender);
                    auto child = prove(first);
                    if (!child) return std::nullopt;
                    proof.plies = 1 + child->depth;
                    proof.replies.emplace_back(first, std::move(child));
                }
                replies.set(first);
                auto omitted=legal;
                omitted.remove(replies);
                proof.skipped_reply=omitted.first();
                stats->skipped_defenses+=omitted.count();
                if (proof.skipped_reply>=0) proof.skipped_move=first;
            } else {
                auto w=wins;
                const int a=w.pop(), b=w.pop();
                proof.replies.emplace_back(a,make_proof(b,1,"five"));
                proof.replies.emplace_back(b,make_proof(a,1,"five"));
                proof.skipped_move=a;
                stats->skipped_defenses+=legal.count()-2;
            }
            return proof;
        } else {
            if (mode == AttackMode::Vcf || remaining < 4) return std::nullopt;
            if (!trace_touched && !double_fours[defender].empty()) {
                ++stats->def_double_four_prunes;
                return std::nullopt;
            }
            if (!trace_touched && def_double_three_disproof(attacker)) return std::nullopt;
            if (!trace_touched && certify_no_win(attacker, remaining, /*attack_turn=*/false, mode == AttackMode::Full && !certificate_only))
                return std::nullopt;
            if (mode == AttackMode::Full && !trace_touched && !certificate_only &&
                (horizon_free_pairing_disproof(attacker, false) ||
                 component_potential_analysis(attacker, remaining, false).no_win))
                return std::nullopt;
            if (has_window_refutation(attacker, remaining)) {
                ++stats->window_cut_prunes;
                return std::nullopt;
            }
            auto threat = forks(attacker, moves[attacker][1]);
            if (threat.first_fork >= 0) {
                replies = threat.proof_responses;
                replies.add(moves[defender][1]);
                proof.plies = 4;
            } else if (const auto plan = mode == AttackMode::Full || mode == AttackMode::Hidden
                          ? support_plan(attacker,remaining,mode) : std::nullopt) {
                replies = plan->replies;
                support_proof = plan->proof;
                proof.plies = 1 + support_proof->depth;
            } else {
                bool latent_is_vct = false;
                if (!certificate_only && (mode == AttackMode::Hidden || was_defense) && remaining >= 6 && moves[attacker][1].first() >= 0) {
                    latent = attack(attacker, remaining - 1, AttackMode::Vcf, true);
                }
                if (!certificate_only && !latent && remaining >= 6 && (was_defense ||
                    (mode == AttackMode::Hidden && (!moves[attacker][1].empty() || !fast_three_candidates(attacker).empty())))) {
                    const int vct_lim = remaining - 1;
                    latent = attack(attacker, vct_lim, AttackMode::Vct, true);
                    latent_is_vct = bool(latent);
                }
                if (latent) {
                    if (latent_is_vct && (support_proof = certified_vct_zone(latent, attacker, remaining, replies))) {
                        proof.plies = 1 + support_proof->depth;
                        latent.reset();
                        ++stats->vct_transfer_hits;
                    } else if (latent_is_vct) {
                        vct_footprint(latent, attacker, priority);
                        priority.intersect(legal);
                        replies = legal;
                        vct_hint = std::move(latent);
                    } else if (verified_vcf_replies(latent, attacker, remaining, replies)) {
                        replies.intersect(legal);
                        proof.plies = 1 + latent->depth;
                        ++stats->vcf_transfer_hits;
                    } else {
                        // Certificate shape mismatch: fall back safely to full enumeration.
                        latent.reset();
                        if (mode == AttackMode::Full || more_defenses) replies = legal;
                        else return std::nullopt;
                    }
                } else if (mode == AttackMode::Full || more_defenses) {
                    if (remaining <= 4) return std::nullopt;
                    if (mode != AttackMode::Full && !trace_touched &&
                        rank_three_refutation(attacker, remaining)) return std::nullopt;
                    replies = legal;
                } else {
                    return std::nullopt;
                }
            }
        }
        auto prove_reply = [&](int reply) -> Proof {
            if (trace_touched) trace_touched->set(reply);
            ScopedMove block(*this, reply, defender);
            auto child = vct_hint ? replay_vct(vct_hint, attacker, remaining - 1) : Proof{};
            return child ? std::move(child) : prove(reply);
        };

        // Try a cheap tactical refutation before constructing the full
        // antichain. Losing attacks often stop at this first reply.
        const bool broad = mode == AttackMode::Full && !trace_touched && replies.count() >= 8;
        auto dead_aliases = dead_cells;
        if (mode != AttackMode::Full || trace_touched || !(replies == legal)) dead_aliases = {};
        const int dead_rep = dead_aliases.pop();
        auto representative_replies = replies;
        representative_replies.remove(dead_aliases);
        const int first_reply = broad && priority.empty() ? first_tactical_reply(representative_replies, defender) : -1;
        Proof first_proof;
        if (first_reply >= 0) {
            first_proof = prove_reply(first_reply);
            if (!first_proof) return std::nullopt;
        }

        // Every goal containing the omitted move also contains its
        // representative. After swapping the two cells, the resulting
        // defender branch can only be easier for the attacker.
        auto frame = defense_frames.borrow();
        auto& dominance = frame.frame.dominance;
        dominance.kept = {};
        Moves kept = representative_replies, aliases = dead_aliases;
        if (!dead_aliases.empty()) {
            const auto count = dead_aliases.count();
            stats->dead_cell_prunes += count;
            for (int m;(m=dead_aliases.pop())>=0;) dominance.representative[m] = int16_t(dead_rep);
        } else if (broad && remaining <= 8) {
            maximal_defenses(replies, defender, remaining, dominance);
            kept = dominance.kept;
            aliases = replies;
            aliases.remove(kept);
        } else if (first_proof && first_proof->depth < 8) {
            // The existing proof gives a shorter exact horizon even when
            // the parent search still allows many more moves.
            aliases = covered_by_defense(replies, defender, 1 + first_proof->depth, first_reply);
            stats->short_proof_defenses += aliases.count();
            kept.remove(aliases);
            auto covered = aliases;
            for (int m; (m = covered.pop()) >= 0;) dominance.representative[m] = int16_t(first_reply);
        }
        if (broad) stats->dominated_defenses += aliases.count();
        auto reply_order = ordered(kept, defender, true);
        if (!priority.empty())
            std::stable_partition(reply_order.begin(), reply_order.end(), [&](int m) { return priority.has(m); });
        Proof shared;
        Moves transferable;
        bool zone_attempted = false;
        size_t left = reply_order.size();
        for (int reply : reply_order) {
            --left;
            auto child = transferable.has(reply) ? shared :
                         reply == first_reply ? std::move(first_proof) : prove_reply(reply);
            if (!child) return std::nullopt;
            if (certificate_only && left >= 3 && !zone_attempted &&
                child->depth >= 5 && child->depth <= 11) {
                zone_attempted = true;
                const auto now = Clock::now();
                if (now + std::chrono::microseconds(150) < deadline) {
                    Moves support;
                    unsigned quota = 16;
                    // We are on the parent position: the explored reply
                    // is no longer present. Changed branches are assigned
                    // this *new* certificate, not the old sibling object.
                    auto candidate = certify_sibling_zone(child, attacker, child->depth, support, quota,
                                                           now + std::chrono::microseconds(40));
                    if (candidate) {
                        transferable = kept;
                        transferable.remove(support);
                        unsigned hits=0;
                        for (auto it=reply_order.end()-left; it!=reply_order.end(); ++it)
                            hits+=transferable.has(*it);
                        if (hits>=2) shared=std::move(candidate);
                        else transferable={};
                    }
                }
            }
            proof.plies = std::max(proof.plies, 1 + child->depth);
            proof.replies.emplace_back(reply, std::move(child));
        }

        if (!aliases.empty()) {
            auto& response_index = frame.frame.response_index;
            for (size_t i = 0; i < reply_order.size(); ++i) response_index[reply_order[i]] = uint16_t(i);
            for (int m; (m = aliases.pop()) >= 0;)
                proof.aliases.push_back({uint16_t(m), response_index[dominance.representative[m]]});
        }

        auto omitted = legal;
        omitted.remove(replies);
        proof.skipped_reply = omitted.first();
        stats->skipped_defenses += omitted.count();
        if (support_proof) {
            for (int m;(m=omitted.pop())>=0;) proof.replies.emplace_back(m,support_proof);
            proof.skipped_reply=-1;
        }
        if (latent && proof.skipped_reply >= 0) {
            // verified_vcf_replies proved the same chain for every omitted
            // reply. Keep each actual reply executable, not just the PV exemplar.
            proof.skipped_move = -1;
            for (int m;(m=omitted.pop())>=0;) proof.replies.emplace_back(m,latent);
            proof.skipped_reply = -1;
        }

        if (proof.skipped_reply >= 0) {
            Moves uncovered=omitted;
            proof.skipped_reply=proof.skipped_move=-1;
            for (int rep;(rep=uncovered.pop())>=0;) {
                int gain, a, b;
                {
                    ScopedMove block(*this,rep,defender);
                    gain=forks(attacker,moves[attacker][1]).first_fork;
                    if (gain<0) return std::nullopt;
                    const auto ends=endpoints(attacker,gain);
                    a=ends.first; b=ends.second;
                    if (a<0 || b<0 || a==b) return std::nullopt;
                }
                auto fork=make_proof(gain,3,"local_fork");
                fork->responses.emplace_back(a,make_proof(b,1,"five"));
                fork->responses.emplace_back(b,make_proof(a,1,"five"));
                fork->default_killer_move=a;
                fork->subtree_nodes=3;
                const auto idx=uint16_t(proof.replies.size());
                proof.replies.emplace_back(rep,std::move(fork));
                auto covered=uncovered;
                covered.clear(gain); covered.clear(a); covered.clear(b);
                uncovered.remove(covered);
                for (int x;(x=covered.pop())>=0;) proof.aliases.push_back({uint16_t(x),idx});
            }
        }
        return proof;
    }

    Proof replay_vct(const Proof& cached, int attacker, int remaining) {
        if (!cached || remaining <= 0 || !tick(root_cap - remaining)) return {};
        const int move = cached->my_move;
        if (!legal.has(move)) return {};
        if (moves[attacker][2].has(move)) return make_proof(move, 1, "five");
        if (remaining < 3) return {};
        ScopedMove play(*this, move, attacker);
        auto def = defend_with(attacker, remaining - 1, AttackMode::Vct, [&](int reply) -> Proof {
            for (const auto& [cached_reply, child] : cached->responses)
                if (cached_reply == reply) return replay_vct(child, attacker, remaining - 2);
            return {};
        });
        return def ? combine(move, std::move(*def)) : Proof{};
    }

    Proof replay_lemma(int p, int remaining, std::span<const int> path) {
        if (path.empty() || !tick(root_cap - remaining)) return {};
        const int move = path.front();
        if (!legal.has(move)) return {};
        if (moves[p][2].has(move)) return make_proof(move, 1, "five");
        if (remaining < 3 || !moves[p][1].has(move)) return {};
        ScopedMove play(*this, move, p);
        auto defense = defend_with(p, remaining - 1, AttackMode::Vcf, [&](int reply) -> Proof {
            if (path.size() < 3 || path[1] != reply) return {};
            return replay_lemma(p, remaining - 2, path.subspan(2));
        });
        return defense ? combine(move, std::move(*defense)) : Proof{};
    }

    void remember_lemma(const Proof& proof, int p) {
        if (!proof || proof->depth < 5 || proof->depth > VcfLemmaCapacity) return;
        const auto path = principal(proof);
        if (path.size() != unsigned(proof->depth)) return;
        const int move = path.front();
        int indexed = 0;
        for (const auto& link : links(move)) {
            const auto& w = windows[link.window];
            if (w.stones[p] != 3 || w.stones[1 - p]) continue;
            const int gain = std::countr_zero(unsigned(link.bit));
            const int end = std::countr_zero(unsigned(w.empty ^ link.bit));
            const bool reverse = gain > 2;
            const int frame = WindowFrames[w.direction][0] ^ (reverse ? 6 : 0);
            auto& bucket = lemmas[lemma_bucket(w.direction, gain, end, reverse)];
            VcfLemma entry;
            entry.length = static_cast<uint8_t>(path.size() - 2);
            for (unsigned i = 0; i < entry.length; ++i) {
                const Offset delta{int8_t(path[i] / size - move / size),
                                   int8_t(path[i] % size - move % size)};
                entry.path[i] = orient(delta, frame, true);
            }
            if (std::find(bucket.entries.begin(), bucket.entries.end(), entry) == bucket.entries.end()) {
                bucket.entries[bucket.next++ % LemmaWays] = entry;
                ++stats->local_lemma_learned;
                has_lemmas = true;
            }
            if (++indexed >= 2) return;
        }
    }

    Proof probe_lemma(int p, int remaining, const std::vector<int>& candidates) {
        if (!has_lemmas || remaining < 5 || lemma_attempts_remaining <= 0) return {};
        ++stats->local_lemma_lookups;
        int local_cap = std::min(8, lemma_attempts_remaining);
        for (const int move : candidates) {
            int move_attempts = 0;
            const int row = move / size, col = move % size;
            for (const auto& link : links(move)) {
                const auto& w = windows[link.window];
                if (w.stones[p] != 3 || w.stones[1 - p]) continue;
                const int gain = std::countr_zero(unsigned(link.bit));
                const int end = std::countr_zero(unsigned(w.empty ^ link.bit));
                for (const bool reverse : {false, true}) {
                    const auto& bucket = lemmas[lemma_bucket(w.direction, gain, end, reverse)];
                    for (const auto& lemma : bucket.entries) {
                        if (!lemma.length || lemma.length + 2 > remaining) continue;
                        for (const int base : WindowFrames[w.direction]) {
                            const int frame = base ^ (reverse ? 6 : 0);
                            std::array<int, VcfLemmaCapacity - 2> path;
                            unsigned i = 0;
                            for (; i < lemma.length; ++i) {
                                const auto delta = orient(lemma.path[i], frame);
                                const int r = row + delta.row, c = col + delta.col;
                                if (r < 0 || r >= size || c < 0 || c >= size || !legal.has(r * size + c)) break;
                                path[i] = r * size + c;
                            }
                            if (i != lemma.length) continue;
                            if (auto proof = replay_lemma(p, remaining, {path.data(), lemma.length})) {
                                ++stats->local_lemma_hits;
                                return proof;
                            }
                            ++stats->local_lemma_rejected;
                            --lemma_attempts_remaining;
                            --local_cap;
                            ++move_attempts;
                            if (stopped || local_cap <= 0 || lemma_attempts_remaining <= 0) return {};
                            if (move_attempts >= LemmaWays) break;
                        }
                        if (move_attempts >= LemmaWays) break;
                    }
                    if (move_attempts >= LemmaWays) break;
                }
                if (move_attempts >= LemmaWays) break;
            }
        }
        return {};
    }

    Proof attack(int p, int remaining, AttackMode mode, bool probe_local = false,
                 Moves* parent_touched = nullptr, bool* parent_tt_used = nullptr,
                 bool counter_search = false);

    // -------------------------------------------------------------------------
    // SOTA df-pn+ (1+epsilon + Proof-Cost Heuristic Init + Monotone Disproofs)
    // -------------------------------------------------------------------------
    static uint8_t dfpn_meta(AttackMode mode, bool is_or, int def_budget, bool was_defense) {
        return uint8_t((static_cast<uint8_t>(mode) << 6) | (uint8_t(is_or) << 5) |
                       (uint8_t(was_defense) << 4) | uint8_t(def_budget));
    }

    static uint64_t dfpn_key(uint64_t position, int attacker, uint8_t meta) {
        return position ^ mix(0x55AA0000ULL + (uint64_t(attacker) << 16) +
                              (uint64_t(meta) << 8));
    }

    uint64_t dfpn_child_key(int move, int mover, int attacker, uint8_t meta) const {
        return dfpn_key(hash ^ placement_keys[move][mover], attacker, meta);
    }

    static uint32_t dfpn_check(uint32_t pos, int attacker, uint8_t meta) {
        return pos ^ uint32_t(mix(0x35eb637e8ac3ULL + 256 * attacker + meta));
    }

    void ensure_dfpn_table() {
        if (dfpn_table.empty()) dfpn_table.resize(dfpn_slot_mask + 1);
        if (dfpn_identities.empty()) dfpn_identities.resize((dfpn_slot_mask + 1) * identity_stride());
    }

    size_t identity_stride() const { return 2 * size_t((cells + 63) / 64); }

    bool matches_identity(const uint64_t* bits, int move = -1, int mover = -1) const {
        const auto words = identity_stride() / 2;
        for (int p = 0; p < 2; ++p) {
            for (size_t w = 0; w < words; ++w) {
                auto expected = occupied[p].words[w];
                if (move >= 0 && mover == p && w == size_t(move / 64))
                    expected |= uint64_t(1) << (move % 64);
                if (bits[p * words + w] != expected) return false;
            }
        }
        return true;
    }

    void save_identity(uint64_t* bits) const {
        const auto words = identity_stride() / 2;
        std::copy_n(occupied[0].words.begin(), words, bits);
        std::copy_n(occupied[1].words.begin(), words, bits + words);
    }

    bool dfpn_witness(uint64_t key, uint32_t check, uint8_t meta, int remaining, DfpnEntry& out) const {
        if (ledger) {
            auto& shard = ledger->shards[(key >> 17) & 63];
            std::lock_guard guard(shard.lock);
            const auto it = shard.wins.find(key);
            if (it != shard.wins.end()) {
                const auto& w = it->second;
                if (w.entry.epoch == dfpn_epoch && w.entry.check == check && w.entry.meta == meta &&
                    w.entry.proved_plies <= remaining && w.stones == occupied) {
                    out = w.entry;
                    return true;
                }
            }
        }
        return dfpn_lookup(key, check, meta, remaining, out) && out.pn == 0;
    }

    void dfpn_store(uint64_t key, uint32_t check, uint8_t meta, int remaining, uint32_t pn, uint32_t dn,
                    int best_move, bool hit_cap, bool used_defense = false, int proved_plies = 0,
                    bool exact_disproof = false) {
        // Never cache a win unless its bound fits this search and the storage type.
        if (remaining < 0 || remaining > MaxCells ||
            (pn == 0 && (proved_plies < 1 || proved_plies > remaining))) return;
        // Commit successful OR witnesses separately from recyclable PN/DN entries.
        // Allocation is bounded by the search clock/node cap; read only for replay.
        if (ledger && pn == 0 && best_move >= 0 && (meta & 0x20u)) {
            auto& shard = ledger->shards[(key >> 17) & 63];
            std::lock_guard lock(shard.lock);
            auto [it, fresh] = shard.wins.try_emplace(key);
            auto& w = it->second.entry;
            if (fresh || w.epoch != dfpn_epoch || w.check != check || w.meta != meta ||
                it->second.stones != occupied || w.proved_plies > proved_plies) {
                it->second.stones = occupied;
                w.key = key; w.check = check; w.meta = meta; w.epoch = dfpn_epoch;
                w.best_move = int16_t(best_move); w.pn = 0; w.dn = INF_PN;
                w.proved_plies = uint16_t(proved_plies);
                w.flags = uint8_t(used_defense) << 1;
            }
        }
        std::unique_lock<ParallelDfpn::Stripe> guard;
        if (parallel_dfpn) guard = std::unique_lock<ParallelDfpn::Stripe>(parallel_dfpn->lock(key));
        auto& table = parallel_dfpn ? parallel_dfpn->table : dfpn_table;
        auto& identities = parallel_dfpn ? parallel_dfpn->identities : dfpn_identities;
        const size_t home = (key & dfpn_slot_mask);
        const size_t peer = home ^ 1u;
        const auto same = [&](const DfpnEntry& e) {
            return e.epoch == dfpn_epoch && e.key == key && e.check == check && e.meta == meta;
        };
        // Recycle expired and provisional work first. On equal value, replace
        // the preferred hash lane so both colliding keys keep access to a lane.
        const auto rank = [&](const DfpnEntry& e) {
            constexpr unsigned tier = MaxCells + 1;
            if (e.epoch != dfpn_epoch) return 0u;
            // Horizon is a coverage/order hint, not a measure of spent CPU.
            if (e.pn != 0 && e.dn != 0) return tier + e.horizon;
            if (e.pn == 0) return 5 * tier + (MaxCells - e.proved_plies);
            if (!(e.flags & 4u)) return 2 * tier + e.horizon;
            if (e.flags & 1u) return 3 * tier + e.horizon;
            return 4 * tier;
        };
        const size_t slot = same(table[home]) ? home :
                            same(table[peer]) ? peer :
                            rank(table[home]) <= rank(table[peer]) ? home : peer;
        auto& e = table[slot];
        auto* identity = identities.data() + slot * identity_stride();
        const uint16_t horizon = uint16_t(remaining);
        const uint16_t stored_depth = uint16_t(proved_plies);
        if (same(e) && ((e.pn != 0 && e.dn != 0) || matches_identity(identity))) {
            const uint8_t flags=uint8_t(hit_cap)|(uint8_t(used_defense)<<1)|(uint8_t(exact_disproof)<<2);
            if (e.pn==pn && e.dn==dn && e.flags==flags && e.horizon==horizon &&
                e.best_move==best_move && e.proved_plies==(pn==0?stored_depth:0))
                return;
            // Never overwrite a proven win with a non-win or a longer proof.
            if (e.pn == 0) {
                if (pn != 0 || stored_depth >= e.proved_plies) return;
            } else if (e.dn == 0 && pn != 0 && (e.flags & 4u) != 0) {
                if (!exact_disproof || (hit_cap && (!(e.flags & 1u) || horizon <= e.horizon))) return;
            }
            if (parallel_dfpn && e.dn == 0 && dn != 0 && pn != 0 && horizon == e.horizon) return;
        }
        if (parallel_dfpn) ++stats->dfpn_shared_writes;
        e.key = key;
        e.check = check;
        e.pn = pn;
        e.dn = dn;
        e.best_move = int16_t(best_move);
        e.epoch = dfpn_epoch;
        e.meta = meta;
        e.flags = uint8_t(hit_cap) | (uint8_t(used_defense) << 1) | (uint8_t(exact_disproof) << 2);
        e.horizon = horizon;
        e.proved_plies = pn == 0 ? stored_depth : 0;
        if (pn == 0 || dn == 0) save_identity(identity);
        if (parallel_dfpn) parallel_dfpn->publish(slot, key, pn == 0 || dn == 0, remaining);
    }

    bool dfpn_lookup(uint64_t key, uint32_t check, uint8_t meta, int remaining, DfpnEntry& out, bool hint_checked=false,
                     int move=-1, int mover=-1) const {
        std::unique_lock<ParallelDfpn::Stripe> guard;
        if (parallel_dfpn) {
            if (!hint_checked && !parallel_dfpn->possibly_cached(key, false)) return false;
            ++stats->dfpn_shared_reads;
            guard = std::unique_lock<ParallelDfpn::Stripe>(parallel_dfpn->lock(key));
        }
        const auto& table = parallel_dfpn ? parallel_dfpn->table : dfpn_table;
        size_t slot = (key & dfpn_slot_mask);
        const auto matches = [&](const DfpnEntry& e) {
            return e.epoch == dfpn_epoch && e.key == key && e.check == check && e.meta == meta;
        };
        if (!matches(table[slot])) {
            slot ^= 1u;
            if (!matches(table[slot])) return false;
        }
        const auto& e = table[slot];
        if (e.pn == 0 || e.dn == 0) {
            const auto& recorded = parallel_dfpn ? parallel_dfpn->identities : dfpn_identities;
            if (!matches_identity(recorded.data() + slot * identity_stride(), move, mover))
                return false;
        }
        if (e.pn == 0) {
            if (int(e.proved_plies) > remaining) return false;
        } else if (e.dn == 0 && (e.flags & 4u) != 0) {
            if ((e.flags & 1u) != 0 && int(e.horizon) < remaining) return false;
        } else if (int(e.horizon) != remaining) {
            // Forcing-only move generation can change with the horizon, so
            // a searched disproof is not a cross-horizon certificate.
            return false;
        }
        if (parallel_dfpn) ++stats->dfpn_shared_hits;
        out = e;
        return true;
    }

    // Unary DFPN identity: both aggregates equal the only explicit child
    // (none pending), so both child thresholds are exactly the parent thresholds.
    DfpnResult dfpn_unary(int attacker,int depth,int max_ply,AttackMode mode,
                         uint32_t th_pn,uint32_t th_dn,int def_budget,
                         uint64_t key,uint32_t check,uint8_t meta,int move,bool is_or,int omitted_win_plies,
                         Moves* touched_out);

    // The immutable parent state determines the order. Allocate/sort
    // only when the bucket actually receives its first expansion.
    struct LazyOrder {
        DfpnChildren<int> order;
        size_t cursor = 0;
        int pop(const Impl& b, Moves& remaining, int player, bool defense) {
            if (cursor == 0) order = b.dfpn_ordered(remaining, player, defense);
            while (!remaining.has(order[cursor])) ++cursor;
            const int m = order[cursor++];
            remaining.clear(m);
            return m;
        }
    };

    struct DfpnCandidate {
        int move;
        uint32_t init_pn, init_dn;
        bool is_defense;
    };

    struct DfpnOrFrame {
        DfpnChildren<DfpnCandidate> cands;
        DfpnChildren<DfpnChildState> children;
        Moves pending_sleep, pending_defense, pending_quiet, pending_att_dead, cur_root_threats, move_touched;
        LazyOrder order_sleep, order_defense, order_quiet, order_att_dead;
    };
    struct DfpnAndFrame {
        DfpnChildren<DfpnChildState> children;
        DfpnChildren<int> ordered_replies;
        Moves replies, priority, pending_forcing, pending_other, defender_threes;
        LazyOrder order_forcing, order_other;
    };
    SearchFrames<DfpnOrFrame> dfpn_or_frames;
    SearchFrames<DfpnAndFrame> dfpn_and_frames;

    DfpnResult dfpn_or(int attacker, int depth, int max_ply, AttackMode mode,
                       uint32_t th_pn, uint32_t th_dn, int def_budget = 0,
                       Moves* touched_out = nullptr);

    DfpnResult dfpn_and(int attacker, int depth, int max_ply, AttackMode mode,
                        uint32_t th_pn, uint32_t th_dn, int def_budget = 0,
                        bool was_defense = false, Moves* touched_out = nullptr);

    // 100% Collision-Free On-Board Proof Extraction & Verification after df-pn+ proves pn == 0
    Proof extract_dfpn_proof(int attacker, int depth, int max_ply, AttackMode mode, int def_budget = 0);

    void next_dfpn_epoch() {
        support_plans.clear();
        if (++dfpn_epoch == 0) {
            std::fill(dfpn_table.begin(), dfpn_table.end(), DfpnEntry{});
            dfpn_epoch = 1;
        }
    }

    Proof run_dfpn(int attacker, int max_ply, AttackMode mode, int def_budget = 0, bool bump_epoch = false,
                   bool* root_exact_disproof = nullptr);

    Proof run_full_dfpn_parallel(int attacker, int max_ply, int count, bool* root_exact_disproof = nullptr);

    // Exact geometric classes for ParallelCandidates
    struct Classes {
        Moves double_four, single_four, multi_three, single_three;
        Moves four_blocks, three_blocks;
    };

    Classes classify(int p);

    // Maintains the exact same filtered threat taxonomy as classify().
    Classes classify_delta(int p);
#ifdef AUDIT_THREAT_DELTA
    void verify_delta_classes() {
        std::array<int,2> full{};
        for (const auto& w : windows) {
            full[0]+=!w.stones[1]; full[1]+=!w.stones[0];
        }
        if (full!=live_windows) throw std::runtime_error("incremental unilateral windows differ");
        for (int m=0;m<cells;++m) {
            unsigned live = 0;
            if (legal.has(m)) for (const auto link : links(m)) {
                const auto& state = windows.state[link.window];
                live += !(state.stones[0] && state.stones[1]);
            }
            if (live != live_window_count[m] || dead_cells.has(m) != (legal.has(m) && live==0))
                throw std::runtime_error("incremental dead cells differ");
        }
        for(int p=0;p<2;++p) {
            const auto a=classify(p),b=classify_delta(p);
            if(!(a.single_three==b.single_three && a.multi_three==b.multi_three &&
                 a.three_blocks==b.three_blocks && a.four_blocks==b.four_blocks &&
                 a.single_four==b.single_four && a.double_four==b.double_four))
                throw std::runtime_error("incremental threat classes differ");
        }
    }
#endif

    static std::vector<int> principal(Proof proof) {
        std::vector<int> path;
        while (proof && proof->my_move >= 0) {
            path.push_back(proof->my_move);
            const auto response = std::max_element(proof->responses.begin(), proof->responses.end(),
                [](const auto& a, const auto& b) { return a.second->depth < b.second->depth; });
            if (response == proof->responses.end()) break;
            path.push_back(response->first);
            proof = response->second;
        }
        return path;
    }
};

}  // namespace gomoku
