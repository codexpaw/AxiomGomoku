#include <torch/extension.h>
#include <c10/util/SmallVector.h>
#include <pybind11/numpy.h>
#include <vector>
#include <unordered_map>
#include <chrono>
#include <numeric>
#include <cmath>
#include <future>
#include <cstring>
#include <random>
#include <algorithm>
#include <bit>
#include <array>
#include <limits>
#include <mutex>
#include "gomoku_tactics.h"

#if defined(__GNUC__) && !defined(__clang__)
// Keep the same FP32 operation boundaries even when BMI/AVX are enabled.
#pragma GCC optimize ("fp-contract=off")
#endif
#include "search_score.h"
using gomoku::GeniusPastimeSolver;
namespace search_score = gomoku::search_score;

// =========================================================================
// 1. Ultra-Fast Gomoku Board in Pure C++ (Zero Python Object Overhead)
// =========================================================================

static uint64_t ZOBRIST_BLACK[25][25];
static uint64_t ZOBRIST_WHITE[25][25];
static uint64_t ZOBRIST_TURN;
static std::once_flag zobrist_once;
static uint16_t to_symmetric[26][8][625];
static uint16_t from_symmetric[26][8][625];
static uint8_t compose_transform[8][8];
static uint64_t placement_hashes[26][2][625][8];

static void init_zobrist() {
    std::mt19937_64 rng(1337);
    for (int r = 0; r < 25; ++r) {
        for (int c = 0; c < 25; ++c) {
            ZOBRIST_BLACK[r][c] = rng();
            ZOBRIST_WHITE[r][c] = rng();
        }
    }
    ZOBRIST_TURN = rng();
    for (int n = 5; n <= 25; ++n) {
        for (int m = 0; m < n * n; ++m) {
            for (int t = 0; t < 8; ++t) {
                int r = m / n, c = m % n;
                if (t & 4) std::swap(r, c);
                if (t & 2) r = n - 1 - r;
                if (t & 1) c = n - 1 - c;
                to_symmetric[n][t][m] = r * n + c;
                from_symmetric[n][t][r * n + c] = m;
                placement_hashes[n][0][m][t] = ZOBRIST_BLACK[r][c];
                placement_hashes[n][1][m][t] = ZOBRIST_WHITE[r][c];
            }
        }
    }
    // For this asymmetric probe all eight transformations are distinct.
    constexpr int probe = 1;
    for (int first = 0; first < 8; ++first) {
        for (int second = 0; second < 8; ++second) {
            const int target = to_symmetric[5][second][to_symmetric[5][first][probe]];
            for (int t = 0; t < 8; ++t) {
                if (to_symmetric[5][t][probe] == target) compose_transform[first][second] = t;
            }
        }
    }
}

class FastBoard {
public:
    static const int8_t BLACK = 1;
    static const int8_t WHITE = -1;
    static const int8_t EMPTY = 0;

    int size;
    int8_t board[25][25];
    struct StoneLines {
        uint32_t rows[25]{};
        uint32_t cols[25]{};
        uint32_t diagonals[49]{};
        uint32_t antidiagonals[49]{};
    };
    std::array<StoneLines, 2> lines{};

    void toggle_line(int r, int c, int player) {
        auto& l = lines[player == WHITE];
        l.rows[r] ^= 1U << c;
        l.cols[c] ^= 1U << r;
        l.diagonals[r - c + size - 1] ^= 1U << r;
        l.antidiagonals[r + c] ^= 1U << r;
    }
    int8_t current_player;
    int move_history[625]{};
    int move_count;
    int occupied_count;
    int8_t winner;
    bool is_game_over;
    uint64_t zobrist_hash;
    std::array<uint64_t, 8> symmetry_hash;
    mutable int canonical_frame = -1;

    void toggle_hash(int r, int c, int player) {
        const auto& keys = placement_hashes[size][player == WHITE][r * size + c];
        for (int t = 0; t < 8; ++t) symmetry_hash[t] ^= keys[t];
        zobrist_hash = symmetry_hash[0];
        canonical_frame = -1;
    }

    void flip_hash_turn() {
        zobrist_hash ^= ZOBRIST_TURN;
        for (auto& key : symmetry_hash) key ^= ZOBRIST_TURN;
        canonical_frame = -1;
    }

    int canonical_transform() const {
        if (canonical_frame < 0)
            canonical_frame = int(std::min_element(symmetry_hash.begin(), symmetry_hash.end()) - symmetry_hash.begin());
        return canonical_frame;
    }

    uint64_t canonical_hash() const { return symmetry_hash[canonical_transform()]; }

    FastBoard transformed(int transform) const {
        if (transform == 0) return clone();
        FastBoard result(size);
        for (int r = 0; r < size; ++r) {
            for (auto cells = lines[0].rows[r] | lines[1].rows[r]; cells; cells &= cells - 1) {
                const int c = std::countr_zero(cells);
                const int m = to_symmetric[size][transform][r * size + c];
                result.board[m / size][m % size] = board[r][c];
                result.toggle_line(m / size, m % size, board[r][c]);
            }
        }
        result.current_player = current_player;
        result.occupied_count = occupied_count;
        for (int t = 0; t < 8; ++t) result.symmetry_hash[t] = symmetry_hash[compose_transform[transform][t]];
        result.zobrist_hash = result.symmetry_hash[0];
        result.winner = winner;
        result.is_game_over = is_game_over;
        return result;
    }

    FastBoard(int s = 15) : size(s) {
        std::call_once(zobrist_once, init_zobrist);
        reset(s);
    }

    void reset(int s) {
        TORCH_CHECK(s >= 5 && s <= 25, "Board size must be in [5, 25]");
        size = s;
        std::memset(board, 0, sizeof(board));
        lines = {};
        current_player = BLACK;
        move_count = 0;
        occupied_count = 0;
        winner = 0;
        is_game_over = false;
        zobrist_hash = ((uint64_t)s << 56);
        symmetry_hash.fill(zobrist_hash);
        canonical_frame = -1;
    }

    FastBoard clone() const { return *this; }

    inline bool is_legal(int r, int c) const {
        if (r < 0 || r >= size || c < 0 || c >= size) return false;
        return (board[r][c] == EMPTY) && !is_game_over;
    }

    bool check_win_at(int r, int c, int8_t p) const {
        static const int dr[4] = {0, 1, 1, 1};
        static const int dc[4] = {1, 0, 1, -1};

        for (int d = 0; d < 4; ++d) {
            int count = 1;
            // Forward
            int nr = r + dr[d], nc = c + dc[d];
            while (nr >= 0 && nr < size && nc >= 0 && nc < size && board[nr][nc] == p) {
                count++;
                nr += dr[d];
                nc += dc[d];
            }
            // Backward
            nr = r - dr[d]; nc = c - dc[d];
            while (nr >= 0 && nr < size && nc >= 0 && nc < size && board[nr][nc] == p) {
                count++;
                nr -= dr[d];
                nc -= dc[d];
            }
            if (count >= 5) return true;
        }
        return false;
    }

    bool step(int r, int c) {
        if (!is_legal(r, c)) return false;

        board[r][c] = current_player;
        toggle_line(r, c, current_player);
        move_history[move_count++] = r * size + c;
        occupied_count++;

        // Zobrist
        toggle_hash(r, c, current_player);
        flip_hash_turn();

        // Win check
        if (check_win_at(r, c, current_player)) {
            winner = current_player;
            is_game_over = true;
            current_player = -current_player;
            return true;
        }

        // Draw check
        if (occupied_count == size * size) {
            winner = 0;
            is_game_over = true;
            current_player = -current_player;
            return true;
        }

        current_player = -current_player;
        return false;
    }

    void set_stone(int r, int c, int8_t p) {
        TORCH_CHECK(r >= 0 && r < size && c >= 0 && c < size && p >= -1 && p <= 1, "Invalid stone");
        int8_t old_p = board[r][c];
        if (old_p == p) return;
        occupied_count += (p != EMPTY) - (old_p != EMPTY);
        if (old_p != EMPTY) toggle_line(r, c, old_p);
        if (p != EMPTY) toggle_line(r, c, p);
        if (old_p != EMPTY) toggle_hash(r, c, old_p);

        board[r][c] = p;
        if (p != EMPTY) toggle_hash(r, c, p);
    }

    void set_current_player(int8_t p) {
        TORCH_CHECK(p == BLACK || p == WHITE, "Player must be -1 or 1");
        if (current_player != p) {
            current_player = p;
            flip_hash_turn();
        }
    }

    void set_board(
        py::array_t<int8_t, py::array::c_style | py::array::forcecast> arr,
        int8_t cur_player,
        const std::vector<int>& history = {}
    ) {
        auto buf = arr.request();
        int N = size;
        TORCH_CHECK(buf.ndim == 2 && buf.shape[0] == N && buf.shape[1] == N, "Board array shape mismatch");
        TORCH_CHECK(cur_player == BLACK || cur_player == WHITE, "Player must be -1 or 1");
        const auto* data = static_cast<const int8_t*>(buf.ptr);
        TORCH_CHECK(std::all_of(data, data + N * N, [](int8_t cell) { return cell >= -1 && cell <= 1; }),
                    "Board cells must be -1, 0 or 1");
        std::array<bool, 625> seen{};
        for (int move : history) {
            TORCH_CHECK(move >= 0 && move < N * N && data[move] && !seen[move], "Invalid board history");
            seen[move] = true;
        }
        std::memset(board, 0, sizeof(board));
        lines = {};
        std::memset(move_history, 0, sizeof(move_history));
        zobrist_hash = ((uint64_t)N << 56);
        symmetry_hash.fill(zobrist_hash);
        canonical_frame = -1;
        move_count = 0;
        occupied_count = 0;
        winner = 0;
        is_game_over = false;

        if (buf.ndim == 2 && buf.shape[0] == N && buf.shape[1] == N) {
            const int8_t* ptr = static_cast<const int8_t*>(buf.ptr);
            for (int r = 0; r < N; ++r) {
                for (int c = 0; c < N; ++c) {
                    int8_t p = ptr[r * N + c];
                    if (p != EMPTY) {
                        occupied_count++;
                        board[r][c] = p;
                        toggle_line(r, c, p);
                        toggle_hash(r, c, p);
                    }
                }
            }
        }

        // Accurately restore chronological move history if provided
        if (!history.empty()) {
            for (size_t i = 0; i < history.size() && move_count < 625; ++i) {
                move_history[move_count++] = history[i];
            }
        }

        current_player = cur_player;
        if (current_player == WHITE) flip_hash_turn();
        for (int r = 0; r < N && !winner; ++r) {
            for (int c = 0; c < N && !winner; ++c) {
                if (board[r][c] && check_win_at(r, c, board[r][c])) winner = board[r][c];
            }
        }
        is_game_over = winner != 0 || occupied_count == N * N;
    }

    void undo() {
        if (move_count == 0) return;
        int last_move = move_history[--move_count];
        int r = last_move / size;
        int c = last_move % size;
        int8_t p = board[r][c];
        board[r][c] = EMPTY;
        toggle_line(r, c, p);
        occupied_count--;

        toggle_hash(r, c, p);
        flip_hash_turn();

        current_player = p;
        winner = 0;
        is_game_over = false;
    }

    uint64_t search_hash() const { return zobrist_hash; }

    // Direct C++ Float Buffer Feature Plane Encoding
    void encode_planes(float* out_ptr, int target_size, bool compact = false) const {
        int T = target_size;
        int N = size;
        int offset_r = (T - N) / 2;
        int offset_c = (T - N) / 2;
        int plane_size = T * T;

        const int tail = compact ? 2 : 6;
        std::memset(out_ptr, 0, sizeof(float) * (tail + 4) * plane_size);

        float* p0 = out_ptr + 0 * plane_size; // Current stones
        float* p1 = out_ptr + 1 * plane_size; // Opponent stones
        float* p6 = out_ptr + (tail + 0) * plane_size; // Color
        float* p7 = out_ptr + (tail + 1) * plane_size; // Legal
        float* p8 = out_ptr + (tail + 2) * plane_size; // Tactical Density
        float* p9 = out_ptr + (tail + 3) * plane_size; // Bounds

        int8_t cur = current_player;
        int8_t opp = -cur;
        float color_val = (cur == BLACK) ? 1.0f : 0.0f;

        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                int tr = offset_r + r;
                int tc = offset_c + c;
                int tidx = tr * T + tc;

                p9[tidx] = 1.0f; // Active bounds
                p6[tidx] = color_val;

                int8_t cell = board[r][c];
                if (cell == cur) p0[tidx] = 1.0f;
                else if (cell == opp) p1[tidx] = 1.0f;
                else if (!is_game_over) p7[tidx] = 1.0f; // Legal
            }
        }

        // Tactical 5x5 Live Density (Exact match with Python GomokuFeatureEncoder)
        float density_buf[625];
        compute_density(density_buf);
        for (int r = 0; r < N; ++r) {
            for (int c = 0; c < N; ++c) {
                p8[(offset_r + r) * T + (offset_c + c)] = density_buf[r * N + c];
            }
        }
    }

    void compute_reachability(float* out) const {
        const int n = size;
        constexpr float potential[]{0.2f, 1.0f, 4.0f, 16.0f, 64.0f, 64.0f};
        constexpr int dr[]{0, 1, 1, 1};
        constexpr int dc[]{1, 0, 1, -1};
        std::fill_n(out, n * n, 0);
        float total = 0;
        const auto& us=lines[current_player == WHITE];
        const auto& them=lines[current_player != WHITE];
        // Count the exact same five-cell windows from synchronized bit-lines.
        // r,c iteration and the within-window order keep FP32 sums identical.
        auto sum_direction = [&]<int d>() {
            constexpr int row_step=dr[d], col_step=dc[d];
            const int step=row_step*n+col_step;
            for (int r=0; r<n-4*row_step; ++r) {
                for (int c=d==3?4:0; c<n-(d==0 || d==2?4:0); ++c) {
                    uint32_t own_bits, opp_bits;
                    if constexpr (d==0) {
                        own_bits=us.rows[r]>>c; opp_bits=them.rows[r]>>c;
                    } else if constexpr (d==1) {
                        own_bits=us.cols[c]>>r; opp_bits=them.cols[c]>>r;
                    } else if constexpr (d==2) {
                        own_bits=us.diagonals[r-c+n-1]>>r; opp_bits=them.diagonals[r-c+n-1]>>r;
                    } else {
                        own_bits=us.antidiagonals[r+c]>>r; opp_bits=them.antidiagonals[r+c]>>r;
                    }
                    own_bits&=31u; opp_bits&=31u;
                    if (own_bits && opp_bits) continue;
                    uint32_t holes=31u^(own_bits|opp_bits);
                    if (!holes) continue;
                    const int own=std::popcount(own_bits), opp=std::popcount(opp_bits);
                    const int empty=std::popcount(holes);
                    const float score = (opp ? 0 : potential[own]) + (own ? 0 : 0.9f * potential[opp]);
                    total += empty * score;
                    const int from=r*n+c;
                    for (;holes;holes&=holes-1) out[from+std::countr_zero(holes)*step]+=score;
                }
            }
        };
        sum_direction.template operator()<0>();
        sum_direction.template operator()<1>();
        sum_direction.template operator()<2>();
        sum_direction.template operator()<3>();
        if (total > 0) {
            const float inverse = 1 / total;
            for (int i = 0; i < n * n; ++i) out[i] *= inverse;
        } else if (occupied_count < n * n) {
            const float mass = 1.0f / (n * n - occupied_count);
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < n; ++c) if (!board[r][c]) out[r * n + c] = mass;
        }
    }

    void compute_density(float* out_density) const {
        const int n = size;
        std::array<uint32_t, 25> live_rows{};
        bool has_live = false;
        const auto long_enough = [](uint32_t blockers,int at,int first,int last) {
            // The stone is inside the maximal interval without an opposing
            // stone. It belongs to some valid five-window iff length >= 5.
            const uint32_t below = (1u<<at)-1;
            const int left = std::max(first,32-std::countl_zero(blockers & below));
            const int right = std::min(last,std::countr_zero(blockers & ~below));
            return right-left >= 5;
        };
        for (int r=0; r<n; ++r) {
            uint32_t live=0;
            for (int color=0; color<2; ++color) {
                const auto& opp=lines[1-color];
                for (auto occupied=lines[color].rows[r]; occupied; occupied&=occupied-1) {
                    const int c=std::countr_zero(occupied);
                    if (long_enough(opp.rows[r],c,0,n) || long_enough(opp.cols[c],r,0,n)) {
                        live |= 1u<<c;
                        continue;
                    }
                    const int diagonal=r-c,northeast=r+c;
                    if (long_enough(opp.diagonals[diagonal+n-1],r,std::max(0,diagonal),std::min(n,n+diagonal)) ||
                        long_enough(opp.antidiagonals[northeast],r,std::max(0,northeast-n+1),std::min(n,northeast+1)))
                        live |= 1u<<c;
                }
            }
            live_rows[r]=live;
            has_live=has_live || live!=0;
        }
        if (!has_live && occupied_count != 0) {
            for (int r = 0; r < n; ++r) live_rows[r] = lines[0].rows[r] | lines[1].rows[r];
        }
        if (occupied_count == 0) {
            const int mid = n / 2;
            for (int r = 0; r < n; ++r)
                for (int c = 0; c < n; ++c)
                    out_density[r * n + c] = std::abs(r - mid) <= 2 && std::abs(c - mid) <= 2 ? 1.0f : 0.70f;
            return;
        }
        // Square dilation is separable. OR the occupied rows, then expand the
        // result across columns. The inner square takes precedence.
        for (int r = 0; r < n; ++r) {
            uint32_t inner = 0;
            for (int y = std::max(0, r - 2); y <= std::min(n - 1, r + 2); ++y) inner |= live_rows[y];
            uint32_t outer = inner;
            if (r >= 3) outer |= live_rows[r - 3];
            if (r + 3 < n) outer |= live_rows[r + 3];
            inner |= (inner << 1) | (inner >> 1) | (inner << 2) | (inner >> 2);
            outer |= (outer << 1) | (outer >> 1) | (outer << 2) | (outer >> 2) | (outer << 3) | (outer >> 3);
            for (int c = 0; c < n; ++c)
                out_density[r * n + c] = (inner >> c & 1u) ? 1.0f : (outer >> c & 1u) ? 0.85f : 0.65f;
        }
    }


    static inline void classify_shape_5window(
        int k, int delta_or_span, int max_gap, bool two_way,
        int& s_idx, int& priority
    ) {
        if (k == 1) {
            s_idx = two_way ? 5 : 0; // 活1 (5) or 眠1 (0)
            priority = 1;
        } else if (k == 2) {
            if (delta_or_span == 1) {
                s_idx = two_way ? 6 : 1; // 活2 (6) or 眠2 (1)
                priority = two_way ? 3 : 2;
            } else if (delta_or_span == 2) {
                s_idx = 10; // 跳2 (10)
                priority = 3;
            } else {
                s_idx = 14; // 大跳2 (14)
                priority = 2;
            }
        } else if (k == 3) {
            if (delta_or_span == 3) {
                s_idx = two_way ? 7 : 2; // 活3 (7) or 眠3 (2)
                priority = two_way ? 7 : 5;
            } else if (max_gap == 1) {
                s_idx = 11; // 跳3 (11)
                priority = 6;
            } else {
                s_idx = 15; // 大跳3 (15)
                priority = 4;
            }
        } else if (k == 4) {
            if (delta_or_span == 4) {
                s_idx = two_way ? 8 : 3; // 活4 (8) or 眠4 (3)
                priority = two_way ? 10 : 9;
            } else {
                s_idx = 12; // 跳4 (12)
                priority = 8;
            }
        } else if (k >= 5) {
            s_idx = 9; // 活5 (9)
            priority = 11;
        }
    }


    std::vector<float> get_next_shape_loc(int next_r, int next_c, int8_t next_p) const {
        int N = size;
        std::vector<float> loc_heatmap(N * N, 0.0f);
        if (next_r < 0 || next_r >= N || next_c < 0 || next_c >= N) {
            return loc_heatmap;
        }

        int8_t opp = -next_p;

        int highest_priority = -1;
        std::vector<std::pair<int, int>> best_coords;
        best_coords.push_back({next_r, next_c});

        static const int dirs[4][2] = {{0, 1}, {1, 0}, {1, 1}, {1, -1}};
        for (int d = 0; d < 4; ++d) {
            int dr = dirs[d][0], dc = dirs[d][1];
            int r_arr[15], c_arr[15];
            int8_t val_arr[15];
            int line_len = 0;
            int target_idx = -1;

            for (int step = -4; step <= 4; ++step) {
                int r = next_r + step * dr;
                int c = next_c + step * dc;
                if (r >= 0 && r < N && c >= 0 && c < N) {
                    if (r == next_r && c == next_c) target_idx = line_len;
                    r_arr[line_len] = r;
                    c_arr[line_len] = c;
                    val_arr[line_len] = board[r][c];
                    line_len++;
                }
            }
            if (line_len < 5 || target_idx < 0) continue;
            val_arr[target_idx] = next_p;

            int min_w = std::max(0, target_idx - 4);
            int max_w = std::min(line_len - 5, target_idx);

            for (int w = min_w; w <= max_w; ++w) {
                bool has_opp = false;
                for (int i = 0; i < 5; ++i) {
                    if (val_arr[w + i] == opp) { has_opp = true; break; }
                }
                if (has_opp) continue;

                int my_indices[5];
                int k = 0;
                for (int i = 0; i < 5; ++i) {
                    if (val_arr[w + i] == next_p) my_indices[k++] = w + i;
                }

                bool can_left = (w < my_indices[0]) || (my_indices[0] > 0 && val_arr[my_indices[0] - 1] == 0);
                bool can_right = (w + 4 > my_indices[k - 1]) || (my_indices[k - 1] + 1 < line_len && val_arr[my_indices[k - 1] + 1] == 0);
                bool two_way = can_left && can_right;

                int delta_or_span = 0;
                int max_gap = 0;
                if (k == 2) {
                    delta_or_span = my_indices[1] - my_indices[0];
                } else if (k == 3) {
                    delta_or_span = my_indices[2] - my_indices[0] + 1;
                    max_gap = std::max(my_indices[1] - my_indices[0] - 1, my_indices[2] - my_indices[1] - 1);
                } else if (k == 4) {
                    delta_or_span = my_indices[3] - my_indices[0] + 1;
                }

                int s_idx = 0, priority = 0;
                classify_shape_5window(k, delta_or_span, max_gap, two_way, s_idx, priority);

                if (priority > highest_priority) {
                    highest_priority = priority;
                    best_coords.clear();
                    for (int i = 0; i < k; ++i) {
                        best_coords.push_back({r_arr[my_indices[i]], c_arr[my_indices[i]]});
                    }
                }
            }
        }

        loc_heatmap[next_r * N + next_c] = 1.0f;
        for (auto& pt : best_coords) {
            loc_heatmap[pt.first * N + pt.second] = 1.0f;
        }

        return loc_heatmap;
    }


    static uint32_t five_completions(uint32_t a) {
        const auto l = a << 1, r = a >> 1;
        const auto ll = l & (a << 2), rr = r & (a >> 2);
        return (ll & (a << 3) & (a << 4)) | (rr & (a >> 3) & (a >> 4)) |
               (ll & (a << 3) & r) | (rr & (a >> 3) & l) | (ll & rr);
    }

    std::vector<int> get_instant_win_points(int8_t player) const {
        const auto& own = lines[player == WHITE];
        const auto& enemy = lines[player != WHITE];
        const auto inside = (1U << size) - 1;
        std::array<uint32_t, 25> candidates{};
        for (int i = 0; i < size; ++i) {
            candidates[i] |= five_completions(own.rows[i]) & inside & ~(own.rows[i] | enemy.rows[i]);
            uint32_t column = five_completions(own.cols[i]) & inside & ~(own.cols[i] | enemy.cols[i]);
            for (; column; column &= column - 1) candidates[std::countr_zero(column)] |= 1U << i;
        }
        for (int i = 0; i < 2 * size - 1; ++i) {
            const int begin = std::max(0, i - (size - 1));
            const int end = std::min(size - 1, i);
            const auto valid = ((1U << (end + 1)) - 1) ^ ((1U << begin) - 1);
            auto diagonal = five_completions(own.diagonals[i]) & valid & ~(own.diagonals[i] | enemy.diagonals[i]);
            auto anti = five_completions(own.antidiagonals[i]) & valid & ~(own.antidiagonals[i] | enemy.antidiagonals[i]);
            for (; diagonal; diagonal &= diagonal - 1) {
                const int r = std::countr_zero(diagonal);
                candidates[r] |= 1U << (r - i + size - 1);
            }
            for (; anti; anti &= anti - 1) {
                const int r = std::countr_zero(anti);
                candidates[r] |= 1U << (i - r);
            }
        }
        std::vector<int> wins;
        for (int r = 0; r < size; ++r) {
            for (auto row = candidates[r]; row; row &= row - 1) wins.push_back(r * size + std::countr_zero(row));
        }
        return wins;
    }
};

// =========================================================================
// 2. Pure High-Performance MCGS (Monte Carlo Graph Search / DAG Engine)
// =========================================================================

// The graph stores state statistics once and visit counts on incoming edges.
enum class Proven : int8_t { Loss = -1, Draw = 0, Win = 1, Unknown = 2 };

struct MCGSEdge {
    int target = -1;
    int visits = 0;
    float prior = 0;
    int16_t move = -1;
    uint16_t in_flight = 0;
};
static_assert(sizeof(MCGSEdge) == 16);

struct MCGSNode {
    uint64_t hash;
    int depth;
    int first_parent = -1;
    int next_refresh = -1;
    uint32_t queued_wave = 0;
    bool pending_expansion = false;
    std::vector<int> extra_parents;
    int first_edge = 0;
    int edge_count = 0;
    // Sorted local edge slots. Absolute edge offsets may change under compaction.
    c10::SmallVector<uint16_t, 4> linked{};
    int frontier_first = -2;  // -2 means invalid; -1 means the frontier is empty.
    int frontier_second = -1;
    bool priors_finite = true;
    int visits = 0;
    int in_flight = 0;
    int distance = 0;
    int proof_move = -1;
    int expert_move = -1;
    float expert_beta = 0.0f;
    float evaluation = 0;
    float q = 0;
    float q2 = 0;
    float explored_prior = 0;
    int outgoing_flight = 0;
    bool expanded = false;
    bool dirty = false;
    bool complete_actions = true;
    bool root_tactics_checked = false;
    bool saturated = false;
    Proven proven = Proven::Unknown;
};

struct SearchCancelled final : std::runtime_error {
    SearchCancelled() : std::runtime_error("MCGS search cancelled") {}
};

class SearchCancellation {
    const py::object& should_stop;
    const bool enabled;
public:
    explicit SearchCancellation(const py::object& predicate)
        : should_stop(predicate), enabled(!predicate.is_none()) {
        if (enabled && !PyCallable_Check(should_stop.ptr()))
            throw py::type_error("should_stop must be callable or None");
    }
    explicit operator bool() const { return enabled; }
    // The calling thread alone checks the Python predicate. No callback is
    // dispatched to a speculative worker or used after the public call returns.
    void check() const {
        if (!enabled) return;
        py::gil_scoped_acquire gil;
        if (should_stop().cast<bool>()) throw SearchCancelled{};
    }
};

class FastMCGSEngine {
    struct Trajectory {
        c10::SmallVector<int, 16> edges;
        int leaf;
        int root;
    };

    struct Leaf {
        int index;
        FastBoard board;
        std::vector<uint8_t> mask;
        std::vector<float> threats;
        bool complete_actions = true;
    };

    struct Result {
        std::vector<float> probs;
        float value = 0.0f;
        int move = -1;
        int child = -1;
        std::vector<int> moves;
        std::vector<int> children;
    };

    std::vector<MCGSNode> nodes;
    std::vector<MCGSEdge> edges;
    // Store exact, normalized priors only for teacher-mixed nodes. The hot
    // search edge remains 16 bytes; vectors follow each node's local edge order.
    std::unordered_map<int, std::vector<float>> expert_base_priors;
    // The hash selects a bucket, not a state. All graph proof values,
    // including losses and draws, belong to an exact board identity.
    std::unordered_multimap<uint64_t, int> states;
    struct StateIdentity {
        std::array<uint32_t, 50> rows{};
        int size;
        int side;
        bool operator==(const StateIdentity&) const = default;
    };
    std::vector<StateIdentity> identities;
    std::vector<uint8_t> root_required_replies;
    gomoku::WinningContinuation continuation;
    bool root_proof_carried = false;
    bool root_has_certificate = false;

    static uint32_t reversed_row(uint32_t row, int size) {
        row = ((row & 0x55555555u) << 1) | ((row >> 1) & 0x55555555u);
        row = ((row & 0x33333333u) << 2) | ((row >> 2) & 0x33333333u);
        row = ((row & 0x0f0f0f0fu) << 4) | ((row >> 4) & 0x0f0f0f0fu);
        return std::byteswap(row) >> (32 - size);
    }

    static StateIdentity state_identity(const FastBoard& board) {
        const int n = board.size, frame = board.canonical_transform();
        StateIdentity id{.size = n, .side = board.current_player};
        for (int color = 0; color < 2; ++color) {
            const auto& line = board.lines[color];
            const auto& input = (frame & 4) ? line.cols : line.rows;
            auto* out = id.rows.data() + color * 25;
            if (frame == 0) std::copy_n(input, n, out);
            else for (int r = 0; r < n; ++r)
                out[frame & 2 ? n - 1 - r : r] = frame & 1 ? reversed_row(input[r], n) : input[r];
        }
        return id;
    }

    float puct;
    int virtual_weight;
    int last_root = -1;
    int last_size = 0;
    int last_transform = 0;
    int feature_size = 0;
    float previous_blend = 1;
    size_t transpositions = 0;
    size_t skipped_playouts = 0;
    size_t evaluations = 0;
    std::vector<int> principal_variation;
    std::vector<int> changed;
    std::array<int, 626> refresh_heads = [] {
        std::array<int, 626> heads;
        heads.fill(-1);
        return heads;
    }();
    std::unique_ptr<GeniusPastimeSolver> tactical_solver;
    mutable std::mutex access;
    // Persistent single worker for zero-spawn double-buffered wave overlap
    std::mutex bg_mtx;
    std::condition_variable bg_cv;
    std::condition_variable bg_done_cv;
    std::function<void()> bg_task;
    bool bg_busy = false;
    bool bg_stop = false;
    std::thread bg_thread;
    uint32_t wave_number = 0;

    uint32_t next_wave() {
        if (++wave_number == 0) {
            for (auto& node : nodes) node.queued_wave = 0;
            ++wave_number;
        }
        return wave_number;
    }

    void ensure_bg_worker() {
        if (bg_thread.joinable()) return;
        bg_thread = std::thread([this]() {
            std::unique_lock lock(bg_mtx);
            while (true) {
                bg_cv.wait(lock, [&]() { return bg_stop || bool(bg_task); });
                if (bg_stop && !bg_task) break;
                auto task = std::move(bg_task);
                bg_task = nullptr;
                lock.unlock();
                task();
                lock.lock();
                bg_busy = false;
                bg_done_cv.notify_all();
            }
        });
    }

    void submit_bg_worker(std::function<void()> task) {
        ensure_bg_worker();
        {
            std::lock_guard lock(bg_mtx);
            bg_task = std::move(task);
            bg_busy = true;
        }
        bg_cv.notify_one();
    }

    void wait_bg_worker() {
        std::unique_lock lock(bg_mtx);
        bg_done_cv.wait(lock, [&]() { return !bg_busy; });
    }

    std::unique_lock<std::mutex> acquire() const {
        std::unique_lock lock(access, std::try_to_lock);
        TORCH_CHECK(lock.owns_lock(), "This MCGS engine already has a search in progress");
        return lock;
    }

    int find_state(uint64_t hash, const StateIdentity& id) const {
        const auto [first, last] = states.equal_range(hash);
        for (auto it = first; it != last; ++it)
            if (identities[it->second] == id) return it->second;
        return -1;
    }

    int state(const FastBoard& board) {
        const auto hash = board.canonical_hash();
        const auto id = state_identity(board);
        if (const int found = find_state(hash, id); found >= 0) {
            ++transpositions;
            return found;
        }
        const int index = int(nodes.size());
        nodes.push_back({.hash = hash, .depth = board.occupied_count, .extra_parents = {}});
        identities.push_back(id);
        states.emplace(hash, index);
        return index;
    }

    void add_parent(int child, int parent) {
        auto& node = nodes[child];
        if (node.first_parent < 0) {
            node.first_parent = parent;
        } else if (node.first_parent != parent) {
            auto& extra = node.extra_parents;
            if (std::find(extra.begin(), extra.end(), parent) == extra.end()) extra.push_back(parent);
        }
    }

    void link_edge(int parent, int id, const FastBoard& board) {
        if (edges[id].target >= 0) return;
        const int target = state(board);  // May reallocate nodes.
        edges[id].target = target;
        auto& n = nodes[parent];
        const int slot = id - n.first_edge;
        const auto where = std::lower_bound(n.linked.begin(), n.linked.end(), slot);
        n.linked.insert(where, uint16_t(slot));
        if (slot == n.frontier_first || slot == n.frontier_second) n.frontier_first = -2;
        add_parent(target, parent);
    }

    void compact(int& root) {
        std::vector<int> remap(nodes.size(), -1);
        std::vector<int> queue{root};
        std::vector<MCGSNode> kept;
        std::vector<MCGSEdge> kept_edges;
        remap[root] = 0;
        for (size_t i = 0; i < queue.size(); ++i) {
            auto& node = nodes[queue[i]];
            const int first = node.first_edge;
            node.first_edge = (int)kept_edges.size();
            for (int j = 0; j < node.edge_count; ++j) {
                auto edge = edges[first + j];
                if (edge.target >= 0) {
                    if (remap[edge.target] < 0) {
                        remap[edge.target] = (int)queue.size();
                        queue.push_back(edge.target);
                    }
                    edge.target = remap[edge.target];
                }
                kept_edges.push_back(edge);
            }
            node.first_parent = -1;
            node.extra_parents.clear();
            kept.push_back(std::move(node));
        }
        states.clear();
        std::vector<StateIdentity> kept_identities;
        kept_identities.reserve(queue.size());
        for (int i = 0; i < (int)kept.size(); ++i) {
            kept_identities.push_back(identities[queue[i]]);
            states.emplace(kept[i].hash, i);
            for (int j = 0; j < kept[i].edge_count; ++j) {
                const auto& edge = kept_edges[kept[i].first_edge + j];
                if (edge.target >= 0) {
                    auto& child = kept[edge.target];
                    if (child.first_parent < 0) child.first_parent = i;
                    else if (child.first_parent != i &&
                             (child.extra_parents.empty() || child.extra_parents.back() != i))
                        child.extra_parents.push_back(i);
                }
            }
        }
        if (!expert_base_priors.empty()) {
            decltype(expert_base_priors) kept_priors;
            for (auto& [old, priors] : expert_base_priors) {
                if (remap[old] >= 0) kept_priors.emplace(remap[old], std::move(priors));
            }
            expert_base_priors.swap(kept_priors);
        }
        nodes.swap(kept);
        identities.swap(kept_identities);
        edges.swap(kept_edges);
        root = 0;
    }

    void resolve(int index, Proven proof, int distance, int move = -1) {
        auto& n = nodes[index];
        n.expanded = true;
        n.proven = proof;
        n.proof_move = move;
        n.distance = distance;
        n.visits = 1;
        n.q = n.evaluation = static_cast<float>(proof);
        n.q2 = n.q * n.q;
    }

    void expand(int index, const std::vector<uint8_t>& mask, const float* probs, float value,
                const float* spatial = nullptr, float blend = 1, bool complete_actions = true) {
        auto& n = nodes[index];
        if (n.expanded) return;  // a speculative wave may have expanded this leaf already
        n.expanded = true;
        n.complete_actions = complete_actions;
        n.first_edge = (int)edges.size();
        n.evaluation = n.q = value;
        n.q2 = value * value;
        n.visits = 1;
        float total = 0;
        for (int m = 0; m < (int)mask.size(); ++m) {
            if (!mask[m]) continue;
            const float prior = probs ? blend * probs[m] + (spatial ? (1 - blend) * spatial[m] : 0) : 1;
            edges.push_back({.prior = prior, .move = int16_t(m)});
            total += prior;
        }
        n.edge_count = (int)edges.size() - n.first_edge;
        for (int i = n.first_edge; i < (int)edges.size(); ++i) {
            auto& e = edges[i];
            e.prior = total > 1e-20f ? e.prior / total : 1.0f / n.edge_count;
            n.priors_finite = n.priors_finite && std::isfinite(e.prior);
        }
    }

    void refresh(int index) {
        auto& n = nodes[index];
        if (!n.edge_count) return;
        float total = n.evaluation;
        float squares = n.evaluation * n.evaluation;
        float explored = 0;
        int visits = 1;
        int shortest = std::numeric_limits<int>::max();
        int longest = -1;
        int draw_distance = std::numeric_limits<int>::max();
        int win_move = -1, draw_move = -1, loss_move = -1;
        // Unlinked edges have never been traversed; their only contribution
        // is an unknown proof. Linked edges retain the original summation order.
        bool unknown = int(n.linked.size()) != n.edge_count;
        for (const int slot : n.linked) {
            const auto& e = edges[n.first_edge + slot];
            visits += e.visits;
            if (e.visits) explored += e.prior;
            const auto& child = nodes[e.target];
            total -= discount_gamma * e.visits * child.q;
            squares += discount_gamma * discount_gamma * e.visits * child.q2;
            const int distance = 1 + child.distance;
            switch (child.proven) {
                case Proven::Loss:
                    if (distance < shortest) { shortest = distance; win_move = e.move; }
                    break;
                case Proven::Win:
                    if (distance > longest) { longest = distance; loss_move = e.move; }
                    break;
                case Proven::Draw:
                    if (distance < draw_distance) { draw_distance = distance; draw_move = e.move; }
                    break;
                case Proven::Unknown:
                    unknown = true;
                    break;
            }
        }
        n.visits = visits;
        n.explored_prior = explored;
        n.saturated = false;
        n.q = total / visits;
        n.q2 = squares / visits;
        if (win_move >= 0) {
            n.proven = Proven::Win;
            n.proof_move = win_move;
            n.distance = shortest;
        } else if (!unknown && n.complete_actions) {
            n.proven = draw_move >= 0 ? Proven::Draw : Proven::Loss;
            n.proof_move = draw_move >= 0 ? draw_move : loss_move;
            n.distance = draw_move >= 0 ? draw_distance : longest;
        } else if (!unknown && (draw_move >= 0 || loss_move >= 0)) {
            // Exhausted restricted moves do not prove the unrestricted node.
            n.saturated = true;
            n.proof_move = draw_move >= 0 ? draw_move : loss_move;
            n.distance = draw_move >= 0 ? draw_distance : longest;
            n.q = draw_move >= 0 ? 0.0f : -1.0f;
            n.q2 = n.q * n.q;
        }
        if (n.proven != Proven::Unknown) {
            n.q = static_cast<float>(n.proven);
            n.q2 = n.q * n.q;
        }
    }

    void finish_trajectory(const Trajectory& path, bool commit) {
        int parent = path.root;
        for (int id : path.edges) {
            auto& edge = edges[id];
            --edge.in_flight;
            --nodes[parent].outgoing_flight;
            --nodes[edge.target].in_flight;
            if (commit) ++edge.visits;
            parent = edge.target;
        }
    }

    void update_wave(const std::vector<Trajectory>& paths) {
        changed.clear();
        int first_depth = int(refresh_heads.size()), last_depth = -1;
        auto touch = [&](int index) {
            auto& node = nodes[index];
            if (node.dirty) return;
            node.dirty = true;
            node.next_refresh = refresh_heads[node.depth];
            refresh_heads[node.depth] = index;
            first_depth = std::min(first_depth, node.depth);
            last_depth = std::max(last_depth, node.depth);
            changed.push_back(index);
        };
        for (const auto& path : paths) {
            finish_trajectory(path, true);
            touch(path.leaf);
        }
        for (size_t i = 0; i < changed.size(); ++i) {
            const auto& node = nodes[changed[i]];
            if (node.first_parent >= 0) touch(node.first_parent);
            for (int parent : node.extra_parents) touch(parent);
        }
        // All graph edges add a stone. Bucketed reverse depth refresh
        // visits every dirty node once without sorting each wave.
        for (int depth = last_depth; depth >= first_depth; --depth) {
            for (int index = refresh_heads[depth]; index >= 0; index = nodes[index].next_refresh) {
                refresh(index);
                nodes[index].dirty = false;
            }
            refresh_heads[depth] = -1;
        }
    }

    int select_sparse(MCGSNode& n, float fpu, float exploration) {
        const int first = n.first_edge;
        if (n.frontier_first == -2) {
            n.frontier_first = n.frontier_second = -1;
            for (int j = 0; j < n.edge_count; ++j) {
                const auto& e = edges[first+j];
                if (e.target >= 0) continue;
                if (n.frontier_first < 0 || e.prior > edges[first+n.frontier_first].prior) {
                    n.frontier_second = n.frontier_first;
                    n.frontier_first = j;
                } else if (n.frontier_second < 0 || e.prior > edges[first+n.frontier_second].prior) {
                    n.frontier_second = j;
                }
            }
        }
        float best_score = -std::numeric_limits<float>::infinity();
        int best = -1, fallback = -1, fallback_dist = -1;
        for (int slot : n.linked) {
            const int id = first + slot;
            const auto& e = edges[id];
            const auto& child = nodes[e.target];
            if (child.proven == Proven::Win) {
                if (child.distance > fallback_dist) {
                    fallback = id;
                    fallback_dist = child.distance;
                }
                continue;
            }
            const int flight = virtual_weight * child.in_flight;
            const int effective = e.visits + flight;
            float q = child.visits ? -discount_gamma * child.q : fpu;
            if (flight) q = (q * e.visits - flight) / effective;
            const float score = search_score::edge_score(q, exploration, e.prior, effective);
            if (score > best_score) { best_score = score; best = id; }
        }
        if (n.frontier_first >= 0) {
            const auto cold_score = [&](int j) {
                // Baseline uses a divide by one before the addition. Preserve
                // the rounded product instead of allowing contraction into FMA.
                const volatile float product = exploration * edges[first+j].prior;
                return fpu + product;
            };
            const float top = cold_score(n.frontier_first);
            if (top >= best_score && top > -std::numeric_limits<float>::infinity()) {
                int j = n.frontier_first;
                // Floats can tie even when two distinct priors do not. Only
                // search the prefix if some other frontier score CAN tie.
                if (n.frontier_second >= 0 && cold_score(n.frontier_second) == top) {
                    const int end = best >= 0 && best_score == top ? std::min(j,best-first) : j;
                    for (int k=0; k<end; ++k) if (edges[first+k].target < 0 && cold_score(k) == top) {
                        j = k;
                        break;
                    }
                }
                const int id = first+j;
                if (top > best_score || id < best) best = id;
            }
        }
        return best >= 0 ? best : fallback;
    }

    int select(int index, const std::vector<float>& root_noise,
               std::vector<int>& delta_forced, int root) {
        auto& n = nodes[index];
        const bool noisy = index == root && !root_noise.empty();
        const float total = std::max(1, n.visits - 1);
        const float fpu = search_score::first_play_urgency(n.q, n.explored_prior, noisy);
        const float variance = search_score::variance(n.q2, n.q);
        const float scale = search_score::puct_scale(n.visits, variance);
        const float exploration = search_score::puct_exploration(
            puct, total, scale, total + virtual_weight * n.outgoing_flight);
        if (!noisy && n.priors_finite && std::isfinite(fpu) &&
            std::isfinite(exploration) && exploration >= 0.0f)
            return select_sparse(n, fpu, exploration);
        float best_score = -std::numeric_limits<float>::infinity();
        float best_debt = 0;
        int best = -1, forced_edge = -1;
        int fallback = -1, fallback_dist = -1;
        for (int i = 0; i < n.edge_count; ++i) {
            const int id = n.first_edge + i;
            const auto& edge = edges[id];
            const auto* child = edge.target >= 0 ? &nodes[edge.target] : nullptr;
            if (child && child->proven == Proven::Win) {
                if (child->distance > fallback_dist) {
                    fallback = id;
                    fallback_dist = child->distance;
                }
                continue;
            }
            const float base = noisy ? root_noise[i] : edge.prior;
            const int flight = virtual_weight * (child ? child->in_flight : edge.in_flight);
            const int effective = edge.visits + flight;
            float q = child && child->visits ? -discount_gamma * child->q : fpu;
            if (flight) q = (q * edge.visits - flight) / effective;
            const float score = search_score::edge_score(q, exploration, base, effective);
            if (score > best_score) {
                best_score = score;
                best = id;
            }
            if (noisy && edge.visits && !(child && child->proven != Proven::Unknown)) {
                const float debt = std::floor(std::sqrt(2.0f * base * total)) - effective;
                if (debt > best_debt) {
                    best_debt = debt;
                    forced_edge = id;
                }
            }
        }
        if (forced_edge >= 0 && forced_edge != best) {
            ++delta_forced[forced_edge - n.first_edge];
            return forced_edge;
        }
        return best >= 0 ? best : fallback;
    }

    static std::vector<uint8_t> legal(const FastBoard& board) {
        std::vector<uint8_t> mask(board.size * board.size);
        for (int r = 0; r < board.size; ++r)
            for (int c = 0; c < board.size; ++c) mask[r * board.size + c] = board.board[r][c] == FastBoard::EMPTY;
        return mask;
    }

    GeniusPastimeSolver& tactical_position(const FastBoard& board) {
        if (!tactical_solver || tactical_solver->size() != board.size)
            tactical_solver = std::make_unique<GeniusPastimeSolver>(board.size);
        tactical_solver->set_board_fast(board.board, board.size);
        return *tactical_solver;
    }

    int proof_target(int node, int move) const {
        if (node < 0) return -1;
        const auto& n = nodes[node];
        const auto begin = edges.begin() + n.first_edge;
        const auto end = begin + n.edge_count;
        const auto it = std::lower_bound(begin,end,move,
            [](const MCGSEdge& e,int m) { return e.move < m; });
        return it != end && it->move == move ? it->target : -1;
    }

    // Extract a portable witness from an exact graph win. Every omitted
    // response is justified by an immediate win or a two-endpoint fork.
    std::shared_ptr<gomoku::ProofNode> graph_certificate(const FastBoard& board, int index, int& left) {
        if (index < 0 || left <= 0 || nodes[index].proven != Proven::Win ||
            nodes[index].hash != board.canonical_hash() || nodes[index].proof_move < 0) return {};
        --left;
        const auto& node = nodes[index];
        const int n = board.size, attacker = board.current_player;
        const int move = from_symmetric[n][board.canonical_transform()][node.proof_move];
        if (!board.is_legal(move / n, move % n)) return {};
        FastBoard after = board;
        after.step(move / n, move % n);
        auto proof = std::make_shared<gomoku::ProofNode>();
        proof->my_move = move;
        proof->tag = "graph";
        proof->depth = 1;
        if (after.is_game_over) return after.winner == attacker ? proof : nullptr;
        if (!after.get_instant_win_points(-attacker).empty()) return {};
        const auto wins = after.get_instant_win_points(attacker);
        if (wins.size() >= 2) { proof->depth = 3; return proof; }
        if (wins.size() == 1) proof->default_killer_move = wins.front();
        const int defense_node = proof_target(index, node.proof_move);
        const int defense_frame = after.canonical_transform();
        for (int reply = 0; reply < n * n; ++reply) {
            if (after.board[reply / n][reply % n] || (!wins.empty() && wins.front() != reply)) continue;
            if (left <= 0) return {};
            --left;
            auto next = after;
            next.step(reply / n, reply % n);
            if (next.is_game_over) return {};
            const int target = proof_target(defense_node, to_symmetric[n][defense_frame][reply]);
            auto answer = graph_certificate(next, target, left);
            if (!answer) answer = tactical_position(next).shallow_win(attacker).proof;
            if (!answer) return {};
            proof->depth = std::max(proof->depth, 2 + answer->depth);
            proof->subtree_nodes += answer->subtree_nodes;
            proof->responses.emplace_back(reply, std::move(answer));
        }
        return proof->responses.empty() ? nullptr : proof;
    }

    void retain_graph_certificate(const FastBoard& board, int root) {
        if (root_has_certificate || nodes[root].proven != Proven::Win) return;
        py::gil_scoped_release release;
        int left = 4096;
        if (auto proof = graph_certificate(board, root, left)) {
            continuation.remember(board.board, board.size, board.current_player,
                {gomoku::TSS_WIN, proof->my_move, proof->depth, {}, false, proof});
            root_has_certificate = true;
        }
    }

    Leaf prepare_leaf(int index, const FastBoard& board, bool tactical) {
        Leaf entry{index, board, {}, {}};
        if (board.is_game_over) {
            resolve(index, board.winner == 0 ? Proven::Draw :
                    (board.winner == board.current_player ? Proven::Win : Proven::Loss), 0);
            return entry;
        }
        if (tactical) {
            auto threats = tactical_position(board).get_parallel_candidate_threats(board.current_player, true);
            if (threats.is_immediate_win)
                resolve(index, Proven::Win, threats.immediate_win_depth, threats.immediate_win_move);
            else if (threats.is_immediate_loss)
                resolve(index, Proven::Loss, threats.immediate_loss_depth, threats.immediate_loss_move);
            else {
                // Only a rule-forced block may reduce the full tactical
                // action set; sleeping threes and quiet moves otherwise stay.
                const auto enemy = board.get_instant_win_points(-board.current_player);
                if (enemy.size() == 1) {
                    entry.mask.resize(board.size * board.size);
                    entry.mask[enemy.front()] = 1;
                } else entry.mask = legal(board);
                entry.threats = std::move(threats.feature_planes);
                entry.threats.insert(entry.threats.end(), threats.auxiliary_planes.begin(),
                                     threats.auxiliary_planes.end());
            }
            return entry;
        }

        if (index == last_root && !root_required_replies.empty()) {
            entry.mask = root_required_replies;
            return entry;
        }

        // Rule-complete shortcuts are shared by roots and leaves.
        const auto own = board.get_instant_win_points(board.current_player);
        if (!own.empty()) {
            resolve(index, Proven::Win, 1, own.front());
            return entry;
        }
        const auto enemy = board.get_instant_win_points(-board.current_player);
        if (enemy.size() >= 2) {
            resolve(index, Proven::Loss, 2, enemy.front());
            return entry;
        }
        if (enemy.empty()) entry.mask = legal(board);
        else {
            entry.mask.resize(board.size * board.size);
            entry.mask[enemy.front()] = 1;
        }
        return entry;
    }

    struct PreparedBatch {
        torch::Tensor features;
        torch::Tensor masks;
    };

    PreparedBatch prepare_tensors(const std::vector<Leaf>& batch, int tensor_size, bool tactical) const {
        const int count = (int)batch.size();
        const int n = batch.front().board.size;
        const int offset = (tensor_size - n) / 2;
        const int cells = tensor_size * tensor_size;
        const bool compact = !tactical && compact_main_features;
        const int channels = tactical ? 21 : (compact ? 6 : 10);
        auto features = torch::empty({count, channels, tensor_size, tensor_size}, torch::kFloat32);
        auto masks = tensor_size == n ? torch::empty({count, cells}, torch::kBool)
                                      : torch::zeros({count, cells}, torch::kBool);
        float* feature = features.data_ptr<float>();
        bool* mask = masks.data_ptr<bool>();
        for (int i = 0; i < count; ++i) {
            const auto& leaf = batch[i];
            leaf.board.encode_planes(feature + i * channels * cells, tensor_size, compact);
            if (tactical) {
                const auto copy_planes = [&](int from_ch, int to_ch, int count_ch) {
                    float* to = feature + (i * channels + to_ch) * cells;
                    if (tensor_size == n)
                        std::copy_n(leaf.threats.data() + from_ch*n*n, count_ch*cells, to);
                    else {
                        std::fill_n(to,count_ch*cells,0.0f);
                        for (int ch=0;ch<count_ch;++ch) for (int r=0;r<n;++r)
                            std::copy_n(leaf.threats.data()+(ch+from_ch)*n*n+r*n, n,
                                        to+ch*cells+(r+offset)*tensor_size+offset);
                    }
                };
                copy_planes(0,10,11);
                copy_planes(11,2,4);
            }
            if (tensor_size == n) {
                std::copy(leaf.mask.begin(), leaf.mask.end(), mask + i * cells);
            } else {
                for (int r = 0; r < n; ++r)
                    std::copy_n(leaf.mask.data() + r * n, n,
                                mask + i * cells + (r + offset) * tensor_size + offset);
            }
        }
        return {std::move(features), std::move(masks)};
    }

    void rollback_wave(const std::vector<Trajectory>& paths) {
        for (const auto& path : paths) finish_trajectory(path, false);
    }

    struct GatheredWave {
        std::vector<Trajectory> wave;
        std::vector<Leaf> batch;
        PreparedBatch tensors;
        std::vector<int> delta_forced;
    };

    GatheredWave gather_wave(const FastBoard& board, int root, int remaining, int batch_size,
                             int tensor_size, bool tactical, bool has_callback, int completed_base,
                             const std::vector<float>& root_noise, size_t forced_size) {
        const int n = board.size;
        GatheredWave out;
        out.wave.reserve(batch_size);
        out.batch.reserve(batch_size);
        out.delta_forced.assign(forced_size, 0);
        const auto epoch = next_wave();
        const int limit = std::min(remaining, batch_size * 2);
        for (int i = 0; i < limit && (int)out.batch.size() < batch_size; ++i) {
            auto sim = board.clone();
            int curr = root;
            Trajectory path{{}, root, root};
            while (nodes[curr].expanded && nodes[curr].edge_count &&
                   nodes[curr].proven == Proven::Unknown && !nodes[curr].saturated) {
                const int id = select(curr, root_noise, out.delta_forced, root);
                if (id < 0) break;
                auto& edge = edges[id];
                const int move = from_symmetric[n][sim.canonical_transform()][edge.move];
                sim.step(move / n, move % n);
                if (edge.target < 0) link_edge(curr, id, sim);
                const auto old = curr;
                curr = edge.target;
                ++edge.in_flight;
                ++nodes[old].outgoing_flight;
                ++nodes[curr].in_flight;
                path.edges.push_back(id);
                if (!nodes[curr].expanded) break;
                if (nodes[curr].proven == Proven::Unknown &&
                    nodes[curr].visits > edge.visits + edge.in_flight &&
                    !nodes[curr].extra_parents.empty() &&
                    ((completed_base + i + old) & 15) != 0) {
                    ++skipped_playouts;
                    break;
                }
            }
            path.leaf = curr;
            out.wave.push_back(std::move(path));
            if (!nodes[curr].expanded && !nodes[curr].pending_expansion && nodes[curr].queued_wave != epoch) {
                nodes[curr].queued_wave = epoch;
                auto leaf = prepare_leaf(curr, sim.transformed(sim.canonical_transform()), tactical);
                if (!leaf.mask.empty()) {
                    if (has_callback) out.batch.push_back(std::move(leaf));
                    else expand(leaf.index, leaf.mask, nullptr, 0, nullptr, 1, leaf.complete_actions);
                }
            }
        }
        if (has_callback && !out.batch.empty()) {
            out.tensors = prepare_tensors(out.batch, tensor_size, tactical);
        }
        return out;
    }

    void apply_prediction(const std::vector<Leaf>& batch, const PreparedBatch& tensors,
                          int tensor_size, float blend, const py::object& callback,
                          bool wait_bg = false, bool at_root = false) {
        if (batch.empty()) return;
        const int count = (int)batch.size();
        const int n = batch.front().board.size;
        const int offset = (tensor_size - n) / 2;
        const int cells = tensor_size * tensor_size;

        // The Python tuple must be released while the GIL is still held; a bare
        // py::tuple local would decref after the acquire scope ends.
        torch::Tensor policy, value, tactical_hint;
        {
            py::gil_scoped_acquire acquire;
            try {
                py::tuple result = (py::hasattr(callback, "_tactical_expert")
                    ? callback(tensors.features, tensors.masks, at_root)
                    : callback(tensors.features, tensors.masks)).cast<py::tuple>();
                TORCH_CHECK(result.size() == 2 || result.size() == 3,
                    "MCGS callback must return policy, value and optionally tactical hints");
                if (result.size() == 3) {
                    tactical_hint = result[2].cast<torch::Tensor>().contiguous();
                    TORCH_CHECK(tactical_hint.device().is_cpu() &&
                        tactical_hint.scalar_type() == torch::kFloat32 &&
                        tactical_hint.dim() == 2 && tactical_hint.size(0) == count &&
                        tactical_hint.size(1) == 2, "Invalid tactical hint tensor (expected CPU float32 B x 2)");
                }
                policy = result[0].cast<torch::Tensor>().contiguous();
                value = result[1].cast<torch::Tensor>().contiguous();
            } catch (...) {
                if (wait_bg) wait_bg_worker();
                reset_impl();
                throw;
            }
        }
        // Synchronize the speculative CPU wave before mutating node/edge pools!
        if (wait_bg) wait_bg_worker();

        TORCH_CHECK(policy.device().is_cpu() && value.device().is_cpu() &&
            policy.scalar_type() == torch::kFloat32 && value.scalar_type() == torch::kFloat32,
            "MCGS callback must return CPU float32 policy and value tensors");
        TORCH_CHECK(policy.sizes() == tensors.masks.sizes() && value.numel() == count,
            "MCGS callback returned invalid policy/value shapes");
        const auto* p = policy.data_ptr<float>();
        const auto* v = value.data_ptr<float>();
        std::array<float, 625> raw;
        std::array<float, 625> spatial;
        for (int i = 0; i < count; ++i) {
            const auto& leaf = batch[i];
            TORCH_CHECK(std::isfinite(v[i]) && std::abs(v[i]) <= 1, "MCGS value outside [-1, 1]");
            for (int r = 0; r < n; ++r) {
                for (int c = 0; c < n; ++c) {
                    float prob = p[i * cells + (r + offset) * tensor_size + c + offset];
                    TORCH_CHECK(std::isfinite(prob) && prob >= 0, "MCGS policy must be finite and nonnegative");
                    raw[r * n + c] = prob;
                }
            }
            auto& node = nodes[leaf.index];
            const bool was_expanded = node.expanded;
            if (!was_expanded) {
                if (blend < 1) leaf.board.compute_reachability(spatial.data());
                expand(leaf.index, leaf.mask, raw.data(), v[i], blend < 1 ? spatial.data() : nullptr,
                       blend, leaf.complete_actions);
            }
            if (!tactical_hint.defined() || (!at_root && was_expanded) ||
                node.proven != Proven::Unknown || node.edge_count <= 1) continue;
            const auto* hint = tactical_hint.data_ptr<float>() + i * 2;
            int move = -1;
            if (std::isfinite(hint[0]) && hint[0] >= 0 && hint[0] < cells && std::trunc(hint[0]) == hint[0]) {
                const int t = int(hint[0]), r = t / tensor_size - offset, c = t % tensor_size - offset;
                if (r >= 0 && r < n && c >= 0 && c < n) move = r * n + c;
            }
            int slot = -1;
            for (int j = 0; j < node.edge_count; ++j) {
                const auto& e = edges[node.first_edge + j];
                if (e.move == move && (e.target < 0 || nodes[e.target].proven != Proven::Win)) slot = j;
            }
            const float beta = slot >= 0 && std::isfinite(hint[1])
                ? std::clamp(hint[1], 0.0f, at_root ? 0.25f : 0.10f) : 0.0f;
            if (beta > 0 || node.expert_beta > 0) {
                auto [saved, first_mix] = expert_base_priors.try_emplace(leaf.index);
                auto& base = saved->second;
                if (first_mix) {
                    base.reserve(node.edge_count);
                    for (int j = 0; j < node.edge_count; ++j)
                        base.push_back(edges[node.first_edge + j].prior);
                }
                for (int j = 0; j < node.edge_count; ++j) {
                    auto& e = edges[node.first_edge + j];
                    e.prior = (1.0f - beta) * base[j] + (j == slot ? beta : 0.0f);
                }
                if (beta == 0.0f) expert_base_priors.erase(saved);
                node.expert_beta = beta;
                node.expert_move = beta > 0 ? move : -1;
                node.frontier_first = node.frontier_second = -2;
                refresh(leaf.index);
            }
        }
        evaluations += count;
    }

    Result finish(int root, int size, int transform, float temperature, const std::vector<int>& forced) const {
        const int cells = size * size;
        const auto& n = nodes[root];
        Result result;
        result.probs.resize(cells);
        result.value = n.q;
        int best_visits = -1;
        int most_visited = -1;
        for (int i = 0; i < n.edge_count; ++i) {
            const auto& edge = edges[n.first_edge + i];
            result.moves.push_back(from_symmetric[size][transform][edge.move]);
            result.children.push_back(edge.target);
            if (n.proven == Proven::Unknown && edge.target >= 0 && nodes[edge.target].proven == Proven::Win) continue;
            if (edge.visits > best_visits) {
                best_visits = edge.visits;
                most_visited = i;
            }
        }

        if (n.proven != Proven::Unknown || n.saturated) {
            result.move = n.proof_move < 0 ? -1 : from_symmetric[size][transform][n.proof_move];
            for (int i = 0; i < n.edge_count; ++i)
                if (result.moves[i] == result.move) result.child = result.children[i];
            if (result.move >= 0) result.probs[result.move] = 1;
            return result;
        }
        if (most_visited < 0) {
            if (n.edge_count <= 0) return result;
            // Restricted subspace where every candidate leads to an opponent win:
            // pick the longest-resistance candidate instead of returning move = -1.
            int resist = 0;
            int best_dist = -1;
            for (int i = 0; i < n.edge_count; ++i) {
                const auto& edge = edges[n.first_edge + i];
                const int dist = edge.target >= 0 ? nodes[edge.target].distance : 0;
                if (dist > best_dist || (dist == best_dist && edge.visits > edges[n.first_edge + resist].visits)) {
                    best_dist = dist;
                    resist = i;
                }
            }
            result.move = from_symmetric[size][transform][edges[n.first_edge + resist].move];
            result.child = edges[n.first_edge + resist].target;
            result.probs[result.move] = 1.0f;
            return result;
        }

        int best = most_visited;
        if (temperature < 0.05f && best_visits >= search_score::lcb_root_min_visits) {
            float best_lcb = -std::numeric_limits<float>::infinity();
            for (int i = 0; i < n.edge_count; ++i) {
                const auto& edge = edges[n.first_edge + i];
                if (edge.visits < search_score::lcb_min_candidate_visits(best_visits) || edge.target < 0) continue;
                const auto& child = nodes[edge.target];
                if (child.proven == Proven::Win) continue;
                const float variance = search_score::variance(child.q2, child.q);
                const float lcb = search_score::lower_confidence_bound(-child.q, variance, edge.visits);
                if (lcb > best_lcb) { best_lcb = lcb; best = i; }
            }
        }
        const auto& chosen = edges[n.first_edge + best];
        result.move = from_symmetric[size][transform][chosen.move];
        result.child = chosen.target;
        if (temperature < 0.05f) result.probs[result.move] = 1;
        else {
            float sum = 0;
            for (int i = 0; i < n.edge_count; ++i) {
                const auto& edge = edges[n.first_edge + i];
                if (edge.target >= 0 && nodes[edge.target].proven == Proven::Win) continue;
                const int visits = edge.visits - (i != most_visited && !forced.empty() ? forced[i] : 0);
                const float mass = best_visits == 0 ? edge.prior :
                    std::pow(float(std::max(0, visits)) / best_visits, 1.0f / temperature);
                sum += result.probs[from_symmetric[size][transform][edge.move]] = mass;
            }
            if (sum > 0) for (auto& p : result.probs) p /= sum;
            else result.probs[result.move] = 1;
        }
        return result;
    }

    struct CancelRollback {
        FastMCGSEngine& engine;
        const bool enabled;
        const int exceptions = std::uncaught_exceptions();
        ~CancelRollback() {
            if (enabled && std::uncaught_exceptions() > exceptions)
                engine.reset_impl(); // Keep independently verified continuations.
        }
    };

    Result run(const FastBoard& board, int root, int simulations, float temperature, int tensor_size,
               const py::object& callback, int batch_size, float blend, bool tactical,
               bool noise, float alpha, float epsilon, const SearchCancellation& stop) {
        const int n = board.size;
        const int root_transform = board.canonical_transform();
        const bool has_callback = !callback.is_none();
        thread_local std::mt19937 random(std::random_device{}());
        std::vector<float> root_noise;
        std::vector<int> forced;
        const bool expert_root = !tactical && has_callback && py::hasattr(callback, "_tactical_expert");

        {
            py::gil_scoped_release release;
            if (!nodes[root].expanded || (expert_root && nodes[root].proven == Proven::Unknown &&
                                            nodes[root].edge_count > 1)) {
                auto leaf = prepare_leaf(root, board.transformed(root_transform), tactical);
                if (!leaf.mask.empty()) {
                    if (has_callback) {
                        std::vector<Leaf> single;
                        single.push_back(std::move(leaf));
                        auto tensors = prepare_tensors(single, tensor_size, tactical);
                        apply_prediction(single, tensors, tensor_size, blend, callback, false, true);
                    } else {
                        expand(leaf.index, leaf.mask, nullptr, 0, nullptr, 1, leaf.complete_actions);
                    }
                }
            }
            stop.check();
            if (noise && nodes[root].edge_count > 1 && nodes[root].proven == Proven::Unknown) {
                root_noise.resize(nodes[root].edge_count);
                forced.resize(root_noise.size());
                std::gamma_distribution<float> gamma(alpha, 1.0f);
                for (auto& part : root_noise) part = gamma(random);
                const float sum = std::accumulate(root_noise.begin(), root_noise.end(), 0.0f);
                if (sum > 0) {
                    for (int i = 0; i < (int)root_noise.size(); ++i)
                        root_noise[i] = (1 - epsilon) * edges[nodes[root].first_edge + i].prior +
                                        epsilon * root_noise[i] / sum;
                } else {
                    root_noise.clear();
                    forced.clear();
                }
            }

            // Double-Buffered Asynchronous Wave Pipeline (CPU traversal overlaps GPU forward)
            int completed = 0;
            std::optional<GatheredWave> current;
            while (completed < simulations && nodes[root].proven == Proven::Unknown && !nodes[root].saturated &&
                   nodes[root].edge_count) {
                stop.check();
                if (!current.has_value()) {
                    current = gather_wave(board, root, simulations - completed, batch_size,
                                          tensor_size, tactical, has_callback, completed,
                                          root_noise, forced.size());
                }
                if (current->wave.empty()) break;
                stop.check();

                const int projected_done = completed + (int)current->wave.size();
                GatheredWave spec;
                std::exception_ptr bg_err;
                // Only overlap when GPU callback is active and more simulations remain
                const bool launch_next = has_callback && !current->batch.empty() &&
                                         projected_done < simulations && !tactical;
                if (launch_next) {
                    for (const auto& leaf : current->batch) nodes[leaf.index].pending_expansion = true;
                    submit_bg_worker([&]() {
                        try {
                            spec = gather_wave(board, root, simulations - projected_done, batch_size,
                                               tensor_size, tactical, has_callback, projected_done,
                                               root_noise, forced.size());
                        } catch (...) {
                            bg_err = std::current_exception();
                        }
                    });
                }

                try {
                    apply_prediction(current->batch, current->tensors, tensor_size, blend, callback, launch_next);
                    if (bg_err) std::rethrow_exception(bg_err);
                    // apply_prediction has joined the speculative worker.
                    stop.check();
                } catch (...) {
                    if (launch_next) wait_bg_worker();
                    reset_impl();
                    throw;
                }
                for (const auto& leaf : current->batch) nodes[leaf.index].pending_expansion = false;
                update_wave(current->wave);
                // Credits only become real when the wave is committed; a discarded
                // speculative wave must not leave forced-playout debt behind.
                for (size_t i = 0; i < forced.size(); ++i) forced[i] += current->delta_forced[i];
                completed += (int)current->wave.size();

                if (launch_next) {
                    if (completed >= simulations || nodes[root].proven != Proven::Unknown || nodes[root].saturated) {
                        rollback_wave(spec.wave);
                        current.reset();
                    } else {
                        current = std::move(spec);
                    }
                } else {
                    current.reset();
                }
            }
            if (current.has_value()) rollback_wave(current->wave);
        }
        return finish(root, n, root_transform, temperature, forced);
    }

public:
    int prepare_root(const FastBoard& board, int tensor_size, float blend, int reuse_root = -1) {
        const auto hash = board.canonical_hash();
        const auto identity = state_identity(board);
        int root = -1;
        if (feature_size == tensor_size && previous_blend == blend) {
            if (reuse_root >= 0 && reuse_root < int(nodes.size()) &&
                nodes[reuse_root].hash == hash && identities[reuse_root] == identity)
                root = reuse_root;
            else if ((root = find_state(hash, identity)) >= 0) ++transpositions;
        }
        if (root < 0) {
            reset_impl();
            root = state(board);
        }
        if ((root != last_root && edges.size() >= 250000) || edges.size() >= 2000000) compact(root);
        if (edges.size() >= 2000000) {
            reset_impl();
            root = state(board);
        }
        root_required_replies.clear();
        root_proof_carried = false;
        root_has_certificate = false;
        gomoku::TSSResult carried;
        {
            py::gil_scoped_release release;
            carried = continuation.resume(board.board, board.size, board.current_player);
        }
        if (carried.status == gomoku::TSS_WIN) {
            const int frame = board.canonical_transform();
            const int move = to_symmetric[board.size][frame][carried.best_move];
            if (nodes[root].expanded && (nodes[root].proven != Proven::Win || nodes[root].proof_move != move)) {
                reset_impl();
                root = state(board);
            }
            if (!nodes[root].expanded) resolve(root, Proven::Win, carried.depth, move);
            nodes[root].root_tactics_checked = true;
            root_proof_carried = true;
            root_has_certificate = true;
        } else if (board.occupied_count >= 3 && (!nodes[root].root_tactics_checked || !nodes[root].expanded) &&
                   nodes[root].proven == Proven::Unknown) {
            gomoku::RootTactics tactics;
            bool fresh_certificate = false;
            {
                py::gil_scoped_release release;
                const auto frame = board.canonical_transform();
                const auto canonical = board.transformed(frame);
                auto& solver = tactical_position(canonical);
                tactics = solver.root_tactics(board.current_player);
                if (root_proof_ms > 0.0 && (tactics.status == gomoku::TSS_WIN ||
                    (tactics.status == gomoku::TSS_NONE && tactics.sharp))) {
                    solver.set_board_fast(board.board, board.size);
                    const auto proof = tactics.status == gomoku::TSS_WIN ? solver.shallow_win(board.current_player) :
                        solver.solve(board.current_player, root_proof_ms);
                    if (proof.status == gomoku::TSS_WIN || proof.status == gomoku::TSS_LOSS) {
                        tactics.status = proof.status;
                        tactics.move = proof.best_move >= 0 ? to_symmetric[board.size][frame][proof.best_move] : -1;
                        tactics.depth = proof.depth;
                        continuation.remember(board.board, board.size, board.current_player, proof);
                        fresh_certificate = proof.status == gomoku::TSS_WIN && bool(proof.proof);
                    }
                }
            }
            if (tactics.status != gomoku::TSS_NONE || !tactics.required_replies.empty()) {
                // An already expanded descendant may contain disproved replies.
                // Its incoming graph cannot retain an incompatible root action set.
                if (nodes[root].expanded) {
                    reset_impl();
                    root = state(board);
                }
                if (tactics.status != gomoku::TSS_NONE) {
                    if (tactics.move < 0 && !board.is_game_over) {
                        const auto canon = board.transformed(board.canonical_transform());
                        const auto available = legal(canon);
                        const auto first = std::find(available.begin(), available.end(), uint8_t(1));
                        if (first != available.end()) tactics.move = int(first - available.begin());
                    }
                    resolve(root, tactics.status == gomoku::TSS_WIN ? Proven::Win : Proven::Loss,
                            tactics.depth, tactics.move);
                } else {
                    root_required_replies.resize(board.size * board.size);
                    for (const int m : tactics.required_replies) root_required_replies[m] = 1;
                }
            }
            nodes[root].root_tactics_checked = true;
            root_has_certificate = fresh_certificate;
        }
        feature_size = tensor_size;
        previous_blend = blend;
        last_root = root;
        last_size = board.size;
        last_transform = board.canonical_transform();
        return root;
    }

    // Gumbel AlphaZero Root Planning (Danihelka et al., ICLR 2022) for low-sim monotone policy improvement
    py::tuple search_gumbel(FastBoard& board, int simulations, int max_considered, int tensor_size,
                            py::function callback, float c_visit = 50.0f, float c_scale = 0.1f,
                            float blend = 1.0f, int batch = 16,
                            const py::object& should_stop = py::none()) {
        auto lock = acquire();
        const SearchCancellation stop(should_stop);
        stop.check();
        const CancelRollback on_cancel{*this, bool(stop)};
        check(board, simulations, 1.0f, batch);
        TORCH_CHECK(max_considered >= 2, "Gumbel max_considered must be >= 2");
        TORCH_CHECK(tensor_size >= board.size && tensor_size <= 25, "Invalid feature size");
        TORCH_CHECK(std::isfinite(blend) && blend >= 0 && blend <= 1, "Invalid prior blend");
        const int n = board.size;
        const int root = prepare_root(board, tensor_size, blend);

        std::vector<float> improved_probs(n * n, 0.0f);
        int chosen_move = -1;
        float root_val = 0.0f;
        const bool expert_root = py::hasattr(callback, "_tactical_expert");

        {
            py::gil_scoped_release release;
            const bool reconsider = expert_root && nodes[root].proven == Proven::Unknown && nodes[root].edge_count > 1;
            const auto root_leaf = nodes[root].expanded && !reconsider ? Leaf{root, board, {}, {}}
                : prepare_leaf(root, board.transformed(last_transform), false);
            if (!root_leaf.mask.empty()) {
                std::vector<Leaf> single;
                single.push_back(root_leaf);
                auto tensors = prepare_tensors(single, tensor_size, false);
                apply_prediction(single, tensors, tensor_size, blend, callback, false, true);
            }

            stop.check();
            // Expanding descendants may relocate nodes and edges. Snapshot only
            // the fixed root edge span and baseline evaluation, never the
            // entire node (including its owning linked/parent containers).
            const int root_first_edge = nodes[root].first_edge;
            const int root_edge_count = nodes[root].edge_count;
            const float root_evaluation = nodes[root].evaluation;
            root_val = nodes[root].q;
            if (nodes[root].proven != Proven::Unknown) {
                const int proof_move = nodes[root].proof_move;
                chosen_move = proof_move < 0 ? -1 : from_symmetric[n][last_transform][proof_move];
                if (chosen_move >= 0) improved_probs[chosen_move] = 1.0f;
            } else if (root_edge_count == 1 && simulations > 0) {
                // The legal reply is fixed; its continuation can still
                // prove a win or loss and must receive the requested search.
                py::gil_scoped_acquire acquire;
                auto continuation = run(board, root, simulations, 1.0f, tensor_size,
                                        callback, batch, blend, false, false, 0.0f, 0.0f, stop);
                improved_probs = std::move(continuation.probs);
                chosen_move = continuation.move;
                root_val = continuation.value;
            } else if (root_edge_count > 0) {
                const int sim_cap = simulations >= 2 ? std::max(2, simulations / 2) : 1;
                const auto next_round = [](int count) { return count > 2 ? (count + 1) / 2 : 1; };
                const auto minimum_sims = [&](int count) {
                    int64_t total = 0;
                    for (; count > 1; count = next_round(count)) total += count;
                    return total;
                };
                int m = std::min({max_considered, root_edge_count, sim_cap});
                while (minimum_sims(m) > simulations) --m;
                thread_local std::mt19937 rng(std::random_device{}());
                std::uniform_real_distribution<float> uni(1e-6f, 1.0f - 1e-6f);

                // 1. Gumbel-Top-m sampling at root
                std::vector<float> logits(root_edge_count);
                std::vector<float> gumbels(root_edge_count);
                std::vector<int> active;
                active.reserve(root_edge_count);
                const auto refuted = [&](int i) {
                    const int target = edges[root_first_edge + i].target;
                    return target >= 0 && nodes[target].proven == Proven::Win;
                };
                for (int i = 0; i < root_edge_count; ++i) {
                    const float p = std::max(1e-7f, edges[root_first_edge + i].prior);
                    logits[i] = std::log(p);
                    gumbels[i] = -std::log(-std::log(uni(rng)));
                    if (!refuted(i)) active.push_back(i);
                }
                m = std::min<int>(m, active.size());
                std::partial_sort(active.begin(), active.begin() + m, active.end(),
                    [&](int a, int b) { return (logits[a] + gumbels[a]) > (logits[b] + gumbels[b]); });
                if (m > 0 && nodes[root].expert_beta > 0.10f) {
                    const auto favorite = std::find_if(active.begin(), active.end(), [&](int i) {
                        return edges[root_first_edge + i].move == nodes[root].expert_move;
                    });
                    if (favorite != active.end() && favorite >= active.begin() + m)
                        std::iter_swap(favorite, active.begin() + m - 1);
                }
                active.resize(m);

                // 2. Sequential Halving across ceil(log2(m)) phases
                const int phases = m <= 1 ? 0 : (int)std::ceil(std::log2((double)m));
                int remaining_sims = simulations;
                std::vector<float> no_noise;
                std::vector<int> no_forced;

                for (int phase = 0; remaining_sims > 0 && !active.empty() &&
                     nodes[root].proven == Proven::Unknown; ++phase) {
                    const int current_m = int(active.size());
                    const bool halve = phase < phases && current_m > 1;
                    // Even a single selected action has a continuation to
                    // evaluate. Spend any rounding remainder on the winner.
                    int per_action = remaining_sims / current_m + (remaining_sims % current_m != 0);
                    if (halve) {
                        const auto reserve = minimum_sims(next_round(current_m));
                        const int phase_cap = std::max(1, int((remaining_sims - reserve) / current_m));
                        per_action = std::min(phase_cap, std::max(1, remaining_sims / (phases - phase) / current_m));
                    }
                    for (int rep = 0; rep < per_action && remaining_sims > 0 &&
                         nodes[root].proven == Proven::Unknown; ++rep) {
                        stop.check();
                        std::vector<Trajectory> wave;
                        std::vector<Leaf> batch_leaves;
                        const auto epoch = next_wave();
                        for (int idx_in_root : active) {
                            if (remaining_sims <= 0) break;
                            if ((remaining_sims & 31) == 0) stop.check();
                            if (refuted(idx_in_root)) continue;
                            const int edge_id = root_first_edge + idx_in_root;
                            auto sim = board.clone();
                            int curr = root;
                            Trajectory path{{}, root, root};

                            auto& root_edge = edges[edge_id];
                            const int first_mv = from_symmetric[n][sim.canonical_transform()][root_edge.move];
                            sim.step(first_mv / n, first_mv % n);
                            if (root_edge.target < 0) link_edge(root, edge_id, sim);
                            curr = root_edge.target;
                            ++root_edge.in_flight;
                            ++nodes[root].outgoing_flight;
                            ++nodes[curr].in_flight;
                            path.edges.push_back(edge_id);

                            while (nodes[curr].expanded && nodes[curr].edge_count &&
                                   nodes[curr].proven == Proven::Unknown && !nodes[curr].saturated) {
                                const int id = select(curr, no_noise, no_forced, -1);
                                if (id < 0) break;
                                auto& e = edges[id];
                                const int mv = from_symmetric[n][sim.canonical_transform()][e.move];
                                sim.step(mv / n, mv % n);
                                if (e.target < 0) link_edge(curr, id, sim);
                                ++nodes[curr].outgoing_flight;
                                curr = e.target;
                                ++e.in_flight;
                                ++nodes[curr].in_flight;
                                path.edges.push_back(id);
                                if (!nodes[curr].expanded) break;
                            }
                            path.leaf = curr;
                            wave.push_back(std::move(path));
                            if (!nodes[curr].expanded && nodes[curr].queued_wave != epoch) {
                                nodes[curr].queued_wave = epoch;
                                auto leaf = prepare_leaf(curr, sim.transformed(sim.canonical_transform()), false);
                                if (!leaf.mask.empty()) batch_leaves.push_back(std::move(leaf));
                            }
                            --remaining_sims;
                        }
                        try {
                            for (size_t first = 0; first < batch_leaves.size(); first += batch) {
                                stop.check();
                                const size_t last = std::min(first + batch, batch_leaves.size());
                                std::vector<Leaf> chunk(
                                    std::make_move_iterator(batch_leaves.begin() + first),
                                    std::make_move_iterator(batch_leaves.begin() + last));
                                auto tensors = prepare_tensors(chunk, tensor_size, false);
                                apply_prediction(chunk, tensors, tensor_size, blend, callback);
                            }
                            stop.check();
                        } catch (...) {
                            reset_impl();
                            throw;
                        }
                        update_wave(wave);
                    }

                    // Halve active set by (gumbel + logit + sigma(q))
                    int max_n = 0;
                    for (int i = 0; i < root_edge_count; ++i)
                        max_n = std::max(max_n, edges[root_first_edge + i].visits);
                    const float sigma_scale = (c_visit + float(max_n)) * c_scale;
                    auto score_action = [&](int i) {
                        const auto& e = edges[root_first_edge + i];
                        const float q = (e.target >= 0 && nodes[e.target].visits > 0)
                            ? -discount_gamma * nodes[e.target].q : root_evaluation;
                        return gumbels[i] + logits[i] + sigma_scale * (0.5f * (q + 1.0f));
                    };
                    std::erase_if(active, refuted);
                    if (active.empty() && remaining_sims > 0 && nodes[root].proven == Proven::Unknown) {
                        int alternative = -1;
                        for (int i = 0; i < root_edge_count; ++i)
                            if (!refuted(i) && (alternative < 0 || score_action(i) > score_action(alternative)))
                                alternative = i;
                        if (alternative >= 0) active.push_back(alternative);
                    }
                    std::sort(active.begin(), active.end(),
                        [&](int a, int b) { return score_action(a) > score_action(b); });
                    if (halve) active.resize(std::min<int>(active.size(), next_round(current_m)));
                }

                if (nodes[root].proven != Proven::Unknown) {
                    const int proof_move = nodes[root].proof_move;
                    chosen_move = proof_move < 0 ? -1 : from_symmetric[n][last_transform][proof_move];
                    if (chosen_move >= 0) improved_probs[chosen_move] = 1.0f;
                    root_val = nodes[root].q;
                } else {
                // 3. Complete unvisited Q and score labels with the same
                // teacher-free prior. The teacher still controls exploration.
                const auto saved = expert_base_priors.find(root);
                const auto base_prior = [&](int i) {
                    return saved == expert_base_priors.end()
                        ? edges[root_first_edge + i].prior : saved->second[i];
                };
                const auto live = std::find_if_not(active.begin(), active.end(), refuted);
                const bool needs_fallback = live == active.end();
                float search_p_sum = 0.0f, search_pq_sum = 0.0f;
                float visited_p_sum = 0.0f;
                float visited_pq_sum = 0.0f;
                int total_n = 0;
                int max_n = 0;
                for (int i = 0; i < root_edge_count; ++i) {
                    const auto& e = edges[root_first_edge + i];
                    total_n += e.visits;
                    max_n = std::max(max_n, e.visits);
                    if (e.visits > 0 && e.target >= 0) {
                        const float q = -discount_gamma * nodes[e.target].q;
                        const float p = base_prior(i);
                        visited_p_sum += p;
                        visited_pq_sum += p * q;
                        if (needs_fallback) {
                            search_p_sum += e.prior;
                            search_pq_sum += e.prior * q;
                        }
                    }
                }
                const float v_mix = (root_evaluation + (visited_p_sum > 1e-6f
                    ? (float(total_n) * visited_pq_sum / visited_p_sum) : 0.0f)) / float(1 + total_n);
                const float sigma_scale = (c_visit + float(max_n)) * c_scale;

                std::vector<float> improved_logits(root_edge_count, -std::numeric_limits<float>::infinity());
                float max_l = -std::numeric_limits<float>::infinity();
                int fallback = -1;
                float fallback_score = -std::numeric_limits<float>::infinity();
                const float fallback_v = (root_evaluation + (search_p_sum > 1e-6f
                    ? float(total_n) * search_pq_sum / search_p_sum : 0.0f)) / float(1 + total_n);
                for (int i = 0; i < root_edge_count; ++i) {
                    if (refuted(i)) continue;
                    const auto& e = edges[root_first_edge + i];
                    const float q = (e.visits > 0 && e.target >= 0)
                        ? -discount_gamma * nodes[e.target].q : v_mix;
                    improved_logits[i] = std::log(std::max(1e-7f, base_prior(i)))
                        + sigma_scale * (0.5f * (q + 1.0f));
                    max_l = std::max(max_l, improved_logits[i]);
                    if (needs_fallback) {
                        // Keep the emergency move choice independent of label scoring.
                        const float p = e.visits > 0 ? e.prior : base_prior(i);
                        const float value = (e.visits > 0 && e.target >= 0) ? q : fallback_v;
                        const float score = std::log(std::max(1e-7f, p))
                            + sigma_scale * (0.5f * (value + 1.0f)) + gumbels[i];
                        if (fallback < 0 || score > fallback_score) {
                            fallback = i;
                            fallback_score = score;
                        }
                    }
                }
                float sum_exp = 0.0f;
                for (int i = 0; i < root_edge_count; ++i) {
                    if (refuted(i)) continue;
                    const float w = std::exp(improved_logits[i] - max_l);
                    improved_probs[from_symmetric[n][last_transform][edges[root_first_edge + i].move]] = w;
                    sum_exp += w;
                }
                if (sum_exp > 0.0f) {
                    for (auto& p : improved_probs) p /= sum_exp;
                }
                const int chosen = needs_fallback ? fallback : *live;
                if (chosen >= 0)
                    chosen_move = from_symmetric[n][last_transform][edges[root_first_edge + chosen].move];
                root_val = nodes[root].q;
                }
            }
        }
        stop.check();
        retain_graph_certificate(board, root);
        stop.check();
        if (chosen_move >= 0) trace_variation(board, root, chosen_move);
        return py::make_tuple(array(improved_probs), root_val, chosen_move);
    }


    void trace_variation(const FastBoard& board, int root, int root_move) {
        principal_variation.clear();
        auto sim = board.clone();
        const int n = sim.size;
        int node_id = root;
        while (node_id >= 0 && !sim.is_game_over && principal_variation.size() < 32) {
            const auto& node = nodes[node_id];
            const int transform = sim.canonical_transform();
            int move = node.proof_move;
            int target = -1;
            int best_visits = -1;
            for (int j = 0; j < node.edge_count; ++j) {
                const auto& edge = edges[node.first_edge + j];
                if (node_id == root || node.proof_move >= 0) {
                    const int expected = node_id == root ? to_symmetric[n][transform][root_move] : node.proof_move;
                    if (edge.move != expected) continue;
                } else if (edge.visits <= best_visits ||
                           (edge.target >= 0 && nodes[edge.target].proven == Proven::Win)) continue;
                best_visits = edge.visits;
                move = edge.move;
                target = edge.target;
            }
            if (move < 0) break;
            const int actual = from_symmetric[n][transform][move];
            principal_variation.push_back(actual);
            sim.step(actual / n, actual % n);
            node_id = target;
        }
    }

    static py::array_t<float> array(const std::vector<float>& values) {
        py::array_t<float> result(values.size());
        std::memcpy(result.mutable_data(), values.data(), values.size() * sizeof(float));
        return result;
    }

    static void check(const FastBoard& board, int simulations, float temperature, int batch) {
        TORCH_CHECK(!board.is_game_over, "Cannot search a finished game");
        TORCH_CHECK(simulations > 0 && batch > 0 && batch <= 4096, "Invalid MCGS search budget");
        TORCH_CHECK(std::isfinite(temperature) && temperature >= 0, "Invalid MCGS temperature");
    }

public:
    float discount_gamma;
    double root_proof_ms;
    const bool compact_main_features;

    FastMCGSEngine(float puct = 1.5f, int virtual_loss = 3, float discount_gamma = 1.0f,
                   double root_proof_ms = 0.0, bool compact_main_features = false)
        : puct(puct), virtual_weight(virtual_loss), discount_gamma(discount_gamma),
          root_proof_ms(root_proof_ms), compact_main_features(compact_main_features) {
        TORCH_CHECK(std::isfinite(puct) && puct > 0 && virtual_loss >= 0 && virtual_loss <= 128, "Invalid PUCT configuration");
        TORCH_CHECK(std::isfinite(discount_gamma) && discount_gamma > 0 && discount_gamma <= 1, "Invalid MCGS discount");
        TORCH_CHECK(std::isfinite(root_proof_ms) && root_proof_ms >= 0.0 && root_proof_ms <= 1000.0,
                    "Invalid MCGS root proof budget");
        nodes.reserve(2048);
        edges.reserve(32768);
        states.reserve(2048);
        identities.reserve(2048);
    }

    FastMCGSEngine(const FastMCGSEngine&) = delete;
    FastMCGSEngine& operator=(const FastMCGSEngine&) = delete;

    ~FastMCGSEngine() {
        if (bg_thread.joinable()) {
            { std::lock_guard lock(bg_mtx); bg_stop = true; }
            bg_cv.notify_one();
            bg_thread.join();
        }
    }

private:
    void reset_impl() {
        identities.clear();
        root_required_replies.clear();
        root_proof_carried = false;
        root_has_certificate = false;

        nodes.clear();
        edges.clear();
        states.clear();
        expert_base_priors.clear();
        last_root = -1;
        feature_size = 0;
        transpositions = skipped_playouts = evaluations = 0;
        principal_variation.clear();
    }

public:
    void reset(bool keep_proofs = false) {
        auto lock = acquire();
        reset_impl();
        if (!keep_proofs) continuation.clear();
    }

    void clear_transposition_table() { reset(); }

    int follow_win(const FastBoard& board) {
        auto lock = acquire();
        py::gil_scoped_release release;
        return continuation.resume(board.board, board.size, board.current_player).best_move;
    }

    void set_discount(float value) {
        auto lock = acquire();
        TORCH_CHECK(std::isfinite(value) && value > 0 && value <= 1, "Invalid MCGS discount");
        discount_gamma = value;
        reset_impl();
    }

    py::dict stats() const {
        auto lock = acquire();
        py::dict out;
        out["nodes"] = nodes.size();
        out["edges"] = edges.size();
        out["transpositions"] = transpositions;
        out["skipped_playouts"] = skipped_playouts;
        out["evaluations"] = evaluations;
        out["pv"] = principal_variation;
        out["in_flight"] = std::accumulate(nodes.begin(), nodes.end(), 0,
            [](int total, const MCGSNode& node) { return total + node.in_flight; });
        if (last_root >= 0) {
            const auto& root = nodes[last_root];
            out["root_visits"] = root.visits;
            out["root_value"] = root.q;
            out["root_evaluation"] = root.evaluation;
            out["proven"] = static_cast<int>(root.proven);
            out["proof_carried"] = root_proof_carried;
            out["proof_available"] = root_has_certificate;
            out["end_in_ply"] = root.distance;
            std::vector<int> moves, visits, child_visits;
            std::vector<float> priors, values;
            for (int i = root.first_edge; i < root.first_edge + root.edge_count; ++i) {
                const auto& edge = edges[i];
                moves.push_back(from_symmetric[last_size][last_transform][edge.move]);
                visits.push_back(edge.visits);
                priors.push_back(edge.prior);
                child_visits.push_back(edge.target >= 0 ? nodes[edge.target].visits : 0);
                values.push_back(edge.target >= 0 ? -nodes[edge.target].q : root.q);
            }
            out["moves"] = moves;
            out["edge_visits"] = visits;
            out["child_visits"] = child_visits;
            out["priors"] = priors;
            out["values"] = values;
        }
        return out;
    }

    py::tuple search(FastBoard& board, int simulations, float temperature, bool noise, float alpha,
                     float epsilon, int tensor_size, py::function callback, int reuse_root,
                     float blend, int batch, const py::object& should_stop = py::none()) {
        auto lock = acquire();
        const SearchCancellation stop(should_stop);
        stop.check();
        const CancelRollback on_cancel{*this, bool(stop)};
        check(board, simulations, temperature, batch);
        TORCH_CHECK(tensor_size >= board.size && tensor_size <= 25, "Invalid MCGS feature size");
        TORCH_CHECK(std::isfinite(blend) && blend >= 0 && blend <= 1, "Invalid prior blend");
        TORCH_CHECK(!noise || (std::isfinite(alpha) && alpha > 0 &&
                    std::isfinite(epsilon) && epsilon >= 0 && epsilon <= 1), "Invalid Dirichlet parameters");
        const int root = prepare_root(board, tensor_size, blend, reuse_root);
        stop.check();
        const auto result = run(board, root, simulations, temperature, tensor_size, callback, batch,
                                blend, false, noise, alpha, epsilon, stop);
        stop.check();
        retain_graph_certificate(board, root);
        stop.check();
        if (result.move >= 0) trace_variation(board, root, result.move);
        return py::make_tuple(array(result.probs), result.value, result.move, result.child,
                              result.moves, result.children);
    }

    py::tuple search_subspace(FastBoard& board, int simulations, float temperature,
             py::array_t<uint8_t, py::array::c_style | py::array::forcecast> cand_mask,
             py::array_t<float, py::array::c_style | py::array::forcecast> prior,
             int batch, const py::object& callback, float root_value,
             const py::object& should_stop = py::none(), bool root_exploration = false,
             float prior_blend = 1.0f) {
        auto lock = acquire();
        const SearchCancellation stop(should_stop);
        stop.check();
        const CancelRollback on_cancel{*this, bool(stop)};
        check(board, simulations, temperature, batch);
        const int cells = board.size * board.size;
        TORCH_CHECK(cand_mask.size() == cells && prior.size() == cells, "Invalid tactical search array shape");
        reset_impl();  // The supplied root mask and prior define this independent search.
        const int root = last_root = state(board);
        last_size = board.size;
        last_transform = board.canonical_transform();
        const auto canonical = board.transformed(last_transform);
        auto mask = legal(canonical);
        std::vector<float> canonical_prior(cells);
        for (int i = 0; i < cells; ++i) {
            const int original = from_symmetric[last_size][last_transform][i];
            mask[i] &= cand_mask.data()[original] != 0;
            TORCH_CHECK(std::isfinite(prior.data()[original]) && prior.data()[original] >= 0, "Invalid tactical prior");
            canonical_prior[i] = prior.data()[original];
        }
        TORCH_CHECK(std::isfinite(root_value) && std::abs(root_value) <= 1, "Illegal root value");
        TORCH_CHECK(std::isfinite(prior_blend) && prior_blend >= 0 && prior_blend <= 1,
                    "Illegal tactical root prior blend");
        const int cand_count = (int)std::count(mask.begin(), mask.end(), uint8_t(1));
        gomoku::RootTactics tactics;
        if (board.occupied_count >= 3) {
            py::gil_scoped_release release;
            tactics = tactical_position(canonical).root_tactics(board.current_player);
        }
        if (tactics.status == gomoku::TSS_WIN && tactics.move >= 0 && mask[tactics.move]) {
            resolve(root, Proven::Win, tactics.depth, tactics.move);
        } else if (tactics.status == gomoku::TSS_LOSS && cand_count > 0) {
            const int move = tactics.move >= 0 && mask[tactics.move] ? tactics.move :
                int(std::find(mask.begin(), mask.end(), uint8_t(1)) - mask.begin());
            resolve(root, Proven::Loss, tactics.depth, move);
        } else {
            bool complete_actions = cand_count == cells - board.occupied_count;
            if (!tactics.required_replies.empty()) {
                std::vector<uint8_t> defenses(cells);
                int defended = 0;
                for (const int m : tactics.required_replies) {
                    defenses[m] = mask[m];
                    defended += defenses[m];
                }
                if (defended > 0) {
                    complete_actions = defended == int(tactics.required_replies.size());
                    mask = std::move(defenses);
                }
            }
            std::array<float, 625> spatial;
            if (prior_blend < 1.0f) {
                canonical.compute_reachability(spatial.data());
                float nn_mass = 0, spatial_mass = 0;
                int legal_n = 0;
                for (int i = 0; i < cells; ++i) if (mask[i]) {
                    nn_mass += canonical_prior[i];
                    spatial_mass += spatial[i];
                    ++legal_n;
                }
                if (legal_n != 0) {
                    const float uniform = 1.0f / legal_n;
                    for (int i = 0; i < cells; ++i) if (mask[i]) {
                        canonical_prior[i] = nn_mass > 0 ? canonical_prior[i] / nn_mass : uniform;
                        // Keep a positive floor, even for moves outside every
                        // live five-window. This prior must never prune moves.
                        spatial[i] = spatial_mass > 0 ?
                            0.85f * spatial[i] / spatial_mass + 0.15f * uniform : uniform;
                    }
                }
            }
            expand(root, mask, canonical_prior.data(), root_value,
                   prior_blend < 1.0f ? spatial.data() : nullptr, prior_blend, complete_actions);
        }
        stop.check();
        // Scale concentration by the actual number of retained root moves.
        // run() adds noise before visit allocation, and skips solved/forced roots.
        const float alpha = 10.0f / std::max(1, int(nodes[root].edge_count));
        const auto result = run(board, root, simulations, temperature, board.size, callback,
                                batch, 1, true, root_exploration, alpha, 0.20f, stop);
        stop.check();
        retain_graph_certificate(board, root);
        stop.check();
        if (result.move >= 0) trace_variation(board, root, result.move);
        return py::make_tuple(array(result.probs), result.value, result.move);
    }

    int root_proof() const {
        auto lock = acquire();
        return last_root < 0 ? int(Proven::Unknown) : int(nodes[last_root].proven);
    }
};

PYBIND11_MODULE(mcgs_fast_ext, m) {
    m.attr("TACTICAL_EXPERT_ABI") = 1;
    py::register_local_exception<SearchCancelled>(m, "SearchCancelled", PyExc_RuntimeError);
    py::class_<FastBoard>(m, "FastBoard", py::module_local())
        .def(py::init<int>(), py::arg("size") = 15)
        .def("reset", &FastBoard::reset, py::arg("size") = 15)
        .def("clone", &FastBoard::clone)
        .def("step", &FastBoard::step)
        .def("undo", &FastBoard::undo)
        .def("set_stone", &FastBoard::set_stone)
        .def("set_board", &FastBoard::set_board, py::arg("board_array"), py::arg("current_player"), py::arg("history") = std::vector<int>())
        .def("set_current_player", &FastBoard::set_current_player)
        .def("is_legal", &FastBoard::is_legal)
        .def("check_win_at", &FastBoard::check_win_at)
        .def("get_instant_win_points", &FastBoard::get_instant_win_points, py::arg("player"))
        .def_readonly("size", &FastBoard::size)
        .def_readonly("current_player", &FastBoard::current_player)
        .def_readonly("winner", &FastBoard::winner)
        .def_readonly("is_game_over", &FastBoard::is_game_over)
        .def_readonly("move_count", &FastBoard::move_count)
        .def_readonly("zobrist_hash", &FastBoard::zobrist_hash)
        .def("search_hash", &FastBoard::search_hash)
        .def("canonical_hash", &FastBoard::canonical_hash)
        .def("canonical_transform", &FastBoard::canonical_transform)
        .def("encode_planes", [](const FastBoard& board, int target_size) {
            TORCH_CHECK(target_size >= board.size && target_size <= 25, "Invalid feature size");
            py::array_t<float> result({10, target_size, target_size});
            board.encode_planes(result.mutable_data(), target_size);
            return result;
        })
        .def("encode_compact_planes", [](const FastBoard& board, int target_size) {
            TORCH_CHECK(target_size >= board.size && target_size <= 25, "Invalid feature size");
            py::array_t<float> result({6, target_size, target_size});
            board.encode_planes(result.mutable_data(), target_size, true);
            return result;
        })
        .def("get_next_shape_loc", &FastBoard::get_next_shape_loc, py::arg("next_r"), py::arg("next_c"), py::arg("next_player"))
        .def("get_pointer", [](FastBoard& self) -> int64_t {
            return reinterpret_cast<int64_t>(&self);
        });

    py::class_<FastMCGSEngine>(m, "FastMCGSEngine", py::module_local())
        .def(py::init<float, int, float, double, bool>(), py::arg("puct") = 1.5f,
             py::arg("virtual_loss") = 3, py::arg("discount_gamma") = 1.0f,
             py::arg("root_proof_ms") = 0.0, py::arg("compact_main_features") = false)
        .def_property("discount_gamma", [](const FastMCGSEngine& self) { return self.discount_gamma; }, &FastMCGSEngine::set_discount)
        .def("stats", &FastMCGSEngine::stats)
        .def("follow_win", &FastMCGSEngine::follow_win)
        .def("reset", &FastMCGSEngine::reset, py::arg("keep_proofs") = false)
        .def("clear_transposition_table", &FastMCGSEngine::clear_transposition_table)
        .def("search", &FastMCGSEngine::search,
            py::arg("board"),
            py::arg("num_simulations"),
            py::arg("temperature"),
            py::arg("add_dirichlet"),
            py::arg("dirichlet_alpha"),
            py::arg("dirichlet_eps"),
            py::arg("target_size"),
            py::arg("eval_callback"),
            py::arg("reuse_root_idx") = -1,
            py::arg("anneal_lambda") = 1.0f,
            py::arg("batch_k") = 16,
            py::arg("should_stop") = py::none()
        )
        .def("search_subspace", &FastMCGSEngine::search_subspace,
            py::arg("board"),
            py::arg("num_simulations"),
            py::arg("temperature"),
            py::arg("cand_mask_arr"),
            py::arg("prior_probs_arr"),
            py::arg("batch_k") = 16,
            py::arg("eval_callback") = py::none(),
            py::arg("root_value") = 0.0f,
            py::arg("should_stop") = py::none(),
            py::arg("root_exploration") = false,
            py::arg("prior_blend") = 1.0f
        )
        .def("root_proof", &FastMCGSEngine::root_proof)
        .def("search_gumbel", &FastMCGSEngine::search_gumbel,
            py::arg("board"),
            py::arg("num_simulations"),
            py::arg("max_considered") = 16,
            py::arg("target_size") = 15,
            py::arg("eval_callback"),
            py::arg("c_visit") = 50.0f,
            py::arg("c_scale") = 0.1f,
            py::arg("anneal_lambda") = 1.0f,
            py::arg("batch_k") = 16,
            py::arg("should_stop") = py::none()
        );
}
