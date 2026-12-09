#include "tactics_impl.h"

namespace gomoku {

namespace tactics_detail {
void ensure_line11_lut() {
    std::call_once(g_line11_once, []() {
        auto has_five = [](const int a[11]) {
            int run = 0;
            for (int i = 0; i < 11; ++i) {
                run = (a[i] == 1) ? (run + 1) : 0;
                if (run >= 5) return true;
            }
            return false;
        };
        auto win_mask = [&](int a[11]) {
            uint16_t mask = 0;
            for (int i = 0; i < 11; ++i) {
                if (a[i] != 0) continue;
                a[i] = 1;
                if (has_five(a)) mask |= uint16_t(1u << i);
                a[i] = 0;
            }
            return mask;
        };
        for (int idx = 0; idx < 59049; ++idx) {
            int line[11]{};
            int t = idx;
            for (int k = 0; k < 5; ++k) { line[k] = t % 3; t /= 3; }
            for (int k = 6; k < 11; ++k) { line[k] = t % 3; t /= 3; }
            uint8_t flags = 0;
            line[5] = 1;
            if (has_five(line)) {
                flags = 0x01;
            } else {
                const int wc = std::popcount(win_mask(line));
                if (wc >= 2) flags = 0x02;
                else if (wc == 1) flags = 0x04;
                else {
                    for (int f = 0; f < 11; ++f) {
                        if (f == 5 || line[f] != 0) continue;
                        line[f] = 1;
                        const uint16_t after = win_mask(line);
                        if (std::popcount(after) >= 2) {
                            line[5] = 0;
                            const uint16_t before = win_mask(line);
                            line[5] = 1;
                            if (after & ~before) { flags = 0x08; line[f] = 0; break; }
                        }
                        line[f] = 0;
                    }
                }
            }
            g_line11_lut[idx] = flags;
        }
    });
}
}  // namespace tactics_detail

std::shared_ptr<const BoardGeometry> geometry_for(int size) {
    static std::mutex mutex;
    static std::array<std::shared_ptr<const BoardGeometry>,MaxSize+1> cache;
    std::lock_guard lock(mutex);
    if(cache[size])return cache[size];
    auto g=std::make_shared<BoardGeometry>();
    const int cells=size*size;
    auto& linked_windows=g->linked_windows;
    auto& link_offsets=g->link_offsets;
    auto& window_footprints=g->window_footprints;
    auto& line_dependents=g->line_dependents;
    auto& placement_keys=g->placement_keys;
    auto& placement_keys2=g->placement_keys2;
    auto& endpoint_offsets=g->endpoint_offsets;
    auto& cell_line=g->cell_line;
    auto& cell_pos=g->cell_pos;
    auto& cell_len=g->cell_len;
        const int strides[]{1, size, size + 1, size - 1};
        for (int dir = 0; dir < 4; ++dir) {
            for (int i = 0; i < 8; ++i)
                endpoint_offsets[8 * dir + i] = strides[dir] * (i - 4 + (i >= 4));
        }
        for (int r = 0; r < size; ++r) {
            for (int c = 0; c < size; ++c) {
                const int m = r * size + c;
                const int l2 = r - c + (size - 1);
                const int l3 = r + c;
                cell_line[m] = {uint8_t(r), uint8_t(c), uint8_t(l2), uint8_t(l3)};
                cell_pos[m] = {
                    uint8_t(c), uint8_t(r), uint8_t(std::min(r, c)),
                    uint8_t(l3 < size ? r : r - (l3 - size + 1))
                };
                cell_len[m] = {
                    uint8_t(size), uint8_t(size), uint8_t(size - std::abs(r - c)),
                    uint8_t(l3 < size ? l3 + 1 : 2 * size - 1 - l3)
                };
            }
        }
        for (int m = 0; m < cells; ++m)
            for (int p = 0; p < 2; ++p) {
                placement_keys[m][p] = mix(2 * m + 1 + p);
                placement_keys2[m][p] = uint32_t(mix(0x7ef49024b2c99e9ULL + 2 * m + 1 + p));
            }
        for (int f = 0; f < 8; ++f) {
            for (int m = 0; m < cells; ++m) {
                int r = m / size, c = m % size;
                if (f & 1) std::swap(r, c);
                if (f & 2) r = size - 1 - r;
                if (f & 4) c = size - 1 - c;
                const int mapped = r * size + c;
                g->sym_to[f][m] = uint16_t(mapped);
                g->sym_from[f][mapped] = uint16_t(m);
            }
        }
        for (int m = 0; m < cells; ++m) {
            for (int p = 0; p < 2; ++p) {
                for (int f = 0; f < 8; ++f) {
                    const int mapped = g->sym_to[f][m];
                    g->placement_keys_d4[m][p][f] = placement_keys[mapped][p];
                    g->placement_keys2_d4[m][p][f] = placement_keys2[mapped][p];
                }
            }
        }
        constexpr int dr[] = {0, 1, 1, 1};
        constexpr int dc[] = {1, 0, 1, -1};
        auto geom=std::make_shared<std::vector<WindowGeom>>();
        geom->reserve(2 * (size - 4) * (2 * size - 4));
        for (int r = 0; r < size; ++r) {
            for (int c = 0; c < size; ++c) {
                for (int d = 0; d < 4; ++d) {
                    for (int i = -5; i <= 5; ++i) {
                        const int y = r + i * dr[d], x = c + i * dc[d];
                        if (y >= 0 && y < size && x >= 0 && x < size)
                            line_dependents[r * size + c].set(y * size + x);
                    }
                    const int er = r + 4 * dr[d], ec = c + 4 * dc[d];
                    if (er < 0 || er >= size || ec < 0 || ec >= size) continue;
                    WindowGeom window{};
                    window.direction = d;
                    for (int i = 0; i < 5; ++i) {
                        const int m = (r + i * dr[d]) * size + c + i * dc[d];
                        window.cells[i] = m;
                        ++link_offsets[m + 1];
                    }
                    geom->push_back(window);
                }
            }
        }
        for (int m = 1; m <= cells; ++m) link_offsets[m] += link_offsets[m - 1];
        linked_windows.resize(link_offsets[cells]);
        auto cursor = link_offsets;
        for (uint16_t id = 0; id < geom->size(); ++id) {
            auto& w = (*geom)[id];
            Moves footprint;
            for (const int m : w.cells) footprint.set(m);
            for (int i = 0; i < 5; ++i) {
                const int m = w.cells[i];
                w.local[i]=uint8_t(cursor[m]-link_offsets[m]);
                linked_windows[cursor[m]++] = {id, uint8_t(1u << i)};
                window_footprints[m].add(footprint);
            }
        }

    g->window_geom=std::move(geom);
    return cache[size]=std::move(g);
}

auto GeniusPastimeSolver::Impl::load(const int8_t input[25][25]) -> void {
        moves = {};
        counts = {};
        open_windows = {};
        if (delta_full_play) for (auto& x:three_delta) x.reset();
        if (active_two_valid) active_two={};
        endpoint_refs = {};
        endpoint_bits = {};
        double_fours = {};
        completed = {};
        live_windows = {};
        legal = {};
        dead_cells = {};
        live_window_count.fill(0);
        occupied = {};
        line_bits = {};
        hash = mix(uint64_t(size) << 32);
        hash2 = uint32_t(mix((uint64_t(size) << 32) ^ 0x693a742bc2631217ULL));
        for (int m = 0; m < cells; ++m) {
            const auto stone = grid[m] = input[m / size][m % size];
            if (stone == 0) legal.set(m);
            else {
                const int p = stone == -1;
                occupied[p].set(m);
                for (int d = 0; d < 4; ++d) line_bits[p][d][cell_line[m][d]] |= (1u << cell_pos[m][d]);
                hash ^= placement_keys[m][p]; hash2 ^= placement_keys2[m][p];
            }
        }
        for (unsigned id=0;id<windows.size();++id) {
            auto& state=windows.state[id];
            const auto& geom=(*windows.geom)[id];
            state.stones={};
            state.empty=0;
            for(unsigned i=0;i<5;++i) {
                const auto stone=grid[geom.cells[i]];
                if(stone==0)state.empty|=1u<<i;
                else ++state.stones[stone==-1];
            }
            if (!(state.stones[0] && state.stones[1]))
                for (unsigned bits=state.empty;bits;bits&=bits-1)
                    ++live_window_count[geom.cells[std::countr_zero(bits)]];
            if (!state.stones[1]) ++live_windows[0];
            if (!state.stones[0]) ++live_windows[1];
            contribution(windows[id],1);
        }
        for (int m=0;m<cells;++m)
            if (legal.has(m) && !live_window_count[m]) dead_cells.set(m);
        line_live_threes = {};
        line_three_tracking = {};
        workspace_initialized = true;
    }

auto GeniusPastimeSolver::Impl::load_neighbor(const int8_t input[25][25]) -> void {
        // Consecutive self-play roots and graph leaves usually differ by only
        // a few placements. Validate the entire delta before mutating state.
        const int max_delta = std::min(12, std::max(2, int(windows.size()) / 48));
        std::array<int, 12> delta;
        int count = 0;
        for (int r = 0; r < size; ++r) {
            for (int c = 0; c < size; ++c) {
                const int m = r * size + c;
                if (input[r][c] == grid[m]) continue;
                if (count == max_delta) {
                    load(input);
                    return;
                }
                delta[count++] = m;
            }
        }
        for (int i = 0; i < count; ++i) {
            const int m = delta[i];
            const auto stone = grid[m];
            if (stone) change(m, stone == -1, false, false);
            const auto next = input[m / size][m % size];
            if (next) change(m, next == -1, true, false);
        }
    }

auto GeniusPastimeSolver::Impl::change(int m, int p, bool play, bool measure) -> void {
        hash ^= placement_keys[m][p]; hash2 ^= placement_keys2[m][p];
        if (d4_active) {
            const auto& k1 = placement_keys_d4[m][p];
            const auto& k2 = placement_keys2_d4[m][p];
            for (int f = 0; f < 8; ++f) {
                hash_d4[f] ^= k1[f];
                hash2_d4[f] ^= k2[f];
            }
        }
        for (int d = 0; d < 4; ++d) line_bits[p][d][cell_line[m][d]] ^= (1u << cell_pos[m][d]);
        if (play) {
            legal.clear(m);
            dead_cells.clear(m);
            occupied[p].set(m);
        } else {
            legal.set(m);
            occupied[p].clear(m);
        }
        grid[m] = play ? (p == 0 ? 1 : -1) : 0;
        if (line_three_tracking[0]) dirty_line_threes[0].add(line_dependents[m]);
        if (line_three_tracking[1]) dirty_line_threes[1].add(line_dependents[m]);
        auto update = [&]<bool Goals,bool Place>() {
            for (const auto& link : links(m)) {
                auto& w = windows.state[link.window];
                const int old=w.stones[p], other=w.stones[1-p];
                const int next=old+(Place?1:-1), lower=Place?old:next;
                if (!lower) live_windows[1 - p] += Place ? -1 : 1;
                const auto mutate=[&] {
                    w.empty ^= link.bit;
                    w.stones[p]=next;
                };
                // Counts for occupied cells are dormant (zero); restores work for
                // both LIFO search and arbitrary removals by load_neighbor().
                if (!other) {
                    if constexpr (Place) --live_window_count[m];
                    else ++live_window_count[m];
                } else if (!lower) {
                    if constexpr (Place) --live_window_count[m];
                    else ++live_window_count[m];
                    const auto& g = (*windows.geom)[link.window];
                    const unsigned empty = Place ? w.empty ^ link.bit : w.empty;
                    for (unsigned bits=empty;bits;bits&=bits-1) {
                        const auto c = g.cells[std::countr_zero(bits)];
                        if constexpr (Place) {
                            if (--live_window_count[c]==0) dead_cells.set(c);
                        } else if (++live_window_count[c]==1) dead_cells.clear(c);
                    }
                }
                if (!other) {
                    if(old>=2)apply_open_window<-1>(windows[link.window],p,old);
                    mutate();
                    if(next>=2)apply_open_window<1>(windows[link.window],p,next);
                    if constexpr(Goals) if(lower==1||lower==4)toggle_goal_window(p,link.window);
                } else if(!lower && other>=2) {
                    if constexpr(Place)apply_open_window<-1>(windows[link.window],1-p,other);
                    mutate();
                    if constexpr(!Place)apply_open_window<1>(windows[link.window],1-p,other);
                    if constexpr(Goals) if(other<5)toggle_goal_window(1-p,link.window);
                } else mutate();  // Neither state contributes.
            }
        };
        if(track_goal_windows) {
            if(play)update.template operator()<true,true>();
            else update.template operator()<true,false>();
        } else {
            if(play)update.template operator()<false,true>();
            else update.template operator()<false,false>();
        }
        if (!play && !live_window_count[m]) dead_cells.set(m);
        if (measure) {
            if (play) ++stats->place_count;
            else ++stats->undo_count;
        }
    }

auto GeniusPastimeSolver::Impl::classify(int p) -> Classes {
        Classes result;
        auto fours = moves[p][1];
        fours.remove(moves[p][2]);
        for (int m; (m = fours.pop()) >= 0;) {
            if (double_fours[p].has(m)) result.double_four.set(m);
            else result.single_four.set(m);
            result.four_blocks.set(m);
            for (auto bits = endpoint_bits[p][m]; bits; bits &= bits - 1)
                result.four_blocks.set(m + endpoint_offsets[std::countr_zero(bits)]);
        }
        // Each newly supplied endpoint either joins an existing four or
        // comes with a second endpoint on the same line. Both are in this
        // superset; the exact witnesses still determine classes and blocks.
        auto threes = fast_three_candidates(p);
        for (int m; (m = threes.pop()) >= 0;) {
            uint8_t threat_dirs = 0;
            bool has_fork = false;
            Moves common_cut;
            for_new_forks(p, m, [&](int follow, int dir, uint32_t ends) {
                threat_dirs |= uint8_t(1u << dir);
                Moves cut;
                cut.set(follow);
                result.three_blocks.set(follow);
                const bool exact_pair = std::popcount(ends) == 2;
                for (; ends; ends &= ends - 1) {
                    const int end = follow + endpoint_offsets[std::countr_zero(ends)];
                    result.three_blocks.set(end);
                    if (exact_pair) cut.set(end);
                }
                if (!has_fork) { common_cut = cut; has_fork = true; }
                else common_cut.intersect(cut);
            });
            if (threat_dirs) result.three_blocks.set(m);
            // A common blocking cell also downgrades cross-axis witnesses.
            if (has_fork && common_cut.empty()) result.multi_three.set(m);
            else if (has_fork) result.single_three.set(m);
        }
        return result;
    }

auto GeniusPastimeSolver::Impl::classify_delta(int p) -> Classes {
        auto& tc=three_delta[p];
        auto pool=moves[p][0];
        pool.remove(moves[p][1]);
        pool.remove(moves[p][2]);
        if(tc.gains.empty()) {
            tc.gains.resize(cells);
            tc.dirty=pool;
        }
        for(int f;(f=tc.follow_class.pop())>=0;)dirty_endpoint_users(p,f,tc.dirty);
        auto dirty=tc.dirty;
        tc.dirty={};
        // A gain that was neither classified before nor a candidate now
        // cannot change the aggregate; arbitrary stale non-candidates cost no work.
        auto hot=pool;
        hot.add(tc.singles);hot.add(tc.multis);
        dirty.intersect(hot);
        for(int m;(m=dirty.pop())>=0;) {
            ThreeDelta::Gain n;
            if(pool.has(m)) {
                // A true witness with a pre-existing endpoint is covered by
                // the old filter's bridge arm. Without one, two fresh ends
                // belong to the same gain/followup line and the LUT admits
                // the resulting live three. The exact witness check suffices.
                {
                    bool found=false;
                    Moves common;
                    for_new_forks(p,m,[&](int follow,int,uint32_t ends){
                        Moves cut;
                        cut.set(follow);
                        n.blockers.set(follow);
                        const bool pair=std::popcount(ends)==2;
                        for(;ends;ends&=ends-1) {
                            int end=follow+endpoint_offsets[std::countr_zero(ends)];
                            n.blockers.set(end);
                            if(pair)cut.set(end);
                        }
                        if(found)common.intersect(cut);
                        else { common=cut; found=true; }
                    });
                    if(found){ n.kind=common.empty()?2:1; n.blockers.set(m); if(dedup_enabled(5)) n.common_cut=common; }
                }
            }
            auto& old=tc.gains[m];
            if(old.kind!=n.kind){
                if(old.kind==1)tc.singles.clear(m);
                if(old.kind==2)tc.multis.clear(m);
                if(n.kind==1)tc.singles.set(m);
                if(n.kind==2)tc.multis.set(m);
            }
            auto lost=old.blockers;lost.remove(n.blockers);
            auto gained=n.blockers;gained.remove(old.blockers);
            for(int j;(j=lost.pop())>=0;)if(--tc.blocker_refs[j]==0)tc.blocks.clear(j);
            for(int j;(j=gained.pop())>=0;)if(++tc.blocker_refs[j]==1)tc.blocks.set(j);
            old=n;
        }
        Classes out;
        out.single_three=tc.singles;out.multi_three=tc.multis;out.three_blocks=tc.blocks;
        auto fours=moves[p][1];fours.remove(moves[p][2]);
        for(int m;(m=fours.pop())>=0;){
            if(double_fours[p].has(m))out.double_four.set(m);
            else out.single_four.set(m);
            out.four_blocks.set(m);
            for(auto bits=endpoint_bits[p][m];bits;bits&=bits-1)
                out.four_blocks.set(m+endpoint_offsets[std::countr_zero(bits)]);
        }
        return out;
    }

auto GeniusPastimeSolver::Impl::fast_three_candidates(int p) -> Moves {
        auto pool = moves[p][0];
        pool.remove(moves[p][1]);
        pool.remove(moves[p][2]);
        if (!line_three_tracking[p]) {
            line_three_tracking[p] = true;
            dirty_line_threes[p].words.fill(~uint64_t(0));
        }
        auto pending = dirty_line_threes[p];
        pending.intersect(pool);
        dirty_line_threes[p].remove(pending);
        for (int m; (m = pending.pop()) >= 0;) {
            line_live_threes[p].clear(m);
            for (int d = 0; d < 4; ++d) {
                if (line11_class(p, m, d) & 0x08u) { line_live_threes[p].set(m); break; }
            }
        }
        auto res = line_live_threes[p];
        res.intersect(pool);
        auto fours = moves[p][1];
        for (int follow; (follow = fours.pop()) >= 0;) {
            for (const auto& link : links(follow)) {
                const auto& w = windows[link.window];
                if (w.stones[p] != 2 || w.stones[1 - p]) continue;
                for (unsigned mask = w.empty ^ link.bit; mask; mask &= mask - 1) {
                    const int m = w.cells[std::countr_zero(mask)];
                    if (!moves[p][1].has(m) && !moves[p][2].has(m)) res.set(m);
                }
            }
        }
        return res;
    }

auto GeniusPastimeSolver::Impl::wide_and_cross_two_builders(int p) const -> std::pair<Moves,Moves> {
        std::array<uint8_t, MaxCells> dir_mask{};
        Moves wide, cross;
        auto stones = occupied[p];
        for (int s; (s = stones.pop()) >= 0;) {
            for (const auto& link : links(s)) {
                const auto& w = windows[link.window];
                if (w.stones[p] != 1 || w.stones[1 - p]) continue;
                const uint8_t dbit = uint8_t(1u << w.direction);
                for (unsigned empty = w.empty; empty; empty &= empty - 1) {
                    const int e_pos = std::countr_zero(empty);
                    const int cell = w.cells[e_pos];
                    wide.set(cell);
                    const uint8_t updated = dir_mask[cell] | dbit;
                    if (updated != dir_mask[cell]) {
                        dir_mask[cell] = updated;
                        if (updated & (updated - 1)) cross.set(cell);
                    }
                }
            }
        }
        return {wide,cross};
    }

auto GeniusPastimeSolver::Impl::open_two_builders(int p) const -> Moves {
        Moves builders;
        const int strides[4]{1, size, size + 1, size - 1};
        auto stones = occupied[p];
        for (int s; (s = stones.pop()) >= 0;) {
            for (int d = 0; d < 4; ++d) {
                const int len = cell_len[s][d];
                if (len < 6) continue;
                const int lid = cell_line[s][d];
                const int pos = cell_pos[s][d];
                const uint32_t my = line_bits[p][d][lid];
                const uint32_t opp = line_bits[1 - p][d][lid];
                const uint32_t occ = my | opp;
                const int lo = std::max(0, pos - 4);
                const int hi = std::min(len - 6, pos - 1);
                for (int start = lo; start <= hi; ++start) {
                    if ((opp >> start) & 0x3Fu) continue;
                    if ((occ >> start) & 0x21u) continue;
                    if (std::popcount((my >> start) & 0x1Eu) != 1) continue;
                    for (unsigned emp = (~occ >> start) & 0x1Eu; emp; emp &= emp - 1) {
                        const int q = start + std::countr_zero(emp);
                        builders.set(s + (q - pos) * strides[d]);
                    }
                }
            }
        }
        return builders;
    }

}  // namespace gomoku
