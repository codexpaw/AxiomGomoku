"""
Circular Replay Buffer with 8-Fold D4 Symmetry Augmentation and Zero-Padding 1D Packed Batching.
Aligned with babylm_model_dynamic.py packed tensor pipeline.
"""

from contextlib import contextmanager
from typing import List, Tuple, Dict, Optional, Any
import random
import threading
import numpy as np
import torch
from pathlib import Path
from training.replay_archive import read_replay, save_with_backup
from training.replay_storage import ReplayPool
from engine.gomoku_board import GomokuBoard
from model.feature_encoder import GomokuFeatureEncoder
from model.board_features import compact_main_planes, main_tail_offset


def _pack_auxiliary_targets(samples, device):
    """Preserve a genuine zero while masking absent or non-finite legacy values."""
    a = np.asarray([[s.get(key, np.nan) for key in ("moves_left", "search_value")]
                    for s in samples], dtype=np.float32).reshape(-1, 2)
    valid = np.isfinite(a)
    a = np.where(valid, a, 0.0)
    return (torch.as_tensor(a, device=device, dtype=torch.float32),
            torch.as_tensor(valid, device=device, dtype=torch.float32))


class ReplayBuffer:
    """
    Experience Replay Buffer supporting:
    - Thread-safe concurrent access across producer & consumer threads
    - Exact-orientation deduplication of quantized live feature tensors
    - 8-fold D4 augmentation at sampling, with synchronized spatial targets
    - 4-Phase Game-Progression Stratified Storage (0~25%, 25~50%, 50~75%, 75~100% with equal capacity // 4 per phase)
    - Stratified Dual-Pool Sampling: Guarantees a dedicated 40% quota of 1400-sim deep tactical samples in every training batch!
    - Biased Flat Gaussian Peak Slight Offset Perturbation across the 4 game phases
    - Hard Draw Cap (≤ 12%) to strictly prevent policy & value collapse
    - Zero-Padding 1D Packed Varlen Batching for FlashAttention-2
    """
    SCHEMA_VERSION = 6

    def __init__(self, capacity: int = 200000, full_search_ratio: float = 0.40, max_draw_ratio: float = 0.12):
        self.capacity = capacity
        self.full_search_ratio = full_search_ratio
        self.max_draw_ratio = max_draw_ratio
        self.num_phases = 4
        self.phase_capacity = capacity // self.num_phases  # 50,000 per phase for capacity=200,000

        # Phase-partitioned Dual-Pool Storage (Phase 0: 0-25%, Phase 1: 25-50%, Phase 2: 50-75%, Phase 3: 75-100%)
        # Each phase maintains its own dedicated full (40%) and fast (60%) circular buffers!
        self.phase_cap_full = int(self.phase_capacity * full_search_ratio)
        self.phase_cap_fast = self.phase_capacity - self.phase_cap_full

        self.phase_full_buffers = [ReplayPool(self.phase_cap_full, phase, True) for phase in range(self.num_phases)]
        self.phase_fast_buffers = [ReplayPool(self.phase_cap_fast, phase, False) for phase in range(self.num_phases)]
        self.phase_pos_full: List[int] = [0 for _ in range(self.num_phases)]
        self.phase_pos_fast: List[int] = [0 for _ in range(self.num_phases)]

        # Schema-6 row identity is the 64-bit BLAKE2b digest of the quantized
        # live feature tensor in its stored orientation (see state_hash).
        # This is not the board's canonical D4 Zobrist key: a D4 merge would
        # change EMA targets and replay weights even after aligning their axes.
        # The saved row IDs and the in-memory index must use the same identity.
        self.hash_to_slot: Dict[int, Tuple[int, str, int]] = {}
        self.total_inserted: int = 0
        self.total_merged: int = 0

        self.lock = threading.RLock()
        self._disk_lock = threading.Lock()
        self._damaged_primary = None
        self._grid_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray]] = {}

    def _get_grid_coords(self, N: int, max_T: int) -> Tuple[np.ndarray, np.ndarray]:
        key = (N, max_T)
        if key not in self._grid_cache:
            off_r = (max_T - N) // 2
            off_c = (max_T - N) // 2
            r_coords = np.arange(off_r, off_r + N, dtype=np.int64)
            c_coords = np.arange(off_c, off_c + N, dtype=np.int64)
            gy, gx = np.meshgrid(r_coords, c_coords, indexing="ij")
            self._grid_cache[key] = (gy.flatten(), gx.flatten())
        return self._grid_cache[key]

    def pool_sizes(self):
        with self.lock:
            return sum(map(len, self.phase_full_buffers)), sum(map(len, self.phase_fast_buffers))

    @property
    def full_buffer(self) -> List[Dict[str, Any]]:
        """Aggregated view of all full-search samples across 4 phases."""
        with self.lock:
            return [sample for pool in self.phase_full_buffers for sample in pool]

    @property
    def fast_buffer(self) -> List[Dict[str, Any]]:
        """Aggregated view of all fast-playout samples across 4 phases."""
        with self.lock:
            return [sample for pool in self.phase_fast_buffers for sample in pool]

    def __len__(self) -> int:
        with self.lock:
            return sum(len(b) for b in self.phase_full_buffers) + sum(len(b) for b in self.phase_fast_buffers)

    @property
    def buffer(self) -> List[Dict[str, Any]]:
        """Convenience property for inspecting samples across all phases."""
        with self.lock:
            return self.full_buffer + self.fast_buffer

    @property
    def dedup_stats(self) -> Dict[str, Any]:
        """Returns live statistics on deduplication and buffer efficiency."""
        with self.lock:
            total_unique = len(self)
            total_seen = self.total_inserted
            dedup_rate = (self.total_merged / max(1, total_seen)) * 100.0
            return {
                "unique_states": total_unique,
                "total_pushed": total_seen,
                "total_merged": self.total_merged,
                "dedup_rate_pct": dedup_rate,
                "full_pool_size": sum(len(b) for b in self.phase_full_buffers),
                "fast_pool_size": sum(len(b) for b in self.phase_fast_buffers),
                "phase_0_size": len(self.phase_full_buffers[0]) + len(self.phase_fast_buffers[0]),
                "phase_1_size": len(self.phase_full_buffers[1]) + len(self.phase_fast_buffers[1]),
                "phase_2_size": len(self.phase_full_buffers[2]) + len(self.phase_fast_buffers[2]),
                "phase_3_size": len(self.phase_full_buffers[3]) + len(self.phase_fast_buffers[3]),
            }

    @contextmanager
    def _snapshot(self):
        with self.lock:
            full, fast = tuple(self.phase_full_buffers), tuple(self.phase_fast_buffers)
            full_snapshots, fast_snapshots = [p.snapshot() for p in full], [p.snapshot() for p in fast]
            data = {
                "schema_version": self.SCHEMA_VERSION,
                "phase_full_buffers": full_snapshots, "phase_fast_buffers": fast_snapshots,
                "phase_pos_full": list(self.phase_pos_full), "phase_pos_fast": list(self.phase_pos_fast),
                "full_search_ratio": self.full_search_ratio, "max_draw_ratio": self.max_draw_ratio,
                "total_inserted": self.total_inserted, "total_merged": self.total_merged,
            }
        try:
            yield data
        finally:
            with self.lock:
                for pool, snapshot in zip(full + fast, full_snapshots + fast_snapshots):
                    pool.release(snapshot)

    def save_to_disk(self, filepath: str):
        """Write a point-in-time replay snapshot, preserving the previous good file."""
        with self._disk_lock, self._snapshot() as data:
            save_with_backup(data, filepath, self._damaged_primary)
            if self._damaged_primary == Path(filepath).resolve():
                self._damaged_primary = None

    @staticmethod
    def _is_draw_sample(sample: Dict[str, Any]) -> bool:
        wdl = sample.get("wdl")
        if wdl is not None:
            return bool(float(wdl[1]) >= 0.5)
        return bool(sample.get("is_draw", False))

    def _restore_legacy_pool(self, rows, phase, full, version, capacity, cursor):
        pool = ReplayPool(capacity, phase, full)
        if not capacity:
            return pool, 0
        if len(rows) != capacity and cursor:
            # When resizing a full ring, keep its chronological suffix.
            rows = rows[cursor:] + rows[:cursor]
            cursor = 0
        seen = set()
        keep = []
        for sample in reversed(rows):
            row = dict(sample)
            state = np.asarray(row["state"])
            cells = state.shape[1] * state.shape[2]
            if state.dtype != np.int8:
                state = np.rint(state * 100.0).astype(np.int8)
            identity = GomokuFeatureEncoder.state_hash(state)
            if identity in seen:
                continue
            seen.add(identity)
            row["state"] = compact_main_planes(state)
            row["state_hash"] = identity
            row["size"] = int(row.get("size", state.shape[1]))
            row["policy"] = np.asarray(row["policy"]).reshape(cells)
            row["value"] = np.asarray(row["value"]).reshape(1)
            if "wdl" not in row:
                value = float(row["value"][0])
                label = 1 if row.get("is_draw", value == 0) else (0 if value > 0 else 2)
                row["wdl"] = 0.9 * np.eye(3, dtype=np.float32)[label] + np.float32(0.1 / 3)
            future = row.get("future_ownership")
            if future is None:
                past = np.asarray(row.get("ownership", np.zeros(cells, dtype=np.int8)))
                future = np.repeat(past.reshape(cells, 1), 4, axis=1)
            future = np.asarray(future)
            if future.dtype != np.int8:
                future = np.rint(future * 100.0).astype(np.int8)
            row["future_ownership"] = future.reshape(cells, 4)
            row["next_shape_loc"] = np.asarray(row.get("next_shape_loc", np.zeros(cells))).reshape(cells)
            row["next_shape_mask"] = row.get("next_shape_mask", 0.0) if version >= 2 else 0.0
            row["policy_valid"] = row.get("policy_valid", row.get("is_full_search", full))
            keep.append(row)
            if len(keep) == capacity:
                break
        for row in reversed(keep):
            pool.append(row)
        preserve_cursor = len(keep) == len(rows) and version >= 3 and len(keep) == capacity
        return pool, (cursor % capacity if preserve_cursor else 0)

    def load_from_disk(self, filepath: str) -> int:
        """Restore page snapshots or migrate earlier list-based replay files."""
        with self._disk_lock:
            return self._load_from_disk(Path(filepath))

    def _load_from_disk(self, filepath: Path) -> int:
        for path in (filepath, Path(f"{filepath}.bak")):
            if not path.exists():
                continue
            try:
                loaded = read_replay(path)
                version = loaded.get("schema_version", 1)
                if version not in (1, 2, 3, 4, 5, 6):
                    raise ValueError(f"Unknown replay schema {version}")
                pools, positions, identities = {}, {}, {}
                for name, capacity in (("full", self.phase_cap_full), ("fast", self.phase_cap_fast)):
                    saved_pools, saved_cursors = loaded[f"phase_{name}_buffers"], loaded[f"phase_pos_{name}"]
                    pools[name], positions[name] = [], []
                    for phase in range(self.num_phases):
                        saved, cursor = saved_pools[phase], int(saved_cursors[phase])
                        if version in (4, 5, 6):
                            slots = saved["slots"]
                            if len(slots) > capacity or (len(slots) < capacity and cursor):
                                ordered = np.concatenate((slots[cursor:], slots[:cursor]))
                                saved = {**saved, "slots": ordered[-capacity:] if capacity else ordered[:0]}
                                cursor = 0
                            pool = ReplayPool.restore(capacity, phase, name == "full", saved)
                            cursor = cursor % capacity if capacity else 0
                        else:
                            pool, cursor = self._restore_legacy_pool(saved, phase, name == "full",
                                                                    version, capacity, cursor)
                        pools[name].append(pool)
                        positions[name].append(cursor)
                        for index in range(len(pool)):
                            identities[pool.identity(index)] = (phase, name, index)
                with self.lock:
                    self.phase_full_buffers, self.phase_fast_buffers = pools["full"], pools["fast"]
                    self.phase_pos_full, self.phase_pos_fast = positions["full"], positions["fast"]
                    self.hash_to_slot = identities
                    self.total_inserted = loaded.get("total_inserted", len(self))
                    self.total_merged = loaded.get("total_merged", 0)
                    return len(self)
            except Exception as error:
                if path == filepath:
                    self._damaged_primary = filepath.resolve()
                print(f"⚠️ ReplayBuffer load error from {path}: {error}")
        return 0

    def push_game(
        self,
        states: List[np.ndarray],
        policies: List[np.ndarray],
        values: List[float],
        ownerships: List[np.ndarray],
        board_size: int = 15,
        augment: bool = True,
        is_full_search: Optional[List[bool]] = None,
        future_ownerships: Optional[List[np.ndarray]] = None,
        policy_valid: Optional[List[bool]] = None,
        search_values: Optional[List[Optional[float]]] = None,
    ):
        """
        Pushes an entire game trajectory into the replay buffer partitioned across 4 game phases.
        Inserts or merges each exact-orientation feature state. Sampling later
        applies one D4 transform jointly to the input and spatial targets.
        """
        n_moves = len(states)
        if n_moves == 0:
            return

        # Precompute per-step shape targets and next-step conditional masks (lock-free)
        extracted_next_shape_locs = []
        extracted_next_shape_masks = []
        state_hashes = []
        native_board = None

        for idx in range(n_moves):
            state = states[idx]
            color = main_tail_offset(state.shape[0])
            cur_player = GomokuBoard.BLACK if state[color, 0, 0] > 0.5 else GomokuBoard.WHITE
            sh = GomokuFeatureEncoder.state_hash(state)
            state_hashes.append(sh)

            # The move was sampled from the search policy; argmax(policy) is
            # NOT the played move. Recover it from consecutive real states.
            # The last response has no successor state and is unsupervised.
            if idx + 2 < n_moves:
                next_is_full = is_full_search[idx + 1] if (is_full_search is not None and idx + 1 < len(is_full_search)) else True
                next_st = states[idx + 1]
                after_st = states[idx + 2]
                added = np.flatnonzero(((after_st[0] + after_st[1]) > 0.5) &
                                       ((next_st[0] + next_st[1]) <= 0.5))
                if len(added) != 1:
                    raise ValueError("Consecutive replay states must differ by exactly one played move")
                next_move_idx = int(added[0])
                nr, nc = next_move_idx // board_size, next_move_idx % board_size
                next_p = -cur_player
                next_grid = ((next_st[0] > 0.5).astype(np.int8) - (next_st[1] > 0.5).astype(np.int8)) * next_p
                # One native scratch board per trajectory, never shared between
                # producer threads. Reload every position rather than assuming
                # the encoded states have a usable native move history.
                if native_board is None:
                    from engine.gomoku_cpp import FastBoard
                    native_board = FastBoard(board_size)
                native_board.set_board(next_grid, next_p)
                loc_heat = np.asarray(native_board.get_next_shape_loc(nr, nc, next_p), dtype=np.float32)
                extracted_next_shape_locs.append(loc_heat)
                extracted_next_shape_masks.append(1.0 if next_is_full else 0.0)
            else:
                extracted_next_shape_locs.append(np.zeros(board_size * board_size, dtype=np.float32))
                extracted_next_shape_masks.append(0.0)

        with self.lock:
            # Insert raw exact unique samples into 4-phase partitioned storage
            for idx in range(n_moves):
                state = states[idx]          # (C, H, W)
                policy = policies[idx]        # (H*W,)
                value = values[idx]          # float
                ownership = ownerships[idx]  # (H*W,) or (H, W)
                is_full = is_full_search[idx] if is_full_search is not None else True
                next_loc = extracted_next_shape_locs[idx]
                next_mask = extracted_next_shape_masks[idx]
                sh = state_hashes[idx]
                if future_ownerships is not None:
                    f_own = future_ownerships[idx]
                elif ownership.ndim == 2:
                    f_own = np.repeat(ownership[:, :, None], 4, axis=-1).reshape(-1, 4)
                else:
                    f_own = np.tile(ownership.reshape(-1, 1), (1, 4))

                # 4-Phase Progress Classification: [0~25%, 25~50%, 50~75%, 75~100%]
                phase_idx = min(self.num_phases - 1, int((idx / max(1, n_moves)) * self.num_phases))

                self._insert_sample(
                    state, policy, value, ownership, is_full, board_size,
                    next_shape_loc=next_loc, next_shape_mask=next_mask,
                    state_hash=sh, future_ownership=f_own, phase_idx=phase_idx,
                    policy_valid=policy_valid[idx] if policy_valid is not None else is_full,
                    moves_left=(n_moves - idx) / (board_size * board_size),
                    search_value=search_values[idx] if search_values is not None else None,
                )

    def _remove_from_fast_pool(self, p_idx: int, idx: int):
        """O(1) swap-and-pop removal from phase_fast_buffers[p_idx]."""
        fast_buf = self.phase_fast_buffers[p_idx]
        if 0 <= idx < len(fast_buf):
            rem_h = fast_buf.identity(idx)
            if rem_h is not None and self.hash_to_slot.get(rem_h) == (p_idx, 'fast', idx):
                del self.hash_to_slot[rem_h]
            last_idx = len(fast_buf) - 1
            if idx != last_idx:
                last_h = fast_buf.identity(last_idx)
                if last_h is not None:
                    self.hash_to_slot[last_h] = (p_idx, 'fast', idx)
            fast_buf.swap_remove(idx)
            self.phase_pos_fast[p_idx] = (
                self.phase_pos_fast[p_idx] % len(fast_buf) if fast_buf else 0
            )

    def _insert_sample(
        self,
        state: np.ndarray,
        policy: np.ndarray,
        value: float,
        ownership: np.ndarray,
        is_full: bool,
        size: int,
        next_shape_loc: Optional[np.ndarray] = None,
        next_shape_mask: float = 0.0,
        state_hash: Optional[int] = None,
        future_ownership: Optional[np.ndarray] = None,
        phase_idx: int = 0,
        policy_valid: Optional[bool] = None,
        moves_left: Optional[float] = None,
        search_value: Optional[float] = None,
    ):
        policy_valid = bool(is_full if policy_valid is None else policy_valid)
        if next_shape_loc is None:
            next_shape_loc = np.zeros(policy.shape, dtype=np.float32)
        if future_ownership is None:
            if ownership.ndim == 2:
                future_ownership = np.repeat(ownership[:, :, None], 4, axis=-1).reshape(-1, 4)
            else:
                future_ownership = np.tile(ownership.reshape(-1, 1), (1, 4))
        if state_hash is None:
            state_hash = GomokuFeatureEncoder.state_hash(state)

        # Compact memory representation: state in int8 (scaled x100), future_ownership in int8 (scaled x100 to preserve +/-0.5 weak territory)
        live_state = compact_main_planes(state)
        st_int8 = (live_state * 100.0).round().astype(np.int8) if state.dtype != np.int8 else live_state
        f_own_int8 = (future_ownership * 100.0).round().astype(np.int8) if future_ownership.dtype != np.int8 else future_ownership
        pol_f32 = np.asarray(policy, dtype=np.float32).reshape(-1)
        val_f32 = np.array([value], dtype=np.float32)
        wdl = np.eye(3, dtype=np.float32)[0 if value > 0 else (2 if value < 0 else 1)]
        loc_f32 = np.asarray(next_shape_loc, dtype=np.float32).reshape(-1)

        if not (self.phase_cap_full if is_full else self.phase_cap_fast):
            return
        self.total_inserted += 1

        # -------------------------------------------------------------
        # 1. Exact-orientation feature digest lookup and EMA merge
        # -------------------------------------------------------------
        if state_hash in self.hash_to_slot:
            p_idx, pool_type, idx = self.hash_to_slot[state_hash]
            target_buf = self.phase_full_buffers[p_idx] if pool_type == 'full' else self.phase_fast_buffers[p_idx]
            if 0 <= idx < len(target_buf):
                existing = target_buf[idx]
                # If incoming is 1400 deep search and existing was 20 fast search -> Upgrade to full pool
                if is_full and pool_type == 'fast':
                    self._remove_from_fast_pool(p_idx, idx)
                    phase_idx = p_idx
                    self.total_merged += 1
                    # 继续向下执行，将 1400 深搜样本正式插入 phase_full_buffers[p_idx] 并更新 hash_to_slot
                else:
                    # Smooth Merge with EMA (仅当新样本是深搜，或原样本在 fast 池时，才融合 policy)
                    if policy_valid and (is_full or pool_type == 'fast'):
                        trusted = existing.get("policy_valid", existing["is_full_search"])
                        existing["policy"] = 0.5 * existing["policy"] + 0.5 * pol_f32 if trusted else pol_f32
                        existing["policy_valid"] = True
                    existing["value"] = 0.5 * existing["value"] + 0.5 * val_f32
                    existing["wdl"] = 0.5 * existing["wdl"] + 0.5 * wdl
                    for key, target in (("moves_left", moves_left), ("search_value", search_value)):
                        previous = existing.get(key)
                        if target is not None:
                            existing[key] = target if previous is None else 0.5 * (previous + target)
                    existing["future_ownership"] = f_own_int8
                    if next_shape_mask >= existing["next_shape_mask"]:
                        existing["next_shape_loc"] = loc_f32
                    existing["next_shape_mask"] = max(existing["next_shape_mask"], next_shape_mask)
                    target_buf[idx] = existing
                    self.total_merged += 1
                    return

        # -------------------------------------------------------------
        # 2. Insert as New Unique Sample into Dedicated Phase Sub-Buffer
        # -------------------------------------------------------------
        sample = {
            "state": st_int8,
            "policy": pol_f32,
            "value": val_f32,
            "wdl": wdl,
            "future_ownership": f_own_int8,
            "is_full_search": is_full,
            "policy_valid": policy_valid,
            "moves_left": moves_left,
            "search_value": search_value,
            "size": size,
            "next_shape_loc": loc_f32,
            "next_shape_mask": next_shape_mask,
            "state_hash": state_hash,
            "phase_idx": phase_idx,
            "is_draw": bool(float(wdl[1]) >= 0.5),
        }

        if is_full:
            buf = self.phase_full_buffers[phase_idx]
            if len(buf) < self.phase_cap_full:
                slot_idx = len(buf)
                buf.append(sample)
            else:
                slot_idx = self.phase_pos_full[phase_idx]
                old_h = buf.identity(slot_idx)
                if old_h in self.hash_to_slot and self.hash_to_slot[old_h] == (phase_idx, 'full', slot_idx):
                    del self.hash_to_slot[old_h]
                buf[slot_idx] = sample
                self.phase_pos_full[phase_idx] = (self.phase_pos_full[phase_idx] + 1) % self.phase_cap_full
            self.hash_to_slot[state_hash] = (phase_idx, 'full', slot_idx)
        else:
            buf = self.phase_fast_buffers[phase_idx]
            if len(buf) < self.phase_cap_fast:
                slot_idx = len(buf)
                buf.append(sample)
            else:
                slot_idx = self.phase_pos_fast[phase_idx]
                old_h = buf.identity(slot_idx)
                if old_h in self.hash_to_slot and self.hash_to_slot[old_h] == (phase_idx, 'fast', slot_idx):
                    del self.hash_to_slot[old_h]
                buf[slot_idx] = sample
                self.phase_pos_fast[phase_idx] = (self.phase_pos_fast[phase_idx] + 1) % self.phase_cap_fast
            self.hash_to_slot[state_hash] = (phase_idx, 'fast', slot_idx)

    def sample_packed_batch(
        self,
        batch_size: int = 32,
        device: Optional[torch.device] = None,
        full_ratio: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Pure 1D Token-Packed Varlen Batch Sampling (Zero 2D Spatial Padding):
        Packs any mix of board sizes directly into (Total_Tokens, C) token streams.
        """
        import math
        ratio = full_ratio if full_ratio is not None else self.full_search_ratio
        with self.lock:
            total_samples = len(self)
            if total_samples == 0:
                raise ValueError("Cannot sample from an empty ReplayBuffer.")

            mu = random.uniform(0.8, 2.2)
            sigma = 1.6
            raw_weights = [math.exp(-((i - mu) ** 2) / (2.0 * sigma * sigma)) + 0.15 for i in range(self.num_phases)]
            sum_w = sum(raw_weights)
            phase_probs = [w / sum_w for w in raw_weights]

            phase_targets = [int(round(batch_size * p)) for p in phase_probs]
            diff = batch_size - sum(phase_targets)
            if diff != 0:
                peak_idx = int(np.argmax(phase_probs))
                phase_targets[peak_idx] += diff

            collected_samples: List[Dict[str, Any]] = []
            for p_idx in range(self.num_phases):
                target_p = phase_targets[p_idx]
                if target_p <= 0:
                    continue
                full_p = self.phase_full_buffers[p_idx]
                fast_p = self.phase_fast_buffers[p_idx]
                total_p = len(full_p) + len(fast_p)
                if total_p == 0:
                    continue

                t_full = int(round(target_p * ratio))
                t_fast = target_p - t_full
                n_full = min(t_full, len(full_p))
                n_fast = min(t_fast, len(fast_p))

                rem = min(target_p, total_p) - (n_full + n_fast)
                if rem > 0:
                    add_full = min(rem, len(full_p) - n_full)
                    n_full += add_full
                    rem -= add_full
                    add_fast = min(rem, len(fast_p) - n_fast)
                    n_fast += add_fast

                s_full = random.sample(full_p, n_full) if n_full > 0 else []
                s_fast = random.sample(fast_p, n_fast) if n_fast > 0 else []
                collected_samples.extend(s_full + s_fast)

            def take_global(buffers, count, *, decisive=False):
                indices = [pool.decisive_indices() if decisive else range(len(pool)) for pool in buffers]
                sizes = [len(index) for index in indices]
                total = sum(sizes)
                if not total:
                    return []
                picks = (random.sample(range(total), count) if count <= total
                         else random.choices(range(total), k=count))
                samples = []
                for pick in picks:
                    for pool, index, length in zip(buffers, indices, sizes):
                        if pick < length:
                            samples.append(pool[int(index[pick])])
                            break
                        pick -= length
                return samples

            shortage = min(batch_size, total_samples) - len(collected_samples)
            if shortage:
                collected_samples.extend(take_global(self.phase_full_buffers + self.phase_fast_buffers, shortage))

            _is_sample_draw = self._is_draw_sample

            max_draws = max(1, int(batch_size * self.max_draw_ratio))
            draw_samples = [s for s in collected_samples if _is_sample_draw(s)]
            non_draw_samples = [s for s in collected_samples if not _is_sample_draw(s)]

            if len(draw_samples) > max_draws:
                # Draw replacement must preserve the deep/fast quota selected
                # above. Global replacements used to erase policy supervision
                # whenever the more numerous fast samples supplied the winners.
                decisive_by_pool = {
                    full: buffers if any(buf.decisive_indices().size for buf in buffers) else []
                    for full, buffers in ((True, self.phase_full_buffers), (False, self.phase_fast_buffers))
                }
                draws_by_pool = {
                    full: [s for s in draw_samples if bool(s["is_full_search"]) == full]
                    for full in (True, False)
                }
                # If a pool has no decisive samples yet, its draws cannot be
                # replaced without violating the policy quota. Keep that data;
                # report the effective cap below instead of shrinking the batch.
                kept_draws = [s for full in (True, False) if not decisive_by_pool[full]
                              for s in draws_by_pool[full]]
                replaceable_draws = [s for full in (True, False) if decisive_by_pool[full]
                                     for s in draws_by_pool[full]]
                random.shuffle(replaceable_draws)
                keep_count = max(0, max_draws - len(kept_draws))
                kept_draws.extend(replaceable_draws[:keep_count])
                removed = replaceable_draws[keep_count:]
                replacement = []
                for full in (True, False):
                    needed = sum(bool(s["is_full_search"]) == full for s in removed)
                    candidates = decisive_by_pool[full]
                    if needed:
                        replacement.extend(take_global(candidates, needed, decisive=True))
                collected_samples = non_draw_samples + kept_draws + replacement

            samples = collected_samples[:batch_size]
            random.shuffle(samples)

        tokens_list = []
        cu_seqlens = [0]
        grid_y_list = []
        grid_x_list = []
        sample_indices_list = []
        policies_packed_list = []
        future_ownerships_packed_list = []
        ownerships_packed_list = []
        policy_masks_list = []
        values_list = []
        wdl_list = []
        search_wdl_mask = []
        next_shape_locs_list = []
        next_shape_masks_list = []
        max_seqlen = 0
        total_tokens = 0

        for b_idx, s in enumerate(samples):
            raw_st = s["state"]
            if raw_st.dtype == np.int8:
                raw_st = raw_st.astype(np.float32) * 0.01
            else:
                raw_st = raw_st.astype(np.float32)

            val = s["value"]
            policy_valid = s.get("policy_valid", s.get("is_full_search", True))
            next_mask = s.get("next_shape_mask", 0.0)

            C_s, cur_H, cur_W = raw_st.shape
            N = s.get("size", cur_H)
            inner_r = (cur_H - N) // 2
            inner_c = (cur_W - N) // 2
            if cur_H != N or cur_W != N:
                raw_st = raw_st[:, inner_r:inner_r + N, inner_c:inner_c + N]

            raw_pi = s["policy"].reshape(cur_H, cur_W)[inner_r:inner_r + N, inner_c:inner_c + N]
            if "future_ownership" in s and s["future_ownership"] is not None:
                raw_f_own = s["future_ownership"].reshape(cur_H, cur_W, 4)[inner_r:inner_r + N, inner_c:inner_c + N]
            elif s["ownership"].ndim == 2:
                raw_f_own = np.repeat(s["ownership"][:, :, None], 4, axis=-1).reshape(cur_H, cur_W, 4)[inner_r:inner_r + N, inner_c:inner_c + N]
            else:
                raw_f_own = np.tile(s["ownership"].reshape(-1, 1), (1, 4)).reshape(cur_H, cur_W, 4)[inner_r:inner_r + N, inner_c:inner_c + N]

            if raw_f_own.dtype == np.int8:
                if np.abs(raw_f_own).max() > 1:
                    raw_f_own = raw_f_own.astype(np.float32) * 0.01
                else:
                    raw_f_own = raw_f_own.astype(np.float32)
            else:
                raw_f_own = raw_f_own.astype(np.float32)

            raw_loc = s.get("next_shape_loc", np.zeros(cur_H * cur_W, dtype=np.float32)).reshape(cur_H, cur_W)[inner_r:inner_r + N, inner_c:inner_c + N]

            k = random.randint(0, 7)
            rot_k = k % 4
            flip = (k >= 4)

            if rot_k > 0:
                raw_st = np.rot90(raw_st, rot_k, axes=(1, 2))
                raw_pi = np.rot90(raw_pi, rot_k)
                raw_f_own = np.rot90(raw_f_own, rot_k, axes=(0, 1))
                raw_loc = np.rot90(raw_loc, rot_k)

            if flip:
                raw_st = np.flip(raw_st, axis=2)
                raw_pi = np.fliplr(raw_pi)
                raw_f_own = np.fliplr(raw_f_own)
                raw_loc = np.fliplr(raw_loc)

            seqlen_b = N * N
            max_seqlen = max(max_seqlen, seqlen_b)

            tokens_b = np.ascontiguousarray(raw_st.reshape(C_s, seqlen_b).T, dtype=np.float32)
            tokens_list.append(tokens_b)

            values_list.append(val)
            wdl_list.append(s["wdl"])
            search_wdl_mask.append(bool(s.get("is_full_search", False) and policy_valid))
            next_shape_masks_list.append(next_mask)

            gy, gx = self._get_grid_coords(N, N)
            grid_y_list.append(gy)
            grid_x_list.append(gx)
            sample_indices_list.append(np.full(seqlen_b, b_idx, dtype=np.int64))

            pi_sub = raw_pi.flatten()
            p_sum = pi_sub.sum()
            if p_sum > 0:
                pi_sub = pi_sub / p_sum
            policies_packed_list.append(pi_sub)

            f_own_sub = raw_f_own.reshape(seqlen_b, 4)
            future_ownerships_packed_list.append(f_own_sub)
            ownerships_packed_list.append(f_own_sub[:, 3])
            next_shape_locs_list.append(raw_loc.flatten())

            mask_val = float(policy_valid)
            policy_masks_list.append(np.full(seqlen_b, mask_val, dtype=np.float32))

            total_tokens += seqlen_b
            cu_seqlens.append(total_tokens)

        aux_target, aux_mask = _pack_auxiliary_targets(samples, device)
        return {
            "draw_cap_satisfied": sum(_is_sample_draw(s) for s in samples) <= max_draws,
            "board_features": torch.from_numpy(np.concatenate(tokens_list, axis=0)).to(device=device, dtype=torch.float32),
            "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32, device=device),
            "grid_y": torch.from_numpy(np.concatenate(grid_y_list, axis=0)).to(device=device),
            "grid_x": torch.from_numpy(np.concatenate(grid_x_list, axis=0)).to(device=device),
            "sample_indices": torch.from_numpy(np.concatenate(sample_indices_list, axis=0)).to(device=device),
            "max_seqlen": int(max_seqlen),
            "target_policies_packed": torch.from_numpy(np.concatenate(policies_packed_list, axis=0)).to(device=device, dtype=torch.float32),
            "target_future_ownerships_packed": torch.from_numpy(np.concatenate(future_ownerships_packed_list, axis=0)).to(device=device, dtype=torch.float32),
            "target_ownerships_packed": torch.from_numpy(np.concatenate(ownerships_packed_list, axis=0)).to(device=device, dtype=torch.float32),
            "target_policy_masks": torch.from_numpy(np.concatenate(policy_masks_list, axis=0)).to(device=device, dtype=torch.float32),
            "target_values": torch.from_numpy(np.stack(values_list, axis=0)).to(device=device, dtype=torch.float32),
            "target_wdl": torch.as_tensor(np.stack(wdl_list), dtype=torch.float32, device=device),
            "search_wdl_mask": torch.as_tensor(search_wdl_mask, dtype=torch.bool, device=device),
            "target_aux": aux_target,
            "target_aux_mask": aux_mask,
            "target_next_shape_locs_packed": torch.from_numpy(np.concatenate(next_shape_locs_list, axis=0)).to(device=device, dtype=torch.float32),
            "target_next_shape_masks": torch.tensor(next_shape_masks_list, dtype=torch.float32, device=device),
        }
