"""
Class-balanced tactical value replay plus an isolated policy-only lane.

The labeled capacity retains the historical WIN/LOSS/NONE split. Policy-only
rows have their own bounded capacity and never consume a labeled slot or enter
the value loss.
"""

from bisect import bisect_right
import threading
from typing import Dict, List, Optional, Tuple, Any
import random
import math
from pathlib import Path
import numpy as np
import torch
from training.replay_archive import read_replay, save_with_backup
from training.killer_replay_storage import KillerReplayPool
from model.feature_encoder import GomokuFeatureEncoder


_VALUE_LANES = ("win", "loss", "none")
_LANES = (*_VALUE_LANES, "policy")
_REPLAY_VERSION = 8


def _killer_feature_layout(feat):
    feat = np.asarray(feat)
    if feat.ndim != 3 or feat.shape[0] not in (17, 19, 21) or feat.shape[1] != feat.shape[2]:
        raise ValueError("Invalid tactical feature shape")
    if feat.shape[0] in (17, 19):
        old_c = feat.shape[0]
        newer = np.zeros((21, *feat.shape[1:]), dtype=feat.dtype)
        newer[:old_c - 1] = feat[:old_c - 1]
        newer[20] = feat[old_c - 1]
        feat = newer
    return feat


class KillerSample:
    __slots__ = ('feat', 'outcome_label', 'target_move', 'target_probs', 'candidate_mask', 'state_hash', 'belief', 'verified')
    def __init__(
        self,
        feat: np.ndarray,                     # (21, N, N)
        outcome_label: int,                   # 0: WIN, 1: LOSS, 2: NONE
        target_move: int,                     # Best 1D move index (-1 if none)
        target_probs: Optional[np.ndarray],   # (N*N,) MCTS visit counts distribution
        candidate_mask: np.ndarray,           # (N*N,) boolean mask
        state_hash: Optional[int] = None,
        verified: bool = False,
        belief: Optional[np.ndarray] = None,
    ):
        self.feat = feat if feat.dtype == np.int8 else np.rint(feat * 100).astype(np.int8)
        self.outcome_label = outcome_label
        self.target_move = target_move
        self.target_probs = None if target_probs is None else np.asarray(target_probs,dtype=np.float16)
        self.candidate_mask = candidate_mask
        self.state_hash = state_hash
        self.verified = verified
        self.belief = np.eye(3, dtype=np.float32)[outcome_label] if belief is None else belief


class KillerReplayBuffer:
    def __init__(self, max_capacity: int = 50000):
        if max_capacity < 4:
            raise ValueError("Tactical buffer capacity must be at least four")
        self.max_capacity = max_capacity
        self.cap_win = int(max_capacity * 0.40)
        self.cap_loss = int(max_capacity * 0.30)
        self.cap_none = int(max_capacity * 0.30)
        # Keep enough headroom to migrate even a v7 NONE ring filled entirely
        # with policy-only rows. Pages are allocated lazily as rows arrive.
        self.cap_policy = self.cap_none
        for name in _LANES:
            setattr(self, f"{name}_buffer", KillerReplayPool(getattr(self, f"cap_{name}"), KillerSample))
            setattr(self, f"{name}_pos", 0)

        # 64-bit Exact Orientation Zobrist Hash Index: {state_hash: (pool_name, slot_index)}
        self.hash_to_slot: Dict[int, Tuple[str, int]] = {}
        self.total_inserted: int = 0
        self.total_merged: int = 0

        # Re-entrant lock strictly matching main model ReplayBuffer practice
        self.lock = threading.RLock()
        self._io_lock = threading.Lock()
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

    @staticmethod
    def _compute_hash_from_feat(feat: np.ndarray) -> int:
        return GomokuFeatureEncoder.state_hash(feat[:10])

    def _remove_from_pool(self, pool_name: str, idx: int):
        """O(1) swap-and-pop removal: zero tombstones, exact buffer length."""
        buf = getattr(self, f"{pool_name}_buffer")
        pos_attr = f"{pool_name}_pos"
        if 0 <= idx < len(buf):
            rem_sh = buf.identity(idx)
            if self.hash_to_slot.get(rem_sh) == (pool_name, idx):
                del self.hash_to_slot[rem_sh]
            last_idx = len(buf) - 1
            if idx != last_idx:
                self.hash_to_slot[buf.identity(last_idx)] = (pool_name, idx)
            buf.swap_remove(idx)
            cur_pos = getattr(self, pos_attr)
            setattr(self, pos_attr, (cur_pos % len(buf)) if buf else 0)

    def _insert_to_circular_pool(self, sample: KillerSample, pool_name: str):
        """Inserts sample into circular pool with O(1) eviction of stale hash index."""
        buf = getattr(self, f"{pool_name}_buffer")
        cap = getattr(self, f"cap_{pool_name}")
        pos_attr = f"{pool_name}_pos"
        pos = getattr(self, pos_attr)

        if len(buf) < cap:
            slot_idx = len(buf)
            buf.append(sample)
        else:
            slot_idx = pos
            evicted_sh = buf.identity(slot_idx)
            if self.hash_to_slot.get(evicted_sh) == (pool_name, slot_idx):
                del self.hash_to_slot[evicted_sh]
            buf[slot_idx] = sample
            setattr(self, pos_attr, (pos + 1) % cap)

        self.hash_to_slot[sample.state_hash] = (pool_name, slot_idx)

    @staticmethod
    def _lane(sample: KillerSample) -> str:
        return _VALUE_LANES[sample.outcome_label] if sample.belief.any() else "policy"

    def _insert_sample(self, sample: KillerSample):
        sh = sample.state_hash
        slot = self.hash_to_slot.get(sh)
        if slot is None:
            self._insert_to_circular_pool(sample, self._lane(sample))
            self.total_inserted += 1
            return True

        pool, index = slot
        old = getattr(self, f"{pool}_buffer")[index]
        self.total_merged += 1
        if old.verified:
            if sample.verified and old.outcome_label != sample.outcome_label:
                raise ValueError("Conflicting certified outcomes for the same board")
            return False
        if not sample.verified:
            old_labeled = bool(old.belief.any())
            new_labeled = bool(sample.belief.any())
            if old_labeled and not new_labeled:
                return False  # An unfinished rollout must not downgrade real labels.
            if old_labeled and new_labeled:
                sample.belief = 0.75 * old.belief + 0.25 * sample.belief
                sample.outcome_label = int(sample.belief.argmax())
            if old.target_probs is not None and sample.target_probs is not None:
                policy = (0.75 * old.target_probs.astype(np.float32) + 0.25 * sample.target_probs.astype(np.float32)) * sample.candidate_mask
                if policy.sum() > 0:
                    sample.target_probs = (policy / policy.sum()).astype(np.float16)
                    sample.target_move = int(policy.argmax())
        new_pool = self._lane(sample)
        if pool == new_pool:
            getattr(self, f"{pool}_buffer")[index] = sample
        else:
            self._remove_from_pool(pool, index)
            self._insert_to_circular_pool(sample, new_pool)
        return sample.verified

    def add_observation(self, feat, label, candidate_mask, target_move=-1, target_probs=None,
                        state_hash=None, verified=False, belief=None):
        policy_only = label is None
        if (policy_only and (verified or belief is not None)
                or not policy_only and label not in (0, 1, 2)):
            raise ValueError("Invalid tactical evidence")
        # A policy target must be supported by the candidate mask.
        candidate_mask = np.asarray(candidate_mask, dtype=bool).reshape(-1)
        policy = None
        if target_probs is not None:
            probs = np.asarray(target_probs, dtype=np.float32).reshape(-1)
            if probs.size != candidate_mask.size or not np.isfinite(probs).all() or (probs < 0).any():
                raise ValueError("Invalid tactical policy")
            masked = np.where(candidate_mask, probs, 0)
            mass = masked.sum(dtype=np.float64)
            if mass > 0:
                policy = (masked.astype(np.float64) / mass).astype(np.float32)
        if not (0 <= target_move < len(candidate_mask) and candidate_mask[target_move]):
            target_move = -1
        feat = _killer_feature_layout(feat)
        if candidate_mask.size != feat.shape[1] ** 2 or (policy is not None and policy.size != candidate_mask.size):
            raise ValueError("Invalid tactical feature, mask or policy shape")
        if policy_only:
            if policy is None and target_move < 0:
                return False
            # Numeric storage label 2 is only a placeholder in the policy lane;
            # the zero belief is never used as a neutral value target.
            label, belief = 2, np.zeros(3, dtype=np.float32)
        elif verified:
            belief = None
        elif belief is not None:
            belief = np.asarray(belief, dtype=np.float32)
            if belief.shape != (3,) or not np.isfinite(belief).all() or (belief < 0).any() or belief.sum() <= 0:
                raise ValueError("Invalid tactical belief")
            belief = belief / belief.sum()
        identity = self._compute_hash_from_feat(feat)
        sample = KillerSample(feat, label, target_move, policy, candidate_mask, identity, verified, belief)
        with self.lock:
            return self._insert_sample(sample)

    def add_win_sample(self, feat, target_move, candidate_mask, target_probs=None, state_hash=None, verified=False):
        self.add_observation(feat, 0, candidate_mask, target_move, target_probs, state_hash, verified)

    def add_loss_sample(self, feat, candidate_mask, target_move=-1, target_probs=None, state_hash=None, verified=False):
        self.add_observation(feat, 1, candidate_mask, target_move, target_probs, state_hash, verified)

    def is_ready_for_training(self, batch_size: int = 32, min_multiplier: int = 2) -> bool:
        with self.lock:
            counts = [len(self.win_buffer), len(self.loss_buffer), len(self.none_buffer)]
            return sum(counts) >= batch_size * min_multiplier and sum(n > 0 for n in counts) >= 2

    def sample_packed_batch(
        self,
        batch_size: int = 32,
        device: Optional[torch.device] = None,
    ) -> Dict[str, Any]:
        """
        Pure 1D Token-Packed Varlen Batch Sampling for Killer AI (Zero 2D Spatial Padding).
        Packs arbitrary board sizes directly into (Total_Tokens, 21) token streams.
        """
        if batch_size < 1:
            raise ValueError("Tactical batch size must be positive")
        coords = [0.0, -1.0, 1.0]
        mu = random.uniform(-0.35, 0.35)
        sigma = 1.20
        raw_weights = [math.exp(-((x - mu) ** 2) / (2.0 * sigma * sigma)) + 0.15 for x in coords]
        sum_w = sum(raw_weights)
        class_probs = [w / sum_w for w in raw_weights]

        with self.lock:
            pools = (self.win_buffer, self.loss_buffer, self.none_buffer)
            sizes = tuple(map(len, pools))
            labeled_count = sum(sizes)
            if not labeled_count and not self.policy_buffer:
                raise ValueError("Cannot sample from an empty KillerReplayBuffer.")

            # Never backfill missing value rows with policy-only rows. Reserve
            # at most roughly 10% (one for small batches); a labeled singleton
            # always wins precedence over a policy-only sample.
            policy_limit = max(1, batch_size // 10) if batch_size > 1 or not labeled_count else 0
            n_policy = min(policy_limit, len(self.policy_buffer))
            target_count = min(batch_size - n_policy, labeled_count)
            quotas = [int(round(target_count * p)) for p in class_probs]
            quotas[int(np.argmax(class_probs))] += target_count - sum(quotas)

            samples = []
            selected = []
            start = 0
            for pool, size, quota in zip(pools, sizes, quotas):
                indices = random.sample(range(size), min(quota, size))
                samples.extend(pool[i] for i in indices)
                selected.extend(start + i for i in indices)
                start += size
            # Rank-select from remaining indices only, avoiding duplicates
            # during quota backfill without scanning/materializing the pools.
            selected.sort()
            blocked = [index - rank for rank, index in enumerate(selected)]
            need = target_count - len(samples)
            for i in random.sample(range(labeled_count - len(selected)), need):
                i += bisect_right(blocked, i)
                for pool, size in zip(pools, sizes):
                    if i < size:
                        samples.append(pool[i])
                        break
                    i -= size
            samples.extend(self.policy_buffer[i] for i in random.sample(range(len(self.policy_buffer)), n_policy))
            random.shuffle(samples)

        tokens_list = []
        cu_seqlens = [0]
        grid_y_list = []
        grid_x_list = []
        sample_indices_list = []
        policies_packed_list = []
        cand_masks_packed_list = []
        policy_masks_list = []
        outcomes_list = []
        beliefs = []
        targets_list = []
        max_seqlen = 0
        total_tokens = 0

        for b_idx, s in enumerate(samples):
            raw_st = s.feat.astype(np.float32) / 100 if s.feat.dtype == np.int8 else s.feat.astype(np.float32).copy()
            cur_C, cur_H, cur_W = raw_st.shape
            N = cur_H

            raw_m = s.candidate_mask.reshape(N, N).copy()
            if s.target_probs is not None:
                raw_pi = s.target_probs.astype(np.float32).reshape(N, N)
                if raw_pi.sum() > 0:
                    raw_pi /= raw_pi.sum()
                has_policy = True
            elif 0 <= s.target_move < N * N:
                raw_pi = np.zeros((N, N), dtype=np.float32)
                raw_pi[s.target_move // N, s.target_move % N] = 1.0
                has_policy = True
            else:
                raw_pi = np.zeros((N, N), dtype=np.float32)
                has_policy = False

            k = random.randint(0, 7)
            rot_k = k % 4
            flip = (k >= 4)

            if rot_k > 0:
                raw_st = np.rot90(raw_st, rot_k, axes=(1, 2))
                raw_m = np.rot90(raw_m, rot_k)
                if has_policy:
                    raw_pi = np.rot90(raw_pi, rot_k)

            if flip:
                raw_st = np.flip(raw_st, axis=2)
                raw_m = np.fliplr(raw_m)
                if has_policy:
                    raw_pi = np.fliplr(raw_pi)

            seqlen_b = N * N
            max_seqlen = max(max_seqlen, seqlen_b)

            tokens_b = np.ascontiguousarray(raw_st.reshape(cur_C, seqlen_b).T, dtype=np.float32)
            tokens_list.append(tokens_b)

            outcomes_list.append(s.outcome_label if s.belief.any() else -100)
            beliefs.append(s.belief)
            targets_list.append(int(np.argmax(raw_pi.flatten())) if has_policy else -1)

            gy, gx = self._get_grid_coords(N, N)
            grid_y_list.append(gy)
            grid_x_list.append(gx)
            sample_indices_list.append(np.full(seqlen_b, b_idx, dtype=np.int64))

            cand_masks_packed_list.append(raw_m.flatten())
            policies_packed_list.append(raw_pi.flatten() if has_policy else np.zeros(seqlen_b, dtype=np.float32))
            policy_masks_list.append(np.full(seqlen_b, 1.0 if has_policy else 0.0, dtype=np.float32))

            total_tokens += seqlen_b
            cu_seqlens.append(total_tokens)

        return {
            "board_features": torch.from_numpy(np.concatenate(tokens_list, axis=0)).to(device=device, dtype=torch.float32),
            "cu_seqlens": torch.tensor(cu_seqlens, dtype=torch.int32, device=device),
            "grid_y": torch.from_numpy(np.concatenate(grid_y_list, axis=0)).to(device=device),
            "grid_x": torch.from_numpy(np.concatenate(grid_x_list, axis=0)).to(device=device),
            "sample_indices": torch.from_numpy(np.concatenate(sample_indices_list, axis=0)).to(device=device),
            "max_seqlen": int(max_seqlen),
            "outcomes": torch.tensor(outcomes_list, dtype=torch.long, device=device),
            "outcome_mask": torch.tensor([label >= 0 for label in outcomes_list], dtype=torch.bool, device=device),
            "outcome_targets": torch.as_tensor(np.stack(beliefs), dtype=torch.float32, device=device),
            "target_policies_packed": torch.from_numpy(np.concatenate(policies_packed_list, axis=0)).to(device=device, dtype=torch.float32),
            "candidate_mask_packed": torch.from_numpy(np.concatenate(cand_masks_packed_list, axis=0)).to(device=device, dtype=torch.bool),
            "target_policy_masks": torch.from_numpy(np.concatenate(policy_masks_list, axis=0)).to(device=device, dtype=torch.float32),
            "targets": torch.tensor(targets_list, dtype=torch.long, device=device),
        }

    def sample_batch(self, batch_size: int = 32) -> Dict[str, Any]:
        """Convenience wrapper for sample_packed_batch."""
        return self.sample_packed_batch(batch_size=batch_size)

    def __len__(self) -> int:
        with self.lock:
            return sum(len(getattr(self, f"{name}_buffer")) for name in _LANES)

    @property
    def dedup_stats(self) -> Dict[str, Any]:
        with self.lock:
            total_unique = len(self)
            total_seen = self.total_inserted
            dedup_rate = (self.total_merged / max(1, total_seen + self.total_merged)) * 100.0
            return {
                "unique_states": total_unique,
                "total_inserted": total_seen,
                "total_merged": self.total_merged,
                "dedup_rate_pct": dedup_rate,
                "win_count": len(self.win_buffer),
                "loss_count": len(self.loss_buffer),
                "none_count": len(self.none_buffer),
                "policy_only_count": len(self.policy_buffer),
            }

    def save_to_disk(self, filepath: str):
        """Serialize typed schema 8; snapshots borrow pages until disk I/O finishes."""
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._io_lock:
            pinned = []
            try:
                with self.lock:
                    data = {"schema_version": _REPLAY_VERSION}
                    for name in _LANES:
                        pool = getattr(self, f"{name}_buffer")
                        data[f"{name}_buffer"] = pool.snapshot()
                        pinned.append(pool)
                        data[f"{name}_pos"] = getattr(self, f"{name}_pos")
                    data.update(total_inserted=self.total_inserted, total_merged=self.total_merged)
                self._write_snapshot(data, path)
            finally:
                with self.lock:
                    for pool in pinned:
                        pool.release()

    def _write_snapshot(self, data, path):
        primary = path.resolve()
        save_with_backup(data, path, self._damaged_primary)
        if self._damaged_primary == primary:
            self._damaged_primary = None

    def _load_typed(self, data):
        loaded = KillerReplayBuffer(self.max_capacity)
        version = data["schema_version"]
        source_hashes = set()
        source_count = 0
        for name in (_LANES if version == _REPLAY_VERSION else _VALUE_LANES):
            pool = KillerReplayPool.restore(
                KillerSample, data[f"{name}_buffer"],
                2 if name == "policy" else _VALUE_LANES.index(name),
                allow_policy_only=(version == 7 and name == "none"),
                policy_lane=(name == "policy"),
                allow_verified_none=(version == _REPLAY_VERSION),
            )
            source_count += len(pool)
            pos = data.get(f"{name}_pos", 0)
            if type(pos) is not int or not (0 <= pos < max(1, len(pool))):
                raise ValueError("Invalid tactical ring cursor")
            hashes = [pool.identity(i) for i in range(len(pool))]
            for h in hashes:
                if h in source_hashes:
                    raise ValueError("Duplicate tactical state hash")
                source_hashes.add(h)
            mixed = name == "none" and version == 7 and pool.has_policy_only()
            if not mixed and pool.capacity == getattr(loaded, f"cap_{name}"):
                # No normalization, replay quantization or ring rotation on
                # reopening; the next eviction and seeded sample stay exact.
                setattr(loaded, f"{name}_buffer", pool)
                setattr(loaded, f"{name}_pos", pos)
                loaded.hash_to_slot.update((h, (name, i)) for i, h in enumerate(hashes))
            else:
                for offset in range(len(pool)):
                    sample = pool[(pos + offset) % len(pool)]
                    loaded._insert_to_circular_pool(sample, self._lane(sample))
        for field in ("total_inserted", "total_merged"):
            value = data[field]
            if type(value) is not int or value < 0:
                raise ValueError("Invalid tactical replay count")
            setattr(loaded, field, value)
        if loaded.total_inserted < source_count:
            raise ValueError("Invalid tactical inserted count")
        return loaded

    def _install_loaded(self, loaded):
        with self.lock:
            for name in _LANES:
                for suffix in ("buffer", "pos"):
                    attr = f"{name}_{suffix}"
                    setattr(self, attr, getattr(loaded, attr))
            for field in ("total_inserted", "total_merged", "hash_to_slot"):
                setattr(self, field, getattr(loaded, field))
            return len(self)

    def load_from_disk(self, filepath: str) -> int:
        """Validate/rebuild off to the side, then publish or try the previous file."""
        with self._io_lock:
            primary = Path(filepath)
            for path in (primary, Path(f"{filepath}.bak")):
                if not path.exists():
                    continue
                try:
                    data = read_replay(path, legacy_sample=KillerSample)
                    version = data.get("schema_version", 1)
                    if version in (5, 6, 7, _REPLAY_VERSION):
                        return self._install_loaded(self._load_typed(data))
                    if version not in (1,2,3,4):
                        raise ValueError("Unknown killer replay schema")
                    legacy = version < 4
                    if legacy:
                        from engine import genius_tss_ext
                        from engine.gomoku_board import GomokuBoard
                        from model.killer_feature_encoder import KillerFeatureEncoder
                        encoder, solvers = KillerFeatureEncoder(), {}
                    loaded = KillerReplayBuffer(self.max_capacity)
                    for name in ("win", "loss", "none"):
                        pool = data[f"{name}_buffer"]
                        # Saved ring position identifies the next (oldest)
                        # item, even when train-time capacity has changed.
                        pos = data.get(f"{name}_pos", 0)
                        if not isinstance(pos,int) or not 0 <= pos <= len(pool):
                            raise ValueError("Invalid ring cursor")
                        if pos and len(pool):
                            pool = pool[pos:] + pool[:pos]
                        for sample in pool:
                            feat = _killer_feature_layout(sample.feat)
                            mask = np.asarray(sample.candidate_mask, dtype=bool).reshape(-1)
                            if mask.size != feat.shape[1] ** 2 or sample.outcome_label not in (0,1,2):
                                raise ValueError("Invalid tactical sample")
                            move = sample.target_move
                            if not 0 <= move < mask.size or not mask[move]:
                                move = -1
                            probs = getattr(sample,"target_probs",None)
                            if probs is not None:
                                probs = np.asarray(probs, dtype=np.float32).reshape(-1)
                                if probs.size != mask.size or not np.isfinite(probs).all():
                                    raise ValueError("Invalid tactical policy")
                                probs *= mask
                                probs = probs / probs.sum() if probs.sum()>0 else None
                            verified = getattr(sample,"verified",False)
                            belief = getattr(sample,"belief",None)
                            if not hasattr(sample,"verified"):
                                belief = 0.6*np.eye(3,dtype=np.float32)[sample.outcome_label]+np.float32(0.4/3)
                            if legacy:
                                # Rebuild deterministically from the board, never from labels.
                                n = feat.shape[1]
                                board = GomokuBoard(n)
                                board.current_player = 1 if feat[6, 0, 0] > 0 else -1
                                board.board = (feat[0] > 0).astype(np.int32) * board.current_player
                                board.board -= (feat[1] > 0).astype(np.int32) * board.current_player
                                if n not in solvers:
                                    solvers[n] = genius_tss_ext.GeniusPastimeSolver(n)
                                feat, _, _ = encoder.encode(board, solvers[n])
                                mask = (feat[7] > 0.5).reshape(-1)
                            if probs is not None and legacy:
                                probs *= mask
                                probs = probs / probs.sum() if probs.sum() > 0 else None
                            if move >= 0 and not mask[move]:
                                move = -1
                            item = KillerSample(feat,sample.outcome_label,move,probs,mask,
                                                self._compute_hash_from_feat(feat),verified,belief)
                            loaded._insert_sample(item)
                    loaded.total_inserted = max(loaded.total_inserted, data.get("total_inserted",0))
                    loaded.total_merged += data.get("total_merged",0)
                    return self._install_loaded(loaded)
                except Exception as error:
                    if path == primary:
                        self._damaged_primary = primary.resolve()
                    print(f"Warning loading KillerReplayBuffer from {path}: {error}")
            return 0
