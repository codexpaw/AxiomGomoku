"""Typed tactical replay pages with one pinned copy-on-write disk snapshot."""
from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache

import numpy as np


PAGE_ROWS = 128


@lru_cache(maxsize=32)
def _dtype(side):
    cells = side * side
    return np.dtype([
        ("feat", "i1", (21, side, side)), ("mask", "?", (cells,)),
        ("policy", "<f2", (cells,)), ("belief", "<f4", (3,)),
        ("state_hash", "<u8"), ("target_move", "<i4"), ("outcome", "u1"),
        ("verified", "?"), ("has_policy", "?"),
    ])


class _Page:
    def __init__(self, side):
        self.side = side
        self.rows = np.zeros(PAGE_ROWS, dtype=_dtype(side))
        self.used = self.live = 0
        self.free = []


class KillerReplayPool(Sequence):
    """Logical ring indexing atop pages grouped by board size; caller locks writes."""
    def __init__(self, capacity, sample_type):
        self.capacity = capacity
        self.sample_type = sample_type
        self._length = 0
        self._order = np.empty(capacity, dtype=np.int32)
        self._pages = {}
        self._available = defaultdict(set)
        self._pinned = None
        self._next_page = 0
        self._recycled = []

    def __len__(self):
        return self._length

    def _index(self, index):
        if index < 0:
            index += self._length
        if not 0 <= index < self._length:
            raise IndexError(index)
        return index

    def _slot(self, index):
        return divmod(int(self._order[self._index(index)]), PAGE_ROWS)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self._length))]
        i, row = self._slot(index)
        record = self._pages[i].rows[row].copy()
        return self.sample_type(
            record["feat"], int(record["outcome"]), int(record["target_move"]),
            record["policy"] if record["has_policy"] else None, record["mask"],
            int(record["state_hash"]), bool(record["verified"]), record["belief"],
        )

    def identity(self, index):
        key, row = self._slot(index)
        return int(self._pages[key].rows["state_hash"][row])

    def has_policy_only(self):
        """Detect mixed v7 NONE pages without unpacking whole samples."""
        for slot in self._order[:self._length]:
            key, row = divmod(int(slot), PAGE_ROWS)
            if not self._pages[key].rows["belief"][row].any():
                return True
        return False

    def _allocate(self, side):
        options = self._available[side]
        if options:
            key = options.pop()
            page = self._pages[key]
        else:
            if self._recycled:
                key = self._recycled.pop()
            else:
                key = self._next_page
                self._next_page += 1
            page = self._pages[key] = _Page(side)
        if page.free:
            row = page.free.pop()
        else:
            row = page.used
            page.used += 1
        page.live += 1
        if page.free or page.used < PAGE_ROWS:
            options.add(key)
        return key, row

    def _free(self, key, row):
        page = self._pages[key]
        page.live -= 1
        if page.live:
            page.free.append(row)
            self._available[page.side].add(key)
        else:
            self._available[page.side].discard(key)
            del self._pages[key]
            self._recycled.append(key)

    @staticmethod
    def _validate_sample(sample):
        side = sample.feat.shape[1]
        if sample.feat.shape != (21, side, side) or sample.candidate_mask.shape != (side * side,):
            raise ValueError("Invalid tactical feature/mask shape")
        if sample.target_probs is not None and sample.target_probs.shape != (side * side,):
            raise ValueError("Invalid tactical policy shape")
        if sample.state_hash is None or not 0 <= sample.state_hash < (1 << 64):
            raise ValueError("Invalid tactical state hash")
        return side

    def _write(self, index, key, row, sample):
        page = self._pages[key]
        if self._pinned is not None and id(page.rows) in self._pinned:
            page.rows = page.rows.copy()
        page.rows[row] = (
            sample.feat, sample.candidate_mask, 0 if sample.target_probs is None else sample.target_probs,
            sample.belief, sample.state_hash, sample.target_move, sample.outcome_label,
            sample.verified, sample.target_probs is not None,
        )
        self._order[index] = key * PAGE_ROWS + row

    def append(self, sample):
        if self._length >= self.capacity:
            raise IndexError("tactical replay pool is full")
        key, row = self._allocate(self._validate_sample(sample))
        self._write(self._length, key, row, sample)
        self._length += 1

    def __setitem__(self, index, sample):
        index = self._index(index)
        side = self._validate_sample(sample)
        key, row = self._slot(index)
        if self._pages[key].side != side:
            self._free(key, row)
            key, row = self._allocate(side)
        self._write(index, key, row, sample)

    def swap_remove(self, index):
        index = self._index(index)
        key, row = self._slot(index)
        self._length -= 1
        self._order[index] = self._order[self._length]
        self._free(key, row)

    def snapshot(self):
        if self._pinned is not None:
            raise RuntimeError("Tactical replay snapshot already pinned")
        pages = {key:(page.side, page.rows[:page.used]) for key, page in self._pages.items()}
        slots = self._order[:self._length].copy()
        self._pinned = {id(page.rows) for page in self._pages.values()}
        return {"slots": slots, "pages": pages, "capacity": self.capacity}

    def release(self):
        self._pinned = None

    @classmethod
    def restore(cls, sample_type, data, label, *, allow_policy_only=False,
                policy_lane=False, allow_verified_none=False):
        capacity = data["capacity"]
        slots, pages = data["slots"], data["pages"]
        if type(capacity) is not int or not 1 <= capacity <= 10_000_000:
            raise ValueError("Invalid saved tactical capacity")
        if (not isinstance(slots,np.ndarray) or slots.ndim != 1 or slots.dtype != np.int32
                or len(slots) > capacity or not isinstance(pages,dict) or len(pages) > len(slots)):
            raise ValueError("Invalid saved tactical slots")
        live = defaultdict(set)
        for slot in slots:
            key, row = divmod(int(slot), PAGE_ROWS)
            if key < 0 or key not in pages or row in live[key]:
                raise ValueError("Invalid tactical page reference")
            live[key].add(row)
        if live.keys() != pages.keys():
            raise ValueError("Unreferenced tactical replay page")
        pool = cls(capacity, sample_type)
        for key, (side, rows) in pages.items():
            used = len(rows)
            if (type(side) is not int or not 1 <= side <= 255
                    or not isinstance(rows,np.ndarray) or rows.ndim != 1 or used > PAGE_ROWS
                    or rows.dtype != _dtype(side) or max(live[key]) >= used):
                raise ValueError("Invalid tactical page payload")
            shown = rows[list(live[key])]
            move = shown["target_move"]
            unlabeled = ~shown["belief"].any(axis=1)
            if ((policy_lane and not unlabeled.all())
                    or (unlabeled.any() and (
                        not (policy_lane or allow_policy_only) or label != 2
                        or np.any(unlabeled & (shown["verified"] | ~(shown["has_policy"] | (move >= 0))))
                    ))):
                raise ValueError("Invalid policy-only tactical sample")
            if ((shown["outcome"] != label).any()
                    or (label == 2 and not allow_verified_none and shown["verified"].any())
                    or not np.isfinite(shown["belief"]).all() or (shown["belief"] < 0).any()
                    or not np.isfinite(shown["policy"][shown["has_policy"]]).all()):
                raise ValueError("Invalid tactical labels or targets")
            if allow_verified_none:
                # v8 certified values are exact one-hot outcomes, including
                # neutral. The upstream proof itself is the producer's job.
                expected = np.eye(3, dtype=np.float32)[label]
                if (shown["belief"][shown["verified"]] != expected).any():
                    raise ValueError("Invalid certified tactical belief")
            if ((move < -1) | (move >= side*side)).any():
                raise ValueError("Invalid tactical move index")
            selected = np.flatnonzero(move >= 0)
            if not np.all(shown["mask"][selected, move[selected]]):
                raise ValueError("Tactical move outside candidate mask")
            page = pool._pages[key] = _Page(side)
            page.rows[:used] = rows
            page.used, page.live = used, len(live[key])
            page.free = [i for i in range(used) if i not in live[key]]
            if page.free or used < PAGE_ROWS:
                pool._available[side].add(key)
        pool._length = len(slots)
        pool._order[:pool._length] = slots
        pool._next_page = max(live,default=-1) + 1
        return pool
