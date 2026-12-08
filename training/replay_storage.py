"""Typed replay pages with copy-on-write snapshots for the disk worker."""

from collections import defaultdict
from collections.abc import Sequence
from functools import lru_cache

import numpy as np

from model.board_features import LEGACY_MAIN_CHANNELS, MAIN_LIVE_COUNT, MAIN_LIVE_COLUMNS, compact_main_planes


PAGE_ROWS = 128


@lru_cache(maxsize=32)
def _dtype(side, channels=MAIN_LIVE_COUNT):
    cells = side * side
    return np.dtype([
        ("state", "i1", (channels, side, side)), ("policy", "<f4", (cells,)),
        ("future_ownership", "i1", (cells, 4)), ("next_shape_loc", "<f4", (cells,)),
        ("value", "<f4", (1,)), ("wdl", "<f4", (3,)),
        ("moves_left", "<f4"), ("search_value", "<f4"), ("next_shape_mask", "<f4"),
        ("state_hash", "<u8"), ("size", "u1"), ("policy_valid", "?"),
    ])


class _Page:
    def __init__(self, side, data=None):
        self.side = side
        self.data = np.zeros(PAGE_ROWS, dtype=_dtype(side))
        self.used = 0 if data is None else len(data)
        if data is not None:
            self.data[:self.used] = data
        self.live = 0
        self.free = []


class ReplayPool(Sequence):
    def __init__(self, capacity, phase, full):
        self.capacity, self.phase, self.full = capacity, phase, full
        self.order = np.empty(capacity, dtype=np.int32)
        self.draws = np.empty(capacity, dtype=bool)
        self.length = 0
        self.pages = {}
        self.available = defaultdict(set)
        self.pins = {}
        self.next_page = 0
        self.recycled = []

    def __len__(self):
        return self.length

    def _slot(self, index):
        if index < 0:
            index += self.length
        if not 0 <= index < self.length:
            raise IndexError(index)
        return divmod(int(self.order[index]), PAGE_ROWS)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return [self[i] for i in range(*index.indices(self.length))]
        page, row = self._slot(index)
        record = self.pages[page].data[row].copy()
        sample = {key: record[key] for key in record.dtype.names}
        sample["state_hash"] = int(sample["state_hash"])
        sample["size"] = int(sample["size"])
        for key in ("moves_left", "search_value"):
            sample[key] = None if np.isnan(record[key]) else float(record[key])
        sample["ownership"] = record["future_ownership"][:, 3]
        sample["is_full_search"] = self.full
        sample["phase_idx"] = self.phase
        sample["is_draw"] = bool(record["wdl"][1] >= 0.5)
        return sample

    def identity(self, index):
        page, row = self._slot(index)
        return int(self.pages[page].data["state_hash"][row])

    def decisive_indices(self):
        return np.flatnonzero(~self.draws[:self.length])

    def _allocate(self, side):
        options = self.available[side]
        if options:
            i = options.pop()
            page = self.pages[i]
        else:
            if self.recycled:
                i = self.recycled.pop()
            else:
                i = self.next_page
                self.next_page += 1
            page = self.pages[i] = _Page(side)
        if page.free:
            row = page.free.pop()
        else:
            row = page.used
            page.used += 1
        page.live += 1
        if page.free or page.used < PAGE_ROWS:
            options.add(i)
        return i, row

    def _free(self, i, row):
        page = self.pages[i]
        page.live -= 1
        if page.live:
            page.free.append(row)
            self.available[page.side].add(i)
        else:
            self.available[page.side].discard(i)
            del self.pages[i]
            self.recycled.append(i)

    def _write(self, index, i, row, sample):
        page = self.pages[i]
        if id(page.data) in self.pins:
            page.data = page.data.copy()
        rec = page.data[row]
        for key in ("state", "policy", "future_ownership", "next_shape_loc", "value", "wdl",
                    "size", "policy_valid", "next_shape_mask", "state_hash"):
            rec[key] = compact_main_planes(sample[key]) if key == "state" else sample[key]
        for key in ("moves_left", "search_value"):
            value = sample.get(key)
            rec[key] = np.nan if value is None else value
        self.order[index] = i * PAGE_ROWS + row
        self.draws[index] = rec["wdl"][1] >= 0.5

    def __setitem__(self, index, sample):
        if index < 0:
            index += self.length
        i, row = self._slot(index)
        side = sample["state"].shape[1]
        if self.pages[i].side != side:
            self._free(i, row)
            i, row = self._allocate(side)
        self._write(index, i, row, sample)

    def append(self, sample):
        if self.length >= self.capacity:
            raise IndexError("replay pool is full")
        i, row = self._allocate(sample["state"].shape[1])
        self._write(self.length, i, row, sample)
        self.length += 1

    def swap_remove(self, index):
        i, row = self._slot(index)
        self.length -= 1
        self.order[index] = self.order[self.length]
        self.draws[index] = self.draws[self.length]
        self._free(i, row)

    def snapshot(self):
        records = {}
        for i, page in self.pages.items():
            # Freeze the allocation, not the mutable page cursor.
            data = page.data
            token = id(data)
            self.pins[token] = self.pins.get(token, 0) + 1
            records[i] = (page.side, data[:page.used])
        return {"slots": self.order[:self.length].copy(), "pages": records}

    def release(self, snapshot):
        for _, rows in snapshot["pages"].values():
            token = id(rows.base)
            readers = self.pins[token] - 1
            if readers:
                self.pins[token] = readers
            else:
                del self.pins[token]

    @classmethod
    def restore(cls, capacity, phase, full, data):
        pool = cls(capacity, phase, full)
        slots = data["slots"]
        if len(slots) > capacity:
            raise ValueError("Saved replay exceeds current capacity")
        pool.length = len(slots)
        pool.order[:pool.length] = slots
        live = defaultdict(set)
        for index, slot in enumerate(slots):
            i, row = divmod(int(slot), PAGE_ROWS)
            if i not in data["pages"] or row >= len(data["pages"][i][1]) or row in live[i]:
                raise ValueError("Invalid replay page reference")
            live[i].add(row)
            pool.draws[index] = data["pages"][i][1]["wdl"][row, 1] >= 0.5
        for i, rows in live.items():
            side, stored = data["pages"][i]
            if (type(side) is not int or not 1 <= side <= 255 or stored.ndim != 1
                    or len(stored) > PAGE_ROWS):
                raise ValueError("Invalid replay page payload")
            if stored.dtype == _dtype(side, LEGACY_MAIN_CHANNELS):
                # Typed schemas 4/5 already zeroed these retired fields before
                # training. Preserve every target, hash, page reference and cursor.
                converted = np.empty(len(stored), dtype=_dtype(side))
                for name in converted.dtype.names:
                    converted[name] = (stored[name][:, MAIN_LIVE_COLUMNS]
                                       if name == "state" else stored[name])
                stored = converted
            elif stored.dtype != _dtype(side):
                raise ValueError("Invalid replay page dtype")
            page = pool.pages[i] = _Page(side, stored)
            page.live = len(rows)
            page.free = [row for row in range(page.used) if row not in rows]
            if page.free or page.used < PAGE_ROWS:
                pool.available[side].add(i)
        pool.next_page = max(pool.pages, default=-1) + 1
        return pool
