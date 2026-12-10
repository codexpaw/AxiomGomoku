from collections import deque
import pickle
from pathlib import Path
import threading
from zipfile import ZipFile

import numpy as np
import pytest
import torch

from training.replay_buffer import ReplayBuffer
from training.replay_storage import _dtype
from model.board_features import MAIN_LIVE_COLUMNS
from training.killer_replay_buffer import KillerReplayBuffer
from training import replay_archive

from test_replay_cleanup import game, args


def put_game(buf, seed):
    size = 9 if seed % 2 else 15
    states = game(size, 20, seed)
    buf.push_game(*args(states,size), board_size=size,
                  is_full_search=[i%3==0 for i in range(len(states))])


def test_main_legacy_typed_cow_exact(tmp_path, monkeypatch):
    source = ReplayBuffer(80)
    for seed in range(10):
        put_game(source, seed)
    original = dict(source.hash_to_slot)
    assert original
    p = tmp_path/"main.pt"
    # Actual schema-4 torch ZIP layout, with mixed board sizes and overwritten rows.
    with source._snapshot() as data:
        legacy = {**data, "schema_version": 4}
        for name in ("full", "fast"):
            legacy_pools = []
            for snapshot in data[f"phase_{name}_buffers"]:
                pages = {}
                for key, (side, rows) in snapshot["pages"].items():
                    old = np.zeros(len(rows), dtype=_dtype(side, 10))
                    for field in old.dtype.names:
                        if field == "state":
                            old[field][:, MAIN_LIVE_COLUMNS] = rows[field]
                            old[field][:, 2:6] = 63  # Inputs historically zeroed these.
                        else:
                            old[field] = rows[field]
                    pages[key] = (side, old)
                legacy_pools.append({**snapshot,"pages":pages})
            legacy[f"phase_{name}_buffers"] = legacy_pools
        torch.save(legacy, p, pickle_protocol=4)
    clone = ReplayBuffer(80)
    assert clone.load_from_disk(p) == len(original)
    assert clone.hash_to_slot == original
    assert clone.phase_pos_full == source.phase_pos_full and clone.phase_pos_fast == source.phase_pos_fast

    real_write = replay_archive.write_replay
    entered, advance = threading.Event(), threading.Event()
    errors = []

    def save_paused(data, path):
        entered.set()
        assert advance.wait(5)
        real_write(data, path)

    def writer():
        try:
            source.save_to_disk(p)
        except Exception as exc:
            errors.append(exc)

    monkeypatch.setattr(replay_archive, "write_replay", save_paused)
    thread = threading.Thread(target=writer)
    thread.start()
    try:
        assert entered.wait(5)
        put_game(source, 51)
        assert source.hash_to_slot != original
    finally:
        advance.set()
        thread.join(5)
    assert not thread.is_alive() and not errors
    assert replay_archive.read_replay(p)["schema_version"] == 6
    repaired = ReplayBuffer(80)
    assert repaired.load_from_disk(p) == len(original)
    assert repaired.hash_to_slot == original
    p.write_bytes(b"Damaged archive")
    assert repaired.load_from_disk(p) == len(original)
    repaired.save_to_disk(p)
    assert replay_archive.read_replay(Path(f"{p}.bak"))["schema_version"] == 4
    assert ReplayBuffer(80).load_from_disk(p) == len(original)


@pytest.mark.parametrize("buffer", [ReplayBuffer, KillerReplayBuffer])
@pytest.mark.parametrize("protocol", [2, 4])
def test_legacy_disallows_unrelated_class_and_preserves_backup(tmp_path, buffer, protocol):
    path = tmp_path/"replay.pt"
    buf = buffer(80)
    buf.save_to_disk(path)
    buf.save_to_disk(path)
    torch.save({"unrelated": deque([1])}, path, pickle_protocol=protocol)
    with pytest.raises(pickle.UnpicklingError, match="Unsupported legacy replay type"):
        replay_archive.read_replay(path)
    assert buf.load_from_disk(path) == 0  # Known valid, empty backup.
    assert buf._damaged_primary == path.resolve()
    buf.save_to_disk(path)
    with ZipFile(path) as archive:
        assert "replay.json" in archive.namelist()
        assert not any(name.endswith(".pkl") for name in archive.namelist())
    expected_version = 8 if buffer is KillerReplayBuffer else 6
    assert replay_archive.read_replay(Path(f"{path}.bak"))["schema_version"] == expected_version


def test_new_format_rejects_object_arrays(tmp_path):
    with pytest.raises(ValueError, match="Object arrays"):
        replay_archive.write_replay({"invalid": np.array([None], dtype=object)}, tmp_path/"p")
    assert not (tmp_path/"p").exists()
