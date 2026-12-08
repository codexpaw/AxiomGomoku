"""Object-free replay snapshots; narrowly restricted reader for old local replays."""
import json
import math
import os
import pickle
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_STORED

import numpy as np

from training.persistence import atomic_file


_MANIFEST = "replay.json"
_FORMAT = "gomoku-replay/1"
# A page has at most a few MiB at supported board sizes. Bounds are checked
# before parsing or allocating, including the NPY header's logical byte count.
_MAX_MANIFEST = 32 << 20
_MAX_ENTRY = 128 << 20
_MAX_TOTAL = 32 << 30


def write_replay(data, path):
    """Stream arrays directly from pinned pages; never serialize Python objects."""
    with atomic_file(path, "wb") as output, ZipFile(output, "w", ZIP_STORED) as archive:
        counter = 0

        def encode(value):
            nonlocal counter
            if isinstance(value, np.ndarray):
                if value.dtype.hasobject:
                    raise ValueError("Object arrays are not replay data")
                key = counter
                counter += 1
                with archive.open(f"{key}.npy", "w", force_zip64=True) as dest:
                    np.lib.format.write_array(dest, value, allow_pickle=False)
                return ["a", key]
            if isinstance(value, dict):
                return ["d", [[key, encode(v)] for key, v in value.items()]]
            if isinstance(value, (list, tuple)):
                return ["l", [encode(v) for v in value]]
            if value is None or type(value) in (int, float, bool, str):
                return value
            raise TypeError(f"Unsupported replay field: {type(value).__name__}")

        payload = json.dumps([_FORMAT, encode(data)], allow_nan=False, separators=(",", ":"))
        if len(payload) > _MAX_MANIFEST:
            raise ValueError("Replay manifest too large")
        archive.writestr(_MANIFEST, payload)


def _read_arrays(archive):
    info = archive.getinfo(_MANIFEST)
    if info.file_size > _MAX_MANIFEST:
        raise ValueError("Replay manifest too large")
    fmt, tree = json.loads(archive.read(info))
    if fmt != _FORMAT:
        raise ValueError("Unknown replay archive format")
    remaining = set(archive.namelist()) - {_MANIFEST}

    def decode(value):
        if value is None or type(value) in (int, bool, str):
            return value
        if type(value) is float and math.isfinite(value):
            return value
        tag, content = value
        if tag == "a" and type(content) is int and content >= 0:
            name = f"{content}.npy"
            remaining.remove(name)
            info = archive.getinfo(name)
            if info.file_size > _MAX_ENTRY:
                raise ValueError("Replay page byte limit exceeded")
            with archive.open(info) as source:
                fmt = np.lib.format.read_magic(source)
                if fmt == (1, 0):
                    shape, _, dtype = np.lib.format.read_array_header_1_0(source)
                elif fmt == (2, 0):
                    shape, _, dtype = np.lib.format.read_array_header_2_0(source)
                else:
                    raise ValueError("Unsupported replay page version")
                if (dtype.hasobject or len(shape) != 1 or shape[0] < 0
                        or shape[0] * dtype.itemsize != info.file_size - source.tell()):
                    raise ValueError("Invalid replay page header")
                source.seek(0)
                return np.lib.format.read_array(source, allow_pickle=False)
        if tag == "l":
            return [decode(v) for v in content]
        if tag == "d":
            result = {}
            for key, v in content:
                if type(key) not in (int, str) or key in result:
                    raise ValueError("Invalid or duplicate replay field")
                result[key] = decode(v)
            return result
        raise ValueError("Unknown replay field type")

    data = decode(tree)
    if remaining or type(data) is not dict:
        raise ValueError("Replay manifest and archive do not agree")
    return data


def _read_legacy(archive, legacy_sample):
    # Historical torch.save archives of these replay pools contain NumPy arrays
    # inline in data.pkl; no Torch storages are necessary. Never invoke torch.load
    # for this format, so package deserializers/persistent IDs cannot run.
    names = archive.namelist()
    candidates = [n for n in names if n.count("/") == 1 and n.endswith("/data.pkl")]
    if len(candidates) != 1 or any("/data/" in n for n in names):
        raise ValueError("Unsupported legacy replay container")
    # NumPy 1.x writes numpy.core, NumPy 2.x numpy._core.
    core = np._core if hasattr(np, "_core") else np.core
    allowed = {("numpy", "dtype"): np.dtype, ("numpy", "ndarray"): np.ndarray}
    def reconstruct(array_type, shape, dtype):
        if array_type is not np.ndarray or shape != (0,) or dtype not in ("b", b"b"):
            raise pickle.UnpicklingError("Invalid legacy replay array constructor")
        return core.multiarray._reconstruct(array_type, shape, dtype)

    def scalar(dtype, raw):
        if not isinstance(dtype, np.dtype) or dtype.hasobject or dtype.itemsize > 16:
            raise pickle.UnpicklingError("Invalid legacy replay scalar")
        return core.multiarray.scalar(dtype, raw)

    for prefix in ("numpy.core", "numpy._core"):
        allowed[prefix + ".multiarray", "_reconstruct"] = reconstruct
        allowed[prefix + ".multiarray", "scalar"] = scalar
    # Protocol 2 needs the bytes-to-Latin-1 bridge; fix the codec instead of
    # exposing the general-purpose codecs registry to deserialization.
    def bytes_latin1(value, encoding):
        if type(value) is not str or encoding not in ("latin1", "latin-1"):
            raise pickle.UnpicklingError("Invalid legacy replay byte encoding")
        return value.encode("latin1")

    allowed["_codecs", "encode"] = bytes_latin1
    if legacy_sample is not None:
        allowed["training.killer_replay_buffer", "KillerSample"] = legacy_sample

    class LegacyReader(pickle._Unpickler):
        # Extension resolution may bypass find_class through the global cache.
        dispatch = pickle._Unpickler.dispatch.copy()

        def load_reduce(self):
            args = self.stack.pop()
            fn = self.stack[-1]
            if fn not in (reconstruct, scalar, bytes_latin1, np.dtype):
                raise pickle.UnpicklingError("Unsupported legacy replay constructor")
            self.stack[-1] = fn(*args)

        def load_newobj(self):
            args = self.stack.pop()
            cls = self.stack.pop()
            if legacy_sample is None or cls is not legacy_sample or args != ():
                raise pickle.UnpicklingError("Unsupported legacy replay object")
            self.append(cls.__new__(cls))

        def load_build(self):
            value, state = self.stack[-2:]
            if type(value) is np.ndarray:
                version, shape, dtype, _, raw = state
                if (len(shape) > 4 or any(type(x) is not int or x < 0 for x in shape)
                        or not isinstance(dtype, np.dtype) or dtype.hasobject
                        or type(raw) is not bytes
                        or math.prod(shape) * dtype.itemsize != len(raw)
                        or len(raw) > _MAX_ENTRY):
                    raise pickle.UnpicklingError("Invalid legacy replay array data")
                if version != 1:
                    raise pickle.UnpicklingError("Unsupported legacy replay array version")
            elif isinstance(value, np.dtype):
                pass  # Structured dtype metadata; actual storage is checked above.
            elif legacy_sample is None or type(value) is not legacy_sample:
                raise pickle.UnpicklingError("Unsupported legacy replay object state")
            super().load_build()

        def reject(self):
            raise pickle.UnpicklingError("Unsupported legacy replay construction opcode")

        dispatch[pickle.REDUCE[0]] = load_reduce
        dispatch[pickle.NEWOBJ[0]] = load_newobj
        dispatch[pickle.BUILD[0]] = load_build
        for op in (pickle.NEWOBJ_EX, pickle.OBJ, pickle.INST, pickle.NEXT_BUFFER, pickle.READONLY_BUFFER):
            dispatch[op[0]] = reject

        def find_class(self, module, name):
            try:
                return allowed[module, name]
            except KeyError:
                raise pickle.UnpicklingError(f"Unsupported legacy replay type: {module}.{name}") from None

        def get_extension(self, code):
            raise pickle.UnpicklingError("Extensions are not permitted in legacy replays")

        def persistent_load(self, pid):
            raise pickle.UnpicklingError("External object references are not legacy replay data")

    with archive.open(candidates[0]) as stream:
        class BoundedStream:
            def read(self, n):
                if n < 0 or n > _MAX_ENTRY:
                    raise pickle.UnpicklingError("Legacy replay record is too large")
                return stream.read(n)

            def readline(self):
                return stream.readline(4096)

        value = LegacyReader(BoundedStream()).load()
        if stream.read(1) or type(value) is not dict:
            raise ValueError("Invalid legacy replay payload")
        return value


def read_replay(path, *, legacy_sample=None):
    with ZipFile(path, "r") as archive:
        entries = archive.infolist()
        names = {info.filename for info in entries}
        if (len(names) != len(entries) or len(entries) > 250_000
                or sum(info.file_size for info in entries) > _MAX_TOTAL):
            raise ValueError("Invalid or oversized replay archive")
        if _MANIFEST in names:
            return _read_arrays(archive)
        return _read_legacy(archive, legacy_sample)


def save_with_backup(data, path, damaged_primary=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".replay-", dir=path.parent) as tmp:
        previous = Path(tmp) / "previous"
        if path.is_file() and path.resolve() != damaged_primary:
            try:
                os.link(path, previous)
            except OSError:
                with path.open("rb") as source, previous.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
                    dest.flush()
                    os.fsync(dest.fileno())
        write_replay(data, path)
        if previous.exists():
            os.replace(previous, Path(f"{path}.bak"))
            if hasattr(os, "O_DIRECTORY"):
                fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(fd)
                finally:
                    os.close(fd)
