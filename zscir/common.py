"""Small deterministic artifacts. The completion marker is always written last."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(obj):
    return hashlib.sha256(encode(obj).encode()).hexdigest()


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_versions():
    return {
        str(p.relative_to(PROJECT)): file_hash(p)
        for folder in ("zscir", "baseline")
        for p in sorted((PROJECT / folder).glob("*.py"))
    }


@contextmanager
def atomic(path, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    options = {} if binary else {"encoding": "utf-8", "newline": ""}
    with tempfile.NamedTemporaryFile(
        mode="wb" if binary else "w", dir=path.parent, suffix=".tmp", delete=False, **options
    ) as stream:
        try:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            Path(stream.name).unlink(missing_ok=True)
            raise
    os.replace(stream.name, path)


def save(path, obj):
    with atomic(path) as f:
        json.dump(obj, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save_lines(path, rows):
    with atomic(path) as f:
        for row in rows:
            f.write(encode(row) + "\n")


def lines(path):
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def table(path, rows, columns=None):
    with atomic(path) as f:
        writer = csv.DictWriter(
            f, fieldnames=columns or list(dict.fromkeys(k for row in rows for k in row))
        )
        writer.writeheader()
        writer.writerows(rows)


def seal(folder, marker, files, **info):
    state = dict(info, hashes={name: file_hash(folder / name) for name in files})
    save(folder / marker, state)
    return state


def valid(folder, marker, *, files=None, **expected):
    try:
        state = read(folder / marker)
        hashes = state["hashes"]
        return (
            bool(hashes)
            and (files is None or sorted(hashes) == sorted(files))
            and all(state.get(k) == v for k, v in expected.items())
            and all(file_hash(folder / f) == h for f, h in hashes.items())
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def l2(array):
    arr = np.asarray(array, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    if not np.all(np.isfinite(norm)) or np.any(norm <= 0):
        raise ValueError("Invalid embedding")
    return arr / norm
