"""FashionIQ validation. Each category remains a distinct retrieval pool."""

import os
import random
from collections import deque
from pathlib import Path

from .data import (
    Dataset,
    ImageSpec,
    expect_count,
    image_id,
    read_json,
    relative_path,
    sample_smoke_queries,
)

_SKIP_DIRS = {"images", "resized_images", "imgs", "img"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg"}


def _find_json(root: Path, subdir: str, filename: str) -> Path:
    for direct in (root / subdir / filename, root / filename):
        if direct.is_file():
            return direct
    preferred, fallback = [], []
    queue = deque([(root, 0)])
    while queue:
        current, depth = queue.popleft()
        try:
            entries = sorted(os.scandir(current), key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            try:
                if entry.is_file() and entry.name == filename:
                    p = Path(entry.path)
                    (preferred if p.parent.name == subdir else fallback).append(p)
                elif entry.is_dir() and depth < 4 and entry.name not in _SKIP_DIRS:
                    queue.append((Path(entry.path), depth + 1))
            except OSError:
                continue
    if preferred:
        return preferred[0]
    if fallback:
        return fallback[0]
    raise FileNotFoundError(root / subdir / filename)


def _build_image_map(root: Path, cap_root: Path) -> dict[str, Path]:
    ordered_dirs: list[Path] = []
    seen: set[Path] = set()

    def add_dir(path: Path) -> None:
        if path in seen or not path.is_dir():
            return
        seen.add(path)
        ordered_dirs.append(path)

    for base in (cap_root, root):
        for name in ("images", "resized_images", "imgs"):
            d = base / name
            add_dir(d)
            if d.is_dir():
                for group in ("dress", "shirt", "toptee"):
                    add_dir(d / group)
                if name in ("images", "resized_images"):
                    try:
                        for entry in sorted(os.scandir(d), key=lambda e: e.name):
                            if entry.is_dir():
                                add_dir(Path(entry.path))
                    except OSError:
                        pass
        add_dir(base)
        for group in ("dress", "shirt", "toptee"):
            add_dir(base / group)

    image_map: dict[str, Path] = {}
    for d in ordered_dirs:
        try:
            with os.scandir(d) as it:
                for entry in it:
                    if not entry.is_file():
                        continue
                    stem, ext = os.path.splitext(entry.name)
                    if ext.lower() in _IMAGE_EXTS:
                        image_map.setdefault(stem, Path(entry.path))
        except OSError:
            continue
    return image_map


def read(root, mode, seed, strict):
    root = Path(root)
    groups = (("dress", 2017), ("shirt", 2038), ("toptee", 1961))
    paths = {
        group: (
            _find_json(root, "captions", f"cap.{group}.val.json"),
            _find_json(root, "image_splits", f"split.{group}.val.json"),
        )
        for group, _ in groups
    }
    first_cap = paths["dress"][0]
    cap_root = first_cap.parent.parent if first_cap.parent.name == "captions" else first_cap.parent
    image_map = _build_image_map(root, cap_root)
    queries, labels, gallery, pools = [], {}, {}, {}
    for group, n in groups:
        cap_path, split_path = paths[group]
        items = read_json(cap_path)
        ids = read_json(split_path)
        if strict:
            expect_count(group, len(items), n)
        pools[group] = sorted(map(image_id, ids))
        for i in pools[group]:
            rel = relative_path(i)
            img_path = (
                image_map.get(rel.stem)
                or image_map.get(i)
                or (cap_root / "images" / rel.with_suffix(".png"))
            )
            gallery[i] = ImageSpec(img_path)
        for j, row in enumerate(items):
            first, second = row["captions"]
            qid = f"{group}-{j}"
            queries.append(
                dict(
                    id=qid,
                    group=group,
                    reference=image_id(row["candidate"]),
                    instruction=f"{first} and {second}",
                )
            )
            labels[qid] = dict(targets=[image_id(row["target"])], members=[])
    if mode == "smoke":
        queries = sample_smoke_queries(queries, {"dress": 4, "shirt": 3, "toptee": 3}, seed)
        labels = {q["id"]: labels[q["id"]] for q in queries}
        rng = random.Random(seed)
        new_pools = {}
        keep = set()
        for group in pools:
            g_queries = [q for q in queries if q["group"] == group]
            if not g_queries:
                continue
            required = sorted(
                {q["reference"] for q in g_queries}
                | {t for q in g_queries for t in labels[q["id"]]["targets"]}
            )
            extras = sorted(set(pools[group]) - set(required))
            rng.shuffle(extras)
            chosen = sorted(set(required) | set(extras[: max(0, 60 - len(required))]))
            new_pools[group] = chosen
            keep.update(chosen)
        gallery = {k: v for k, v in gallery.items() if k in keep}
        return Dataset("fashioniq", "smoke", queries, labels, gallery, new_pools)
    return Dataset("fashioniq", "val", queries, labels, gallery, pools)
