"""CIRR RC2. All train stages retrieve from the same full image split."""

from __future__ import annotations

import random
from pathlib import Path

from .data import Dataset, ImageSpec, expect_count, image_id, read_json, relative_path

TRAIN_SIZES = {"smoke": 10, "dev": 40, "pilot": 120}


def sample_train(queries: list[dict], mode: str, seed: int) -> list[dict]:
    order = sorted(queries, key=lambda row: row["id"])
    random.Random(seed).shuffle(order)
    used = set()
    for stage, n in TRAIN_SIZES.items():
        take = [q for q in order if q["reference"] not in used][:n]
        expect_count(f"CIRR {stage} disjoint queries", len(take), n)
        if stage == mode:
            return take
        used.update(q["reference"] for q in take)
    raise ValueError(f"Invalid train stage {mode}")


def read(root: Path, mode: str, seed: int, strict: bool) -> Dataset:
    split = "val" if mode == "full" else "train"
    annotations = root / "cirr" if (root / "cirr" / "captions").is_dir() else root
    rows = read_json(annotations / "captions" / f"cap.rc2.{split}.json")
    files = read_json(annotations / "image_splits" / f"split.rc2.{split}.json")
    if strict:
        expect_count("CIRR queries", len(rows), 4181 if split == "val" else 28225)
        expect_count("CIRR images", len(files), 2297 if split == "val" else 16939)
    gallery = {image_id(i): ImageSpec(root / relative_path(p)) for i, p in files.items()}
    queries, labels = [], {}
    for row in rows:
        qid = image_id(row["pairid"])
        queries.append(
            dict(id=qid, reference=image_id(row["reference"]), instruction=row["caption"], group="cirr")
        )
        labels[qid] = dict(
            targets=[image_id(row["target_hard"])],
            members=[image_id(i) for i in row["img_set"]["members"]],
        )
    data = Dataset("cirr", split, queries, labels, gallery, {"cirr": sorted(gallery)})
    # Check the entire source before narrowing queries. A repeated pairid must
    # not disappear silently just because its second occurrence was not sampled.
    if split == "train":
        data.check()
        data.queries = sample_train(queries, mode, seed)
        data.labels = {q["id"]: labels[q["id"]] for q in data.queries}
    else:
        data.queries.sort(key=lambda q: q["id"])
        if strict:
            expect_count("CIRR val references", len({q["reference"] for q in queries}), 2165)
    return data
