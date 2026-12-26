"""CIRR RC2. Train stages sample from the full train split; test1 is unlabeled inference."""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from pathlib import Path

from .common import atomic
from .data import Dataset, ImageSpec, InferenceDataset, expect_count, image_id, read_json, relative_path

CIRR_SPLITS = ("train", "val", "test1")
CIRR_COUNTS = {
    "train": (28225, 16939),
    "val": (4181, 2297),
    "test1": (4148, 2316),
}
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


def read_split(root: Path, split: str, *, strict: bool = True) -> Dataset | InferenceDataset:
    """Read a complete CIRR RC2 split ('train', 'val', or unlabeled 'test1')."""
    if split not in CIRR_SPLITS:
        raise ValueError(f"Unsupported CIRR split {split}")
    root = Path(root)
    annotations = root / "cirr" if (root / "cirr" / "captions").is_dir() else root
    rows = read_json(annotations / "captions" / f"cap.rc2.{split}.json")
    files = read_json(annotations / "image_splits" / f"split.rc2.{split}.json")
    if not isinstance(rows, list):
        raise ValueError(f"CIRR {split} captions must be a JSON list")
    if not isinstance(files, dict):
        raise ValueError(f"CIRR {split} image split must be a JSON object")
    if strict:
        expected_queries, expected_images = CIRR_COUNTS[split]
        expect_count(f"CIRR {split} queries", len(rows), expected_queries)
        expect_count(f"CIRR {split} images", len(files), expected_images)
    gallery = {image_id(i): ImageSpec(root / relative_path(p)) for i, p in files.items()}
    if split == "test1":
        queries = []
        members_by_id: dict[str, list[str]] = {}
        for row in rows:
            qid = image_id(row["pairid"])
            if qid in members_by_id:
                raise ValueError(f"Duplicate CIRR pairid {qid}")
            queries.append(
                dict(id=qid, reference=image_id(row["reference"]), instruction=row["caption"], group="cirr")
            )
            # Deliberately ignore target_hard/target_soft if present in test1 metadata.
            members_by_id[qid] = [image_id(i) for i in row["img_set"]["members"]]
        queries.sort(key=lambda q: q["id"])
        return InferenceDataset(
            "cirr", "test1", queries, gallery, {"cirr": sorted(gallery)}, members_by_id
        )

    queries, labels = [], {}
    for row in rows:
        qid = image_id(row["pairid"])
        if qid in labels:
            raise ValueError(f"Duplicate CIRR pairid {qid}")
        queries.append(
            dict(id=qid, reference=image_id(row["reference"]), instruction=row["caption"], group="cirr")
        )
        labels[qid] = dict(
            targets=[image_id(row["target_hard"])],
            members=[image_id(i) for i in row["img_set"]["members"]],
        )
    data = Dataset("cirr", split, queries, labels, gallery, {"cirr": sorted(gallery)})
    if split == "val":
        data.queries.sort(key=lambda q: q["id"])
        if strict:
            expect_count("CIRR val references", len({q["reference"] for q in queries}), 2165)
    return data


def read(root: Path, mode: str, seed: int, strict: bool) -> Dataset | InferenceDataset:
    if mode == "test1":
        return read_split(root, "test1", strict=strict)
    if mode == "full":
        return read_split(root, "val", strict=strict)
    if mode in TRAIN_SIZES:
        # Check the entire source before narrowing queries. A repeated pairid must
        # not disappear silently just because its second occurrence was not sampled.
        data = read_split(root, "train", strict=strict)
        data.check(strict=strict)
        data.queries = sample_train(data.queries, mode, seed)
        data.labels = {q["id"]: data.labels[q["id"]] for q in data.queries}
        return data
    raise ValueError(f"Invalid CIRR mode {mode}")


def _clean_image_id(value: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"Invalid image ID {value!r}")
    cleaned = value.strip()
    if cleaned.lower().endswith(".png"):
        cleaned = cleaned[:-4]
    if not cleaned:
        raise ValueError(f"Empty image ID {value!r}")
    return cleaned


def export_cirr_test1(
    dataset: InferenceDataset,
    rankings: Mapping[str, Sequence[str]],
    out_dir: Path,
    *,
    strict: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
) -> tuple[Path, Path]:
    """Export compact CIRR RC2 test1 submission JSONs for the official evaluation server.

    Filters `recall_subset` (top-3 group members) from the FULL reference-free ranking
    before truncating `recall` to top-50 so subset candidates outside top-50 are preserved.
    """
    if not isinstance(dataset, InferenceDataset) or dataset.name != "cirr" or dataset.split != "test1":
        raise ValueError("export_cirr_test1 requires a CIRR test1 InferenceDataset")
    expected_ids = {q["id"] for q in dataset.queries}
    if strict:
        expect_count("CIRR test1 export queries", len(expected_ids), CIRR_COUNTS["test1"][0])
    actual_ids = {str(k) for k in rankings.keys()}
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)[:5]
        extra = sorted(actual_ids - expected_ids)[:5]
        raise ValueError(
            f"CIRR test1 ranking keys mismatch (missing={missing}, extra={extra})"
        )

    recall_payload: dict[str, object] = {"version": "rc2", "metric": "recall"}
    subset_payload: dict[str, object] = {"version": "rc2", "metric": "recall_subset"}
    gallery_ids = set(dataset.gallery.keys())

    for q in sorted(dataset.queries, key=lambda row: row["id"]):
        qid = str(q["id"])
        ref = _clean_image_id(q["reference"])
        members = {_clean_image_id(m) for m in dataset.members_by_id[qid]}
        raw_ranking = rankings[qid]
        if not raw_ranking:
            raise ValueError(f"Empty ranking for CIRR test1 pairid {qid}")

        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_item in raw_ranking:
            iid = _clean_image_id(raw_item)
            if iid == ref or iid in seen:
                continue
            if iid not in gallery_ids:
                raise ValueError(f"Unknown gallery image ID {iid!r} in ranking for {qid}")
            seen.add(iid)
            cleaned.append(iid)

        subset = [iid for iid in cleaned if iid in members][:3]
        if len(subset) != 3:
            raise ValueError(f"CIRR test1 subset for {qid} expected 3 unique members, got {len(subset)}")
        top50 = cleaned[:50]
        if len(top50) != 50:
            raise ValueError(f"CIRR test1 recall for {qid} expected 50 unique images, got {len(top50)}")

        recall_payload[qid] = top50
        subset_payload[qid] = subset

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    recall_path = out_dir / "cirr_test1_recall.json"
    subset_path = out_dir / "cirr_test1_recall_subset.json"

    for path, payload in ((recall_path, recall_payload), (subset_path, subset_payload)):
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        if len(encoded) > max_bytes:
            raise ValueError(f"{path.name} exceeds size limit ({len(encoded)} > {max_bytes} bytes)")
        with atomic(path, binary=True) as stream:
            stream.write(encoded)

    return recall_path, subset_path
