"""Dataset boundaries: filenames, candidate pools and evaluation labels are distinct."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


@dataclass(frozen=True)
class ImageSpec:
    path: Path
    # Only GeneCIS attribute tasks use the original (x, y, width, height).
    crop: tuple[float, float, float, float] | None = None

    def open(self) -> Image.Image:
        with Image.open(self.path) as image:
            return self._decode(image)

    def _decode(self, image: Image.Image) -> Image.Image:
        if self.crop is None:
            return image.convert("RGB")
        from .genecis import crop_attribute

        return crop_attribute(image, self.crop)


@dataclass
class InferenceDataset:
    """Unlabeled evaluation split (e.g. CIRR test1) with no targets/labels."""

    name: str
    split: str
    queries: list[dict]
    gallery: dict[str, ImageSpec]
    pools: dict[str, list[str]]
    members_by_id: dict[str, list[str]]

    def pool(self, query: dict) -> list[str]:
        """Return the permitted IDs. The retriever still needs to mask the reference."""
        return self.pools[query["id"] if self.name == "genecis" else query["group"]]

    def check(self, *, strict: bool = True) -> None:
        if not self.queries or not self.gallery:
            raise ValueError("Empty dataset")
        unique = {q["id"] for q in self.queries}
        if len(unique) != len(self.queries) or unique != set(self.members_by_id.keys()):
            raise ValueError("Duplicate query IDs or mismatched query and member IDs")
        lookup = {}
        for key, pool in self.pools.items():
            ids = set(pool)
            if not ids or len(ids) != len(pool) or not ids.issubset(self.gallery.keys()):
                raise ValueError(f"Duplicate, missing or invalid gallery IDs in {key}")
            lookup[key] = ids
        for q in self.queries:
            qid, ref = q["id"], q["reference"]
            if set(q) != {"id", "reference", "instruction", "group"}:
                raise ValueError(f"Unexpected inference field for {qid}")
            if not isinstance(q["instruction"], str):
                raise ValueError(f"Empty instruction for {qid}")
            if not q["instruction"].strip() and not (self.name == "cirr" and self.split == "test1"):
                raise ValueError(f"Empty instruction for {qid}")
            pool = lookup[qid if self.name == "genecis" else q["group"]]
            if ref not in self.gallery or (self.name != "genecis" and ref not in pool):
                raise ValueError(f"Missing reference {ref} for {qid}")
            if self.name == "cirr":
                members = self.members_by_id[qid]
                if (
                    len(set(members)) != len(members)
                    or ref not in members
                    or not set(members) <= pool
                ):
                    raise ValueError(f"Invalid CIRR group for {qid}")
                if strict and len(members) != 6:
                    raise ValueError(f"Invalid CIRR group size for {qid}: expected 6, got {len(members)}")


@dataclass
class Dataset:
    name: str
    split: str
    queries: list[dict]
    labels: dict[str, dict]
    gallery: dict[str, ImageSpec]
    pools: dict[str, list[str]]

    def pool(self, query: dict) -> list[str]:
        """Return the permitted IDs. The retriever still needs to mask the reference."""
        return self.pools[query["id"] if self.name == "genecis" else query["group"]]

    def check(self, *, strict: bool = True) -> None:
        if not self.queries or not self.gallery:
            raise ValueError("Empty dataset")
        unique = {q["id"] for q in self.queries}
        if len(unique) != len(self.queries) or unique != self.labels.keys():
            raise ValueError("Duplicate query IDs or mismatched query and label IDs")
        lookup = {}
        for key, pool in self.pools.items():
            ids = set(pool)
            if not ids or len(ids) != len(pool) or not ids.issubset(self.gallery.keys()):
                raise ValueError(f"Duplicate, missing or invalid gallery IDs in {key}")
            lookup[key] = ids
        for q in self.queries:
            qid, ref = q["id"], q["reference"]
            if set(q) != {"id", "reference", "instruction", "group"}:
                raise ValueError(f"Unexpected inference field for {qid}")
            if not isinstance(q["instruction"], str) or not q["instruction"].strip():
                raise ValueError(f"Empty instruction for {qid}")
            pool = lookup[qid if self.name == "genecis" else q["group"]]
            if ref not in self.gallery or (self.name != "genecis" and ref not in pool):
                raise ValueError(f"Missing reference {ref} for {qid}")
            label = self.labels[qid]
            targets, members = label["targets"], label["members"]
            if (
                not targets
                or ref in targets
                or len(set(targets)) != len(targets)
                or not set(targets) <= pool
            ):
                raise ValueError(f"Invalid or missing target ID for {qid}")
            if self.name == "cirr":
                if (
                    len(set(members)) != len(members)
                    or ref not in members
                    or not set(targets) <= set(members) <= pool
                ):
                    raise ValueError(f"Invalid CIRR group for {qid}")
                if strict and self.split != "synthetic" and len(members) != 6:
                    raise ValueError(f"Invalid CIRR group size for {qid}: expected 6, got {len(members)}")


def read_json(path: Path):
    # json.load normally hides repeated image IDs in CIRR split dictionaries.
    def unique_keys(pairs):
        values = dict(pairs)
        if len(values) != len(pairs):
            raise ValueError(f"Duplicate JSON key in {path}")
        return values

    with path.open(encoding="utf-8-sig") as file:
        return json.load(file, object_pairs_hook=unique_keys)


def image_id(value) -> str:
    if type(value) not in (str, int) or not str(value).strip():
        raise ValueError(f"Invalid ID {value!r}")
    return str(value)


def relative_path(value: str) -> Path:
    if not isinstance(value, str) or not value.strip() or "\\" in value:
        raise ValueError(f"Invalid relative image path {value!r}")
    path = Path(value)
    if path.is_absolute() or path.drive or ".." in path.parts or not path.name:
        raise ValueError(f"Invalid relative image path {value!r}")
    return path


def expect_count(what: str, actual: int, expected: int) -> None:
    if actual != expected:
        raise ValueError(f"{what}: expected {expected}, got {actual}")


def sample_smoke_queries(
    queries: list[dict], quotas: dict[str, int] | None, seed: int, limit: int = 10
) -> list[dict]:
    """Deterministically select up to `limit` queries, preferring disjoint references."""
    rng = random.Random(seed)
    ordered = sorted(queries, key=lambda q: q["id"])
    rng.shuffle(ordered)
    selected: list[dict] = []
    seen_ids: set[str] = set()
    used_refs: set[str] = set()

    def pick_from(candidates: list[dict], need: int) -> None:
        for allow_dup_ref in (False, True):
            for q in candidates:
                if need <= 0:
                    return
                if q["id"] in seen_ids:
                    continue
                if not allow_dup_ref and q["reference"] in used_refs:
                    continue
                selected.append(q)
                seen_ids.add(q["id"])
                used_refs.add(q["reference"])
                need -= 1

    target = min(limit, len(ordered))
    if quotas:
        for group, quota in quotas.items():
            group_items = [q for q in ordered if q["group"] == group]
            pick_from(group_items, min(quota, target - len(selected)))
    if len(selected) < target:
        pick_from(ordered, target - len(selected))
    selected.sort(key=lambda q: q["id"])
    return selected


def load_dataset(
    dataset: str, root: Path, mode: str, seed: int = 17, *, strict: bool = True
) -> Dataset | InferenceDataset:
    """Read official metadata. strict=False relaxes counts only for local fixtures."""
    from . import circo, cirr, fashioniq, genecis

    readers = {"cirr": cirr, "circo": circo, "fashioniq": fashioniq, "genecis": genecis}
    if dataset not in readers:
        raise ValueError(f"Unsupported dataset {dataset}")
    if mode not in ("full", "smoke") and (
        dataset != "cirr" or (mode not in cirr.TRAIN_SIZES and mode != "test1")
    ):
        raise ValueError(
            "Only CIRR supports dev/pilot (train) and test1. Use smoke or full for other datasets."
        )
    data = readers[dataset].read(Path(root), mode, seed, strict)
    data.gallery = dict(sorted(data.gallery.items()))
    data.check(strict=strict)
    return data


def validate_images(dataset: Dataset | InferenceDataset, missing_path: Path) -> str:
    """Decode every image and fingerprint the content and crop, independent of mount path."""
    items = sorted(dataset.gallery.items())

    def _check_one(item):
        iid, spec = item
        try:
            raw = spec.path.read_bytes()
            with Image.open(io.BytesIO(raw)) as image:
                with spec._decode(image) as decoded:
                    decoded.load()
            return iid, spec.crop, hashlib.sha256(raw).hexdigest(), None
        except (OSError, ValueError, Image.DecompressionBombError, SyntaxError) as exc:
            return iid, str(spec.path), None, str(exc)

    digest = hashlib.sha256()
    errors = []
    workers = min(8, max(2, os.cpu_count() or 2))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for iid, second, sha, err in executor.map(_check_one, items):
            if err is not None:
                errors.append((iid, second, err))
            else:
                stamp = (iid, second, sha)
                digest.update(json.dumps(stamp, separators=(",", ":")).encode() + b"\n")
    missing_path = Path(missing_path)
    missing_path.parent.mkdir(parents=True, exist_ok=True)
    with missing_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(("image_id", "path", "error"))
        writer.writerows(errors)
    if errors:
        raise ValueError(f"{len(errors)} missing or unreadable images. See {missing_path}")
    return digest.hexdigest()
