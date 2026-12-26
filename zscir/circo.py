"""CIRCO validation with the complete unlabeled COCO 2017 index."""

import random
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


def read(root: Path, mode: str, seed: int, strict: bool) -> Dataset:
    rows = read_json(root / "annotations" / "val.json")
    coco = root / "COCO2017_unlabeled"
    if not coco.is_dir():
        coco = root
    images = read_json(coco / "annotations" / "image_info_unlabeled2017.json")["images"]
    if strict:
        expect_count("CIRCO queries", len(rows), 220)
        expect_count("COCO unlabeled images", len(images), 123403)
    gallery = {}
    for info in images:
        iid = image_id(info["id"])
        if iid in gallery:
            raise ValueError(f"Duplicate COCO ID {iid}")
        gallery[iid] = ImageSpec(coco / "unlabeled2017" / relative_path(info["file_name"]))
    queries, labels = parse_val(rows)
    if mode == "smoke":
        queries = sample_smoke_queries(queries, None, seed)
        labels = {q["id"]: labels[q["id"]] for q in queries}
        required = sorted(
            {q["reference"] for q in queries}
            | {t for lab in labels.values() for t in lab["targets"]}
        )
        extras = sorted(set(gallery) - set(required))
        random.Random(seed).shuffle(extras)
        keep = set(required) | set(extras[: max(0, 200 - len(required))])
        gallery = {k: v for k, v in gallery.items() if k in keep}
        return Dataset("circo", "smoke", queries, labels, gallery, {"circo": sorted(gallery)})
    return Dataset("circo", "val", queries, labels, gallery, {"circo": sorted(gallery)})


def parse_val(rows):
    """Shared annotation parsing for live evaluation and image-free cache replay."""
    queries, labels = [], {}
    for row in rows:
        qid = image_id(row["id"])
        if qid in labels:
            raise ValueError(f"Duplicate CIRCO query {qid}")
        queries.append(
            dict(
                id=qid,
                reference=image_id(row["reference_img_id"]),
                instruction=row["relative_caption"],
                group="circo",
            )
        )
        targets = [image_id(i) for i in row["gt_img_ids"]]
        if "target_img_id" in row and image_id(row["target_img_id"]) not in targets:
            raise ValueError(f"Missing primary target in CIRCO ground truth for {qid}")
        labels[qid] = dict(targets=targets, members=[])
    queries.sort(key=lambda q: q["id"])
    return queries, labels
