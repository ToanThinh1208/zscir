"""FashionIQ validation. Each category remains a distinct retrieval pool."""

import random

from .data import (
    Dataset,
    ImageSpec,
    expect_count,
    image_id,
    read_json,
    relative_path,
    sample_smoke_queries,
)


def read(root, mode, seed, strict):
    queries, labels, gallery, pools = [], {}, {}, {}
    for group, n in (("dress", 2017), ("shirt", 2038), ("toptee", 1961)):
        items = read_json(root / "captions" / f"cap.{group}.val.json")
        ids = read_json(root / "image_splits" / f"split.{group}.val.json")
        if strict:
            expect_count(group, len(items), n)
        pools[group] = sorted(map(image_id, ids))
        for i in pools[group]:
            base = root / "images" / relative_path(i)
            gallery[i] = ImageSpec(
                next(
                    (
                        base.with_suffix(s)
                        for s in [".png", ".jpg", ".jpeg"]
                        if base.with_suffix(s).exists()
                    ),
                    base.with_suffix(".png"),
                )
            )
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
