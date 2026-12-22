"""FashionIQ validation. Each category remains a distinct retrieval pool."""

from .data import Dataset, ImageSpec, expect_count, image_id, read_json, relative_path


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
    return Dataset("fashioniq", "val", queries, labels, gallery, pools)
