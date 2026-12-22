"""GeneCIS v0 using the crop geometry of facebookresearch/genecis datasets/vaw_dataset.py."""

from PIL import Image

from .data import Dataset, ImageSpec, expect_count, read_json, sample_smoke_queries


def crop_attribute(image, box):
    x, y, w, h = box
    left, top = max(0, x - 0.7 * w), max(0, y - 0.7 * h)
    crop = image.crop(
        (left, top, min(image.width, left + 1.7 * w), min(image.height, top + 1.7 * h))
    ).convert("RGB")
    size = max(crop.size)
    out = Image.new("RGB", (size, size))
    out.paste(crop, ((size - crop.width) // 2, (size - crop.height) // 2))
    return out


def read(root, mode, seed, strict):
    queries, labels, gallery, pools = [], {}, {}, {}

    def register(item):
        if "instance_bbox" in item:
            box = tuple(map(float, item["instance_bbox"]))
            name = str(int(item["image_id"]))
            key = f"vg-{name}-{box}"
            if key not in gallery:
                paths = [root / d / (name + ".jpg") for d in ("VG_100K", "VG_100K_2", "vg")]
                gallery[key] = ImageSpec(next((p for p in paths if p.exists()), paths[0]), box)
        else:
            name = f"{int(item['val_image_id']):012d}"
            key = "coco-" + name
            gallery[key] = ImageSpec(root / "val2017" / (name + ".jpg"))
        return key

    for group, n in (
        ("focus_attribute", 2000),
        ("change_attribute", 2112),
        ("focus_object", 1960),
        ("change_object", 1960),
    ):
        items = read_json(root / "genecis" / (group + ".json"))
        if strict:
            expect_count(group, len(items), n)
        for j, row in enumerate(items):
            qid = f"{group}-{j}"
            ref, answer = register(row["reference"]), register(row["target"])
            # Canonical ordering hides the position of the added target.
            pools[qid] = sorted({answer} | {register(i) for i in row["gallery"]})
            queries.append(dict(id=qid, group=group, reference=ref, instruction=row["condition"]))
            labels[qid] = dict(targets=[answer], members=[])
    if mode == "smoke":
        queries = sample_smoke_queries(
            queries,
            {"focus_attribute": 3, "change_attribute": 3, "focus_object": 2, "change_object": 2},
            seed,
        )
        labels = {q["id"]: labels[q["id"]] for q in queries}
        pools = {q["id"]: pools[q["id"]] for q in queries}
        keep = {q["reference"] for q in queries} | {i for p in pools.values() for i in p}
        gallery = {k: v for k, v in gallery.items() if k in keep}
        return Dataset("genecis", "smoke", queries, labels, gallery, pools)
    return Dataset("genecis", "val", queries, labels, gallery, pools)
