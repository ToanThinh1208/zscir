import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from zscir import cirr, data, demo, genecis, schema
from zscir.common import PROJECT, read, save
from zscir.models import Models


class Protocol(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_disjoint_train(self):
        queries = [dict(id=str(i), reference=str(i // 2)) for i in range(500)]
        seen = set()
        for mode, n in cirr.TRAIN_SIZES.items():
            batch = cirr.sample_train(queries, mode, 17)
            self.assertEqual(batch, cirr.sample_train(queries[::-1], mode, 17))
            self.assertEqual(len(batch), n)
            refs = {q["reference"] for q in batch}
            self.assertTrue(seen.isdisjoint(refs))
            seen |= refs

    def test_cirr_full_and_decode(self):
        ids = ["a", "b", "c", "d"]
        save(
            self.root / "captions/cap.rc2.val.json",
            [
                dict(
                    pairid=1,
                    reference="a",
                    target_hard="d",
                    caption="an edit",
                    img_set=dict(members=ids),
                )
            ],
        )
        save(self.root / "image_splits/split.rc2.val.json", {i: i + ".png" for i in ids})
        ds = data.load_dataset("cirr", self.root, "full", strict=False)
        self.assertEqual(set(ds.queries[0]), {"id", "instruction", "reference", "group"})
        self.assertEqual(ds.labels["1"]["targets"], ["d"])
        log = self.root / "missing_files.csv"
        with self.assertRaises(ValueError):
            data.validate_images(ds, log)
        self.assertIn("d.png", log.read_text())
        for i in ids:
            Image.new("RGB", (5, 5)).save(self.root / (i + ".png"))
        a = data.validate_images(ds, log)
        Image.new("RGB", (5, 5), "red").save(self.root / "a.png")
        self.assertNotEqual(a, data.validate_images(ds, log))

    def test_other_pools(self):
        save(
            self.root / "annotations/val.json",
            [
                dict(
                    id=3,
                    reference_img_id=1,
                    relative_caption="new",
                    shared_concept="SECRET",
                    gt_img_ids=[2, 3],
                    target_img_id=2,
                )
            ],
        )
        save(
            self.root / "annotations/image_info_unlabeled2017.json",
            dict(images=[dict(id=i, file_name=f"{i}.jpg") for i in range(1, 5)]),
        )
        ds = data.load_dataset("circo", self.root, "full", strict=False)
        self.assertNotIn("SECRET", str(ds.queries))
        self.assertEqual(ds.labels["3"]["targets"], ["2", "3"])
        for g in ["dress", "shirt", "toptee"]:
            save(
                self.root / f"captions/cap.{g}.val.json",
                [dict(candidate=g, target=g + "2", captions=["one", "two"])],
            )
            save(self.root / f"image_splits/split.{g}.val.json", [g, g + "2"])
        ds = data.load_dataset("fashioniq", self.root, "full", strict=False)
        self.assertEqual(ds.queries[0]["instruction"], "one and two")
        self.assertEqual(ds.pool(ds.queries[0]), ["dress", "dress2"])

    def test_genecis(self):
        im = genecis.crop_attribute(Image.new("RGB", (100, 100), "white"), [10, 20, 10, 20])
        self.assertEqual(im.size, (34, 34))
        self.assertEqual(im.getpixel((0, 0)), (0, 0, 0))
        for g in ["focus_attribute", "change_attribute", "focus_object", "change_object"]:
            save(
                self.root / f"genecis/{g}.json",
                [
                    dict(
                        condition="hat",
                        reference=dict(val_image_id=9),
                        target=dict(val_image_id=2),
                        gallery=[dict(val_image_id=i) for i in [1, 3, 4, 4]],
                    )
                ],
            )
        ds = data.load_dataset("genecis", self.root, "full", strict=False)
        self.assertEqual(len(ds.queries), 4)
        self.assertEqual(len(ds.pool(ds.queries[0])), 4)
        self.assertEqual(ds.pool(ds.queries[0])[1], ds.labels[ds.queries[0]["id"]]["targets"][0])

    def test_smoke_supports_all_datasets(self):
        # CIRCO with >10 queries and >200 images
        save(
            self.root / "annotations/val.json",
            [
                dict(
                    id=i,
                    reference_img_id=i,
                    relative_caption=f"edit {i}",
                    gt_img_ids=[i + 100],
                    target_img_id=i + 100,
                )
                for i in range(1, 16)
            ],
        )
        save(
            self.root / "annotations/image_info_unlabeled2017.json",
            dict(images=[dict(id=i, file_name=f"{i}.jpg") for i in range(1, 251)]),
        )
        circo_a = data.load_dataset("circo", self.root, "smoke", strict=False)
        circo_b = data.load_dataset("circo", self.root, "smoke", strict=False)
        self.assertEqual(circo_a.split, "smoke")
        self.assertEqual(len(circo_a.queries), 10)
        self.assertEqual(circo_a.queries, circo_b.queries)
        self.assertLessEqual(len(circo_a.gallery), 200)

        # FashionIQ with >10 queries and >60 images per group
        for g in ("dress", "shirt", "toptee"):
            save(
                self.root / f"captions/cap.{g}.val.json",
                [
                    dict(candidate=f"{g}_{i}", target=f"{g}_{i + 30}", captions=["a", "b"])
                    for i in range(1, 7)
                ],
            )
            save(self.root / f"image_splits/split.{g}.val.json", [f"{g}_{i}" for i in range(1, 81)])
        fiq_a = data.load_dataset("fashioniq", self.root, "smoke", strict=False)
        fiq_b = data.load_dataset("fashioniq", self.root, "smoke", strict=False)
        self.assertEqual(fiq_a.split, "smoke")
        self.assertEqual(len(fiq_a.queries), 10)
        self.assertEqual(fiq_a.queries, fiq_b.queries)
        self.assertEqual(set(fiq_a.pools), {"dress", "shirt", "toptee"})
        for pool in fiq_a.pools.values():
            self.assertLessEqual(len(pool), 60)

        # GeneCIS with >10 queries across all 4 tasks
        for g in ("focus_attribute", "change_attribute", "focus_object", "change_object"):
            save(
                self.root / f"genecis/{g}.json",
                [
                    dict(
                        condition="hat",
                        reference=dict(val_image_id=100 + i),
                        target=dict(val_image_id=200 + i),
                        gallery=[dict(val_image_id=300 + i), dict(val_image_id=400 + i)],
                    )
                    for i in range(4)
                ],
            )
        gen_a = data.load_dataset("genecis", self.root, "smoke", strict=False)
        gen_b = data.load_dataset("genecis", self.root, "smoke", strict=False)
        self.assertEqual(gen_a.split, "smoke")
        self.assertEqual(len(gen_a.queries), 10)
        self.assertEqual(gen_a.queries, gen_b.queries)
        self.assertEqual(set(gen_a.pools), {q["id"] for q in gen_a.queries})
        expected_ids = {q["reference"] for q in gen_a.queries} | {
            iid for p in gen_a.pools.values() for iid in p
        }
        self.assertEqual(set(gen_a.gallery), expected_ids)

    def test_fashioniq_nested_and_flat_layouts(self):
        # Layout 1: flat JSONs + resized_images/<group>/<id>.jpg
        flat = self.root / "flat_fiq"
        for g in ("dress", "shirt", "toptee"):
            save(
                flat / f"cap.{g}.val.json",
                [
                    dict(candidate=f"{g}_{i}", target=f"{g}_{i + 10}", captions=["x", "y"])
                    for i in range(1, 5)
                ],
            )
            save(flat / f"split.{g}.val.json", [f"{g}_{i}" for i in range(1, 5)] + [f"{g}_{i + 10}" for i in range(1, 5)])
            img_dir = flat / "resized_images" / g
            img_dir.mkdir(parents=True, exist_ok=True)
            for i in list(range(1, 5)) + list(range(11, 15)):
                Image.new("RGB", (4, 4)).save(img_dir / f"{g}_{i}.jpg")
        for mode in ("full", "smoke"):
            ds = data.load_dataset("fashioniq", flat, mode, strict=False)
            self.assertEqual(len(ds.queries), 12 if mode == "full" else 10)
            self.assertTrue(all(spec.path.is_file() for spec in ds.gallery.values()))

        # Layout 2: nested package folder with standard subdirs + .jpeg images
        nested = self.root / "nested_fiq"
        pkg = nested / "fashioniq_pkg"
        (pkg / "images").mkdir(parents=True, exist_ok=True)
        for g in ("dress", "shirt", "toptee"):
            save(
                pkg / f"captions/cap.{g}.val.json",
                [
                    dict(candidate=f"{g}_{i}", target=f"{g}_{i + 10}", captions=["x", "y"])
                    for i in range(1, 5)
                ],
            )
            save(
                pkg / f"image_splits/split.{g}.val.json",
                [f"{g}_{i}" for i in range(1, 5)] + [f"{g}_{i + 10}" for i in range(1, 5)],
            )
            for i in list(range(1, 5)) + list(range(11, 15)):
                Image.new("RGB", (4, 4)).save(pkg / "images" / f"{g}_{i}.jpeg")
        for mode in ("full", "smoke"):
            ds = data.load_dataset("fashioniq", nested, mode, strict=False)
            self.assertEqual(len(ds.queries), 12 if mode == "full" else 10)
            self.assertTrue(all(spec.path.is_file() for spec in ds.gallery.values()))

    def test_freeze_conditions_and_blind_verifier(self):
        config = read(PROJECT / "config/default.json")["model"]
        model = Models(config, read(PROJECT / "config/prompts.json"))
        raw = demo.DemoModels().generate("initial", [demo.picture("x1")])
        obj = json.loads(raw)
        obj["conditions"][0]["negative"] = "another object"
        obj["conditions"][1]["evidence"] = "guessed"
        _, c = schema.parse_initial(json.dumps(obj), demo.INSTRUCTION)
        self.assertEqual(len(c), 2)
        self.assertIsNone(c[0]["positive"])
        self.assertRaises(ValueError, schema.parse_verdict, '{"verdicts":{"c1":"pass"}}', c)
        self.assertRaises(ValueError, schema.parse_rewrite, '{"q1":"a","q1":"b"}')
        fields = dict(conditions=c, instruction=demo.INSTRUCTION)
        model._messages("verify", [1, 2], fields)
        for forbidden in ("target", "rank", "method", "members", "score"):
            with self.assertRaises(ValueError):
                model._messages("verify", [1, 2], dict(fields, **{forbidden: 1}))
