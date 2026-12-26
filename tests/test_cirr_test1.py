"""Tests for CIRR RC2 test1 support, archive inventory, resume, and submission export."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from cer import scoring
from tools import dataset_workflow as dw
from zscir import cirr, data, metrics
from zscir.common import read, save
from zscir.vare_v7 import evaluate as v7_evaluate


def _png_bytes(color=(10, 20, 30), size=(8, 8)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _write_png(path: Path, color=(10, 20, 30), size=(8, 8)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes(color, size))


def _build_cirr_fixture(
    root: Path,
    *,
    write_images: bool = True,
    train_queries: int = 180,
    val_queries: int = 2,
    test_queries: int = 2,
    include_target_in_test: bool = False,
    omit_target_in_val: bool = False,
    group_size: int = 6,
) -> dict[str, dict[str, str]]:
    """Create a realistic CIRR RC2 fixture with train/, dev/, and test1/ folders."""
    by_split: dict[str, dict[str, str]] = {}

    # Train: need >= 170 disjoint references so smoke(10)+dev(40)+pilot(120) work.
    train_ids = [f"train-{i}-0-img0" for i in range(max(group_size, train_queries + 6))]
    train_split = {iid: f"./train/{i % 3}/{iid}.png" for i, iid in enumerate(train_ids)}
    train_caps = []
    for i in range(train_queries):
        ref = train_ids[i]
        members = train_ids[i : i + group_size]
        target = members[1]
        train_caps.append(
            dict(
                pairid=1000 + i,
                reference=ref,
                target_hard=target,
                caption=f"train edit {i}",
                img_set=dict(members=members),
            )
        )
    save(root / "captions/cap.rc2.train.json", train_caps)
    save(root / "image_splits/split.rc2.train.json", train_split)
    by_split["train"] = {k: v.lstrip("./") for k, v in train_split.items()}

    # Val
    val_ids = [f"dev-{i}-0-img0" for i in range(max(group_size, val_queries + 6))]
    val_split = {iid: f"./dev/{iid}.png" for iid in val_ids}
    val_caps = []
    for i in range(val_queries):
        members = val_ids[i : i + group_size]
        row = dict(
            pairid=2000 + i,
            reference=members[0],
            caption=f"val edit {i}",
            img_set=dict(members=members),
        )
        if not omit_target_in_val:
            row["target_hard"] = members[1]
        val_caps.append(row)
    save(root / "captions/cap.rc2.val.json", val_caps)
    save(root / "image_splits/split.rc2.val.json", val_split)
    by_split["val"] = {k: v.lstrip("./") for k, v in val_split.items()}

    # Test1
    test_ids = [f"test1-{i}-0-img0" for i in range(max(group_size, test_queries + 6))]
    test_split = {iid: f"./test1/{iid}.png" for iid in test_ids}
    test_caps = []
    for i in range(test_queries):
        members = test_ids[i : i + group_size]
        row = dict(
            pairid=3000 + i,
            reference=members[0],
            caption=f"test edit {i}",
            img_set=dict(members=members),
        )
        if include_target_in_test:
            row["target_hard"] = members[1]
            row["target_soft"] = {members[1]: 1.0}
        test_caps.append(row)
    save(root / "captions/cap.rc2.test1.json", test_caps)
    save(root / "image_splits/split.rc2.test1.json", test_split)
    by_split["test1"] = {k: v.lstrip("./") for k, v in test_split.items()}

    if write_images:
        for split, mapping in by_split.items():
            for idx, rel in enumerate(mapping.values()):
                _write_png(root / rel, color=((idx * 7) % 255, (idx * 13) % 255, 80))

    return by_split


def _make_zip_from_map(zip_path: Path, rel_paths: list[str], *, prefix: str = "CIRR/") -> None:
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w") as archive:
        for idx, rel in enumerate(rel_paths):
            archive.writestr(prefix + rel, _png_bytes(color=(idx % 255, 40, 120)))


class CirrTest1Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_constants_and_files_cover_three_splits(self):
        self.assertEqual(dw.CIRR_SPLITS, ("train", "val", "test1"))
        self.assertEqual(
            dw.CIRR_COUNTS,
            {"train": (28225, 16939), "val": (4181, 2297), "test1": (4148, 2315)},
        )
        self.assertEqual(
            dw.FILES["cirr"],
            [
                "captions/cap.rc2.train.json",
                "image_splits/split.rc2.train.json",
                "captions/cap.rc2.val.json",
                "image_splits/split.rc2.val.json",
                "captions/cap.rc2.test1.json",
                "image_splits/split.rc2.test1.json",
            ],
        )

    def test_duplicate_json_key_and_pairid_and_strict_counts(self):
        stage = self.root / "dup"
        _build_cirr_fixture(stage, train_queries=10, val_queries=1, test_queries=1)
        # Duplicate JSON key in split.rc2.test1.json
        (stage / "image_splits/split.rc2.test1.json").write_text(
            '{"test1-0-0-img0":"./test1/a.png","test1-0-0-img0":"./test1/b.png"}',
            encoding="utf-8",
        )
        with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
            cirr.read_split(stage, "test1", strict=False)

        # Duplicate pairid in cap.rc2.test1.json
        stage2 = self.root / "dup_pair"
        _build_cirr_fixture(stage2, train_queries=10, val_queries=1, test_queries=2)
        caps = read(stage2 / "captions/cap.rc2.test1.json")
        caps[1]["pairid"] = caps[0]["pairid"]
        save(stage2 / "captions/cap.rc2.test1.json", caps)
        with self.assertRaisesRegex(ValueError, "Duplicate CIRR pairid"):
            data.load_dataset("cirr", stage2, "test1", strict=False)

        # Wrong count under strict=True
        with self.assertRaisesRegex(ValueError, "CIRR test1 queries"):
            data.load_dataset("cirr", stage2, "test1", strict=True)

    def test_metadata_group_relations_and_strict_group_size(self):
        stage = self.root / "rel"
        _build_cirr_fixture(stage, train_queries=10, val_queries=1, test_queries=1, group_size=5)
        with self.assertRaisesRegex(ValueError, "expected 6"):
            cirr.read_split(stage, "test1", strict=False).check(strict=True)
        with self.assertRaisesRegex(ValueError, "expected 6"):
            cirr.read_split(stage, "val", strict=False).check(strict=True)

        # Valid 6-member fixture, then break ref/member/target invariants
        stage6 = self.root / "rel6"
        _build_cirr_fixture(stage6, train_queries=10, val_queries=1, test_queries=1, group_size=6)
        caps = read(stage6 / "captions/cap.rc2.test1.json")
        caps[0]["img_set"]["members"][0] = caps[0]["img_set"]["members"][1]  # duplicate member & drops ref
        save(stage6 / "captions/cap.rc2.test1.json", caps)
        with self.assertRaisesRegex(ValueError, "Invalid CIRR group"):
            data.load_dataset("cirr", stage6, "test1", strict=False)

        # Val target_hard equal to reference must fail
        val_caps = read(stage6 / "captions/cap.rc2.val.json")
        val_caps[0]["target_hard"] = val_caps[0]["reference"]
        save(stage6 / "captions/cap.rc2.val.json", val_caps)
        with self.assertRaisesRegex(ValueError, "Invalid or missing target"):
            data.load_dataset("cirr", stage6, "full", strict=False)

    def test_test1_vs_val_missing_target_and_block_local_scoring(self):
        stage = self.root / "unlabeled"
        _build_cirr_fixture(stage, include_target_in_test=True)
        ds_test = data.load_dataset("cirr", stage, "test1", strict=False)
        self.assertIsInstance(ds_test, data.InferenceDataset)
        self.assertFalse(hasattr(ds_test, "labels"))
        self.assertEqual(ds_test.split, "test1")
        self.assertEqual(ds_test.queries[0]["id"], "3000")
        self.assertEqual(set(ds_test.queries[0]), {"id", "reference", "instruction", "group"})
        self.assertEqual(len(ds_test.members_by_id["3000"]), 6)

        # Without target_hard in test1: still loads cleanly
        stage_no_target = self.root / "test1_no_target"
        _build_cirr_fixture(stage_no_target, include_target_in_test=False)
        ds_test2 = data.load_dataset("cirr", stage_no_target, "test1", strict=False)
        self.assertEqual(len(ds_test2.queries), 2)

        # Val without target_hard MUST fail
        stage_bad_val = self.root / "val_no_target"
        _build_cirr_fixture(stage_bad_val, omit_target_in_val=True)
        with self.assertRaises(KeyError):
            data.load_dataset("cirr", stage_bad_val, "full", strict=False)

        # Other datasets reject mode='test1'
        with self.assertRaises(ValueError):
            data.load_dataset("circo", stage, "test1", strict=False)

        # Local scorers refuse unlabeled data
        with self.assertRaisesRegex(ValueError, "unlabeled"):
            metrics.metrics("cirr", ["a", "b"], {})
        with self.assertRaisesRegex(ValueError, "unlabeled"):
            metrics.metrics("cirr", ["a", "b"], None)
        with self.assertRaisesRegex(ValueError, "disabled"):
            scoring.evaluate_cache("cirr", ds_test.queries, {}, stage, {})

        with self.assertRaisesRegex(ValueError, "unlabeled"):
            v7_evaluate.score_labeled_predictions("cirr", ds_test.queries, None, {})

    def test_png_integrity_and_missing_test1_blocks_verified_json(self):
        stage = self.root / "integrity"
        by_split = _build_cirr_fixture(stage, train_queries=10, val_queries=1, test_queries=2)
        checks = stage / "checks"
        checks.mkdir(parents=True, exist_ok=True)
        # Seed stale verified.json; a failing check must delete it!
        save(checks / "verified.json", {"stale": True})

        # Corrupt one image, empty one image, delete one test1 image
        test_rels = list(by_split["test1"].values())
        (stage / test_rels[0]).write_bytes(b"not a valid png")
        (stage / test_rels[1]).write_bytes(b"")
        (stage / test_rels[2]).unlink()

        with self.assertRaisesRegex(ValueError, "3 missing or unreadable"):
            dw.check("cirr", stage, checks, strict=False)
        self.assertFalse((checks / "verified.json").exists())
        err_text = (checks / "errors_test1.csv").read_text(encoding="utf-8")
        for idx in (0, 1, 2):
            self.assertIn(Path(test_rels[idx]).name, err_text)

    def test_inventory_duplicates_missing_test1_resume_and_test_source(self):
        stage = self.root / "workflow"
        existing = self.root / "existing_v1"
        cache = self.root / "cache"
        cache.mkdir(parents=True, exist_ok=True)
        by_split = _build_cirr_fixture(stage, write_images=False, train_queries=10, val_queries=1, test_queries=2)
        # Seed existing_v1 with train & val only (read-only input simulation)
        for split in ("train", "val"):
            for rel in by_split[split].values():
                _write_png(existing / rel, color=(50, 90, 130))
        existing_snapshot = sorted(str(p.relative_to(existing)) for p in existing.rglob("*") if p.is_file())

        # Create a WISER-like ZIP that lacks all test1 images
        partial_zip = cache / "CIRR.zip"
        _make_zip_from_map(
            partial_zip,
            [*by_split["train"].values(), *by_split["val"].values()],
        )

        # Fake metadata download (JSONs already written in stage)
        with patch.object(dw, "fetch", side_effect=lambda url, path: path):
            with self.assertRaisesRegex(RuntimeError, "test1"):
                dw.install("cirr", stage, cache, keep=True, existing_dir=existing)

        # Verify archive_inventory.csv counts accurately
        with (stage / "checks/archive_inventory.csv").open(encoding="utf-8") as f:
            inv_rows = {r["split"]: r for r in csv.DictReader(f)}
        self.assertEqual(int(inv_rows["train"]["missing"]), 0)
        self.assertEqual(int(inv_rows["val"]["missing"]), 0)
        self.assertEqual(int(inv_rows["test1"]["expected"]), len(by_split["test1"]))
        self.assertEqual(int(inv_rows["test1"]["found"]), 0)
        self.assertEqual(int(inv_rows["test1"]["missing"]), len(by_split["test1"]))

        # missing_test1.csv lists all missing test1 images
        with (stage / "checks/missing_test1.csv").open(encoding="utf-8") as f:
            miss_rows = list(csv.DictReader(f))
        self.assertEqual(len(miss_rows), len(by_split["test1"]))

        # Corrupt one staged train image to verify resume repairs corrupt files
        first_train_rel = next(iter(by_split["train"].values()))
        (stage / first_train_rel).write_bytes(b"corrupt")

        # Provide CIRR_TEST_SOURCE as a directory and resume
        nlvr_dir = self.root / "nlvr_dir"
        for rel in by_split["test1"].values():
            _write_png(nlvr_dir / Path(rel).name, color=(20, 140, 200))

        with patch.object(dw, "fetch", side_effect=lambda url, path: path):
            dw.install("cirr", stage, cache, keep=True, test_source=nlvr_dir, existing_dir=existing)

        # Existing source directory was never modified
        self.assertEqual(
            existing_snapshot,
            sorted(str(p.relative_to(existing)) for p in existing.rglob("*") if p.is_file()),
        )

        # Check succeeds across all 3 splits and writes complete verified.json
        summary = dw.check("cirr", stage, stage / "checks", strict=False)
        self.assertEqual(summary["errors"], 0)
        self.assertEqual(summary["train"]["queries_checked"], 10)
        self.assertEqual(summary["val"]["queries_checked"], 1)
        self.assertEqual(summary["test1"]["queries_checked"], 2)
        self.assertEqual(len(summary["files"]), 6)
        self.assertEqual(summary["revision"], dw.SOURCES["cirr"])
        self.assertIn("created_at", summary)
        self.assertTrue((stage / "checks/verified.json").is_file())

        # Test CIRR_TEST_SOURCE as a ZIP archive too
        stage_zip_src = self.root / "workflow_zip_src"
        by_split2 = _build_cirr_fixture(stage_zip_src, write_images=False, train_queries=10, val_queries=1, test_queries=2)
        test_zip = self.root / "nlvr_test.zip"
        _make_zip_from_map(test_zip, list(by_split2["test1"].values()), prefix="nlvr2/")
        with patch.object(dw, "fetch", side_effect=lambda url, path: path):
            dw.install("cirr", stage_zip_src, cache, keep=True, test_source=test_zip)
        summary2 = dw.check("cirr", stage_zip_src, stage_zip_src / "checks", strict=False)
        self.assertEqual(summary2["errors"], 0)

        # Duplicate basename in CIRR.zip for a needed image MUST fail before unpacking
        dup_zip = self.root / "dup_cirr.zip"
        target_rel = next(iter(by_split2["test1"].values()))
        with zipfile.ZipFile(dup_zip, "w") as archive:
            archive.writestr("a/" + target_rel, _png_bytes((1, 2, 3)))
            archive.writestr("b/" + target_rel, _png_bytes((4, 5, 6)))
        inv = dw.inventory_cirr_archive(dup_zip, by_split2, self.root / "dup_inv.csv")
        self.assertEqual(inv["duplicates"], [Path(target_rel).name])

    def test_regression_modes_and_export_filters_before_top50(self):
        stage = self.root / "export_fixture"
        # Need >= 65 test1 images so a group member can sit at rank #60 (outside Top-50!)
        _build_cirr_fixture(stage, train_queries=180, val_queries=2, test_queries=2)
        # Expand test1 gallery to 65 images and set members explicitly
        test_ids = [f"test1-{i}-0-img0" for i in range(65)]
        test_split = {iid: f"./test1/{iid}.png" for iid in test_ids}
        save(stage / "image_splits/split.rc2.test1.json", test_split)
        for iid, rel in test_split.items():
            if not (stage / rel).is_file():
                _write_png(stage / rel, color=(12, 34, 56))
        members_0 = [test_ids[0], test_ids[58], test_ids[59], test_ids[60], test_ids[61], test_ids[62]]
        members_1 = [test_ids[1], test_ids[2], test_ids[3], test_ids[4], test_ids[5], test_ids[6]]
        save(
            stage / "captions/cap.rc2.test1.json",
            [
                dict(pairid=9001, reference=test_ids[0], caption="q0", img_set=dict(members=members_0)),
                dict(pairid=9002, reference=test_ids[1], caption="q1", img_set=dict(members=members_1)),
            ],
        )

        # Regression: smoke=10, dev=40, pilot=120 disjoint refs, full=val, test1=2
        seen_refs = set()
        for mode, expected_n in cirr.TRAIN_SIZES.items():
            ds_tr = data.load_dataset("cirr", stage, mode, seed=17, strict=False)
            self.assertEqual(ds_tr.split, "train")
            self.assertEqual(len(ds_tr.queries), expected_n)
            refs = {q["reference"] for q in ds_tr.queries}
            self.assertTrue(seen_refs.isdisjoint(refs))
            seen_refs |= refs
        self.assertEqual(len(data.load_dataset("cirr", stage, "full", strict=False).queries), 2)

        ds_test = data.load_dataset("cirr", stage, "test1", strict=False)
        self.assertEqual(len(ds_test.queries), 2)

        # Build ranking for 9001 where ALL non-reference group members sit at positions >= 58 (outside Top-50!)
        # Include `.png` suffix, reference ID, and duplicate ID to verify cleaning.
        non_members = [iid for iid in test_ids if iid not in set(members_0)]  # 59 items
        rank_9001 = [
            members_0[0] + ".png",  # reference -> must be excluded
            non_members[0] + ".png",
            non_members[0],  # duplicate -> must be removed
            *[i + ".png" for i in non_members[1:55]],
            members_0[3] + ".png",  # index > 50, must still appear first in subset!
            members_0[1] + ".png",
            members_0[2] + ".png",
            members_0[4] + ".png",
            members_0[5] + ".png",
            *non_members[55:],
        ]
        rank_9002 = [iid for iid in test_ids]
        out_dir = self.root / "submission"
        recall_path, subset_path = cirr.export_cirr_test1(
            ds_test, {"9001": rank_9001, "9002": rank_9002}, out_dir, strict=False
        )
        recall_raw = recall_path.read_text(encoding="utf-8")
        subset_raw = subset_path.read_text(encoding="utf-8")
        self.assertNotIn(" ", recall_raw)  # compact JSON
        self.assertNotIn(" ", subset_raw)
        recall_obj = json.loads(recall_raw)
        subset_obj = json.loads(subset_raw)
        self.assertEqual(recall_obj["version"], "rc2")
        self.assertEqual(recall_obj["metric"], "recall")
        self.assertEqual(subset_obj["version"], "rc2")
        self.assertEqual(subset_obj["metric"], "recall_subset")
        self.assertEqual(len(recall_obj["9001"]), 50)
        self.assertNotIn(test_ids[0], recall_obj["9001"])
        self.assertTrue(all(not x.endswith(".png") for x in recall_obj["9001"]))
        # Critical check: subset candidates came from FULL ranking before Top-50 cut!
        self.assertEqual(subset_obj["9001"], [members_0[3], members_0[1], members_0[2]])
        self.assertEqual(len(subset_obj["9002"]), 3)
        self.assertLessEqual(recall_path.stat().st_size, 5 * 1024 * 1024)
        self.assertLessEqual(subset_path.stat().st_size, 5 * 1024 * 1024)

        # Missing query key or tiny size cap must raise
        with self.assertRaisesRegex(ValueError, "mismatch"):
            cirr.export_cirr_test1(ds_test, {"9001": rank_9001}, out_dir, strict=False)
        with self.assertRaisesRegex(ValueError, "size limit"):
            cirr.export_cirr_test1(
                ds_test, {"9001": rank_9001, "9002": rank_9002}, out_dir, strict=False, max_bytes=10
            )

    def test_blank_caption_allowed_only_on_cirr_test1_and_schema_fallback_nonempty(self):
        from cer.schema import parse_cer_initial

        stage = self.root / "blank_cap"
        _build_cirr_fixture(stage, val_queries=2, test_queries=2)
        test_cap = stage / "captions" / "cap.rc2.test1.json"
        t_rows = json.loads(test_cap.read_text(encoding="utf-8"))
        t_rows[0]["caption"] = " "
        save(test_cap, t_rows)

        ds_test = cirr.read_split(stage, "test1", strict=False)
        ds_test.check(strict=False)

        val_cap = stage / "captions" / "cap.rc2.val.json"
        v_rows = json.loads(val_cap.read_text(encoding="utf-8"))
        v_rows[0]["caption"] = " "
        save(val_cap, v_rows)
        ds_val = cirr.read_split(stage, "val", strict=False)
        with self.assertRaisesRegex(ValueError, "Empty instruction"):
            ds_val.check(strict=False)

        parsed_empty = parse_cer_initial("", " ")
        self.assertTrue(parsed_empty["q_core"])
        self.assertTrue(parsed_empty["positives"])
        parsed_bad = parse_cer_initial("not json", " ")
        self.assertTrue(parsed_bad["q_core"])
        self.assertTrue(parsed_bad["positives"])


if __name__ == "__main__":
    unittest.main()
