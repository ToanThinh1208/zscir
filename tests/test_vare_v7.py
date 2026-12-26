"""Comprehensive CPU unit tests for VARE-CIR V7 (`configs/vare_v7.yaml` and `zscir/vare_v7/*`)."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from cer import config as cer_config
from cer import retrieval as cer_retrieval
from cer import scoring as cer_scoring
from zscir.common import PROJECT, save
from zscir.data import Dataset, ImageSpec, InferenceDataset
from zscir.vare_v7 import (
    cache,
    config,
    evaluate,
    policy,
    retrieval,
    runner,
    verify,
)


def _unit_mat(rows: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(rows, axis=1, keepdims=True)
    return (rows / np.maximum(norms, 1e-12)).astype(np.float32)


def _fake_encode(texts: list[str]) -> np.ndarray:
    out = []
    for t in texts:
        h = sum((i + 1) * ord(ch) for i, ch in enumerate(t))
        rng = np.random.default_rng(h % (2**32))
        out.append(rng.standard_normal(8))
    return _unit_mat(np.asarray(out, dtype=np.float32))


class _MockVLM:
    """Deterministic CPU mock implementing `generate_json` and `score_yesno_batch`."""

    def __init__(self, *, score_fn=None, fail_on_call: int | None = None):
        self.score_fn = score_fn
        self.fail_on_call = fail_on_call
        self.yesno_calls: list[int] = []
        self.seen_prompts: list[str] = []
        self.call_counter = 0

    def generate_json(self, prompt_text, images, *, max_new_tokens=96, max_pixels=401408):
        self.seen_prompts.append(prompt_text)
        return json.dumps({"q_core": "a target image matching the requested edit"})

    def score_yesno_batch(self, items, *, max_pixels=150528, batch_size=4):
        self.call_counter += 1
        if self.fail_on_call is not None and self.call_counter == self.fail_on_call:
            raise RuntimeError("simulated GPU crash")
        self.yesno_calls.append(len(items))
        scores = []
        for imgs, prompt in items:
            self.seen_prompts.append(prompt)
            if self.score_fn is not None:
                scores.append(float(self.score_fn(imgs, prompt)))
            else:
                # Deterministic score from candidate image pixel values (last image).
                px = np.asarray(imgs[-1], dtype=np.float32)
                scores.append(float((px.mean() / 127.5) * 3.0 - 1.5))
        return scores


def _make_image_gallery(root: Path, ids: list[str], *, varied_sizes: bool = False) -> dict[str, ImageSpec]:
    root.mkdir(parents=True, exist_ok=True)
    gallery: dict[str, ImageSpec] = {}
    for idx, iid in enumerate(ids):
        p = root / f"{iid}.png"
        val = (idx * 37) % 255
        size = (28 + (idx % 3) * 28, 28 + ((idx + 1) % 2) * 28) if varied_sizes else (28, 28)
        Image.new("RGB", size, (val, (val + 50) % 255, (val + 100) % 255)).save(p)
        gallery[iid] = ImageSpec(p)
    return gallery


def _make_synthetic_circo(root: Path, *, n_val: int = 3, n_test: int = 2, n_gallery: int = 90):
    img_dir = root / "imgs"
    gids = [str(1000 + i) for i in range(n_gallery)]
    gallery = _make_image_gallery(img_dir, gids, varied_sizes=True)
    rng = np.random.default_rng(17)
    vectors = _unit_mat(rng.standard_normal((n_gallery, 8)))

    val_queries = []
    val_labels = {}
    for i in range(n_val):
        qid = str(i)
        val_queries.append({"id": qid, "reference": gids[i], "instruction": f"edit val {i}", "group": "circo"})
        val_labels[qid] = {"targets": [gids[i + 5]], "members": []}
    val_ds = Dataset("circo", "val", val_queries, val_labels, gallery, {"circo": sorted(gallery)})

    test_queries = []
    for i in range(n_test):
        qid = str(i)  # Intentionally overlaps val IDs ("0", "1", ...)!
        test_queries.append(
            {"id": qid, "reference": gids[i + 10], "instruction": f"edit test {i}", "group": "circo"}
        )
    test_ds = InferenceDataset(
        "circo", "test", test_queries, gallery, {"circo": sorted(gallery)}, {q["id"]: [] for q in test_queries}
    )
    return val_ds, test_ds, sorted(gallery), vectors


class ConfigAndCacheTests(unittest.TestCase):
    def test_config_stdlib_roundtrip_and_hash_determinism(self):
        cfg1, h1, p1 = config.resolve_config(force_stdlib_yaml=True)
        cfg2, h2, p2 = config.resolve_config(policy_name="v61_k80", force_stdlib_yaml=True)
        self.assertEqual(h1, h2)
        self.assertEqual(p1, p2)
        self.assertEqual(cfg1["default_dataset"], "circo")
        self.assertFalse(cfg1["lever3_enabled"])
        self.assertEqual(cfg1["tau_anchor"], 1.5)
        self.assertEqual(cfg1["w_r"], 0.10)
        self.assertEqual(cfg1["clip_revision"], cer_config.DEFAULT_CFG["clip_revision"])
        self.assertEqual(cfg1["vlm_revision"], cer_config.DEFAULT_CFG["vlm_revision"])

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "resolved.yaml"
            config.save_resolved_config(cfg1, out, force_stdlib=True)
            reloaded = config.load_yaml(out, force_stdlib=True)
            self.assertEqual(reloaded["tau_anchor"], 1.5)
            self.assertEqual(reloaded["alphas"], [0.55, 0.75, 0.9])
            self.assertEqual(reloaded["prompts"]["system"], cfg1["prompts"]["system"])

    def test_config_fail_fast_on_missing_v61_key_and_lever3(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text("version: test\nseed: 17\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "tau_anchor"):
                config.resolve_config(bad, force_stdlib_yaml=True)

        with self.assertRaisesRegex(ValueError, "Lever 3"):
            config.resolve_config(overrides={"lever3_enabled": True}, force_stdlib_yaml=True)

    def test_v61_cache_readonly_and_id_keyed_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            cdir = Path(tmp) / "cache_v61"
            cdir.mkdir()
            np.savez_compressed(
                cdir / "stage2_pools.npz",
                qids=np.asarray(["10", "2"]),
                ids_10=np.asarray(["a", "b", "c"]),
                sr_10=np.asarray([0.9, 0.8, 0.7], dtype=np.float32),
                ids_2=np.asarray(["x", "y", "z"]),
                sr_2=np.asarray([0.6, 0.5, 0.4], dtype=np.float32),
            )
            # Reversed row order vs stage2 qids!
            (cdir / "stage3_global_logits.jsonl").write_text(
                json.dumps({"id": "2", "logits": {"x": 1.0, "y": 0.2}})
                + "\n"
                + json.dumps({"id": "10", "logits": {"a": 2.0, "b": 0.3}})
                + "\n",
                encoding="utf-8",
            )
            (cdir / "lever2_expansion_logits_k50.jsonl").write_text(
                json.dumps({"id": "2", "anchors": ["x"], "logits": {"w": 1.5}}) + "\n"
                + json.dumps({"id": "10", "anchors": ["a"], "logits": {"d": 1.6}}) + "\n",
                encoding="utf-8",
            )
            (cdir / "lever2_expansion_logits.jsonl").write_text(
                json.dumps({"id": "10", "anchors": ["a"], "logits": {"e": 2.1}}) + "\n"
                + json.dumps({"id": "2", "anchors": ["x"], "logits": {"v": 0.8}}) + "\n",
                encoding="utf-8",
            )
            before = {p.name: p.read_bytes() for p in sorted(cdir.iterdir())}
            loaded = cache.load_v61_cache(cdir, expected_queries=2, expected_s3_scores=4, strict=True)
            self.assertEqual(loaded["stage3_map"]["10"]["logits"]["a"], 2.0)
            self.assertEqual(loaded["stage3_map"]["2"]["logits"]["x"], 1.0)
            after = {p.name: p.read_bytes() for p in sorted(cdir.iterdir())}
            self.assertEqual(before, after)

    def test_manifest_rejects_val_test_id_collision_and_hash_drift(self):
        cfg, cfg_h, pr_h = config.resolve_config(force_stdlib_yaml=True)
        q_val = [{"id": "0", "reference": "100", "instruction": "a", "group": "circo"}]
        q_test = [{"id": "0", "reference": "200", "instruction": "b", "group": "circo"}]
        m_val = cache.build_manifest("circo", "val", "v61_k80", "r1", q_val, cfg, cfg_h, pr_h)
        m_test = cache.build_manifest("circo", "test", "v61_k80", "r1", q_test, cfg, cfg_h, pr_h)
        m_drift = cache.build_manifest("circo", "val", "v61_k80", "r1", q_val, cfg, "other_hash", pr_h)
        m_vlm = cache.build_manifest(
            "circo", "val", "v61_k80", "r1", q_val, {**cfg, "vlm_revision": "bad"}, cfg_h, pr_h
        )
        with tempfile.TemporaryDirectory() as tmp:
            rdir = Path(tmp) / "run"
            rdir.mkdir()
            cache.write_manifest(rdir, m_val)
            with self.assertRaises(cache.ManifestMismatchError):
                cache.validate_manifest(rdir, m_test, queries=q_test)
            with self.assertRaises(cache.ManifestMismatchError):
                cache.validate_manifest(rdir, m_drift)
            with self.assertRaises(cache.ManifestMismatchError):
                cache.validate_manifest(rdir, m_vlm)

            zpath = cache.CheckpointZipper(Path(tmp) / "zips").pack_checkpoint_zip(rdir, "val.zip")
            with self.assertRaises(cache.ManifestMismatchError):
                cache.restore_from_checkpoint_zip(zpath, Path(tmp) / "restored", expected_manifest=m_test)


class PolicyAndRetrievalTests(unittest.TestCase):
    def test_retrieval_exact_parity_with_v61(self):
        cfg, _, _ = config.resolve_config(force_stdlib_yaml=True)
        rng = np.random.default_rng(7)
        ids = [f"img_{i:03d}" for i in range(60)]
        vecs = _unit_mat(rng.standard_normal((60, 8)))
        lookup = {iid: idx for idx, iid in enumerate(ids)}
        hyp = {"q_core": "blue car on road", "positives": ["blue car on road"], "fallback": False}

        ref_res = cer_retrieval.retrieve_role_multivector(
            ids, vecs, lookup, ids[0], hyp, _fake_encode, cfg, instruction="make the car blue"
        )
        v7_res = retrieval.retrieve_query(
            ids, vecs, lookup, ids[0], hyp, _fake_encode, cfg, instruction="make the car blue"
        )
        self.assertEqual(ref_res["pool_ids"], v7_res["pool_ids"])
        self.assertEqual(ref_res["s_r"], v7_res["s_r"])

    def test_m1_strict_anti_leakage_ranks_51_to_80(self):
        cfg, _, _ = config.resolve_config(policy_name="m1", force_stdlib_yaml=True)
        pool = [f"c{i:03d}" for i in range(100)]
        sr = {cid: 1.0 / (i + 1) for i, cid in enumerate(pool)}
        base_50 = {cid: (3.0 if i < 6 else -0.5) for i, cid in enumerate(pool[:50])}
        wild_80 = dict(base_50)
        for cid in pool[50:80]:
            wild_80[cid] = 999.0  # Extreme poison scores that must NEVER affect K50 decision.
        dec_clean = policy.decide_stage3_cutoff(pool, sr, base_50, cfg)
        dec_poison = policy.decide_stage3_cutoff(pool, sr, wild_80, cfg)
        self.assertEqual(dec_clean, dec_poison)
        self.assertEqual(dec_clean["k_chosen"], 50)
        self.assertTrue(dec_clean["stop_early"])

    def test_m2_margin_zero_parity_single_penalty_and_decoupling(self):
        pool = [f"c{i:03d}" for i in range(100)]
        sr = {cid: 1.0 / (i + 1) for i, cid in enumerate(pool)}
        base_logits = {cid: 2.0 - 0.03 * i for i, cid in enumerate(pool[:80])}
        ext_logits = {"c085": 2.0, "c090": 1.99}
        combined = {**base_logits, **ext_logits}

        rk_v61, s1_v61 = cer_scoring.rank_tier1(
            pool, sr, combined, cutoff_k=80, w_r=0.10, z_clip=5.0, extra_ids=["c085", "c090"]
        )
        rk_m0, s1_m0 = policy.rank_base_tier1(
            pool, sr, combined, cutoff_k=80, w_r=0.10, z_clip=5.0, extra_ids=["c085", "c090"], expansion_margin=0.0
        )
        self.assertEqual(rk_v61, rk_m0)
        self.assertEqual(s1_v61, s1_m0)

        rk_m12, s1_m12 = policy.rank_base_tier1(
            pool, sr, combined, cutoff_k=80, w_r=0.10, z_clip=5.0, extra_ids=["c085", "c090"], expansion_margin=0.12
        )
        # In-pool scores untouched; out-of-pool penalized strictly once by 0.12.
        self.assertAlmostEqual(s1_m12["c000"], s1_m0["c000"], places=12)
        self.assertAlmostEqual(s1_m12["c085"], s1_m0["c085"] - 0.12, places=12)
        self.assertAlmostEqual(s1_m12["c090"], s1_m0["c090"] - 0.12, places=12)
        # Unscored tail untouched.
        tail_v61 = [c for c in pool if c not in combined]
        self.assertEqual(rk_m12[82:], tail_v61)

        # Decoupling: m2_margin still expands; m2_skip sets expansion_count=0.
        l2_k80 = {"anchors": ["c000"], "logits": ext_logits}
        cfg_margin, _, _ = config.resolve_config(policy_name="m2_margin", force_stdlib_yaml=True)
        tr_margin = policy.replay_query_policy("0", pool, sr, base_logits, l2_k80, l2_k80, cfg_margin)
        self.assertGreater(tr_margin["expansion_count"], 0)
        self.assertEqual(tr_margin["margin_applied"], 0.12)

        cfg_skip, _, _ = config.resolve_config(policy_name="m2_skip", force_stdlib_yaml=True)
        strong_base = {cid: (3.0 if i < 6 else -0.5) for i, cid in enumerate(pool[:80])}
        tr_skip = policy.replay_query_policy("0", pool, sr, strong_base, l2_k80, l2_k80, cfg_skip)
        self.assertEqual(tr_skip["expansion_count"], 0)
        self.assertEqual(tr_skip["stop_reason"], "m2_skip_confident")

    def test_m3_anchor_stability_strict_gt_and_tie_fallback(self):
        cfg, _, _ = config.resolve_config(policy_name="m3", force_stdlib_yaml=True)
        pool = [f"c{i:03d}" for i in range(90)]
        sr = {cid: 1.0 / (i + 1) for i, cid in enumerate(pool)}
        logits = {cid: -1.0 for cid in pool[:80]}
        logits["c000"] = 5.0
        logits["c001"] = 4.0
        logits["c002"] = 3.0
        logits["c070"] = 2.5

        res_50 = policy.select_m3_anchors(pool, sr, logits, ["c000"], ["c070"], cfg)
        self.assertEqual(res_50["anchor_source"], "k50")
        self.assertAlmostEqual(res_50["mean_50"], 4.0 / (1.0 + 4.0), places=9)
        self.assertAlmostEqual(res_50["mean_80"], 0.0, places=9)

        # Tie -> must fall back to k80.
        res_tie = policy.select_m3_anchors(pool, sr, logits, ["c000"], ["c000"], cfg)
        self.assertEqual(res_tie["anchor_source"], "k80")

        # Missing group -> must fall back to k80.
        res_miss = policy.select_m3_anchors(pool, sr, logits, [], ["c000"], cfg)
        self.assertEqual(res_miss["anchor_source"], "k80")


class VerifyAndCheckpointTests(unittest.TestCase):
    def test_segmented_verifier_k50_to_k80_adds_only_30_and_buckets_accurately(self):
        cfg, _, _ = config.resolve_config(force_stdlib_yaml=True)
        with tempfile.TemporaryDirectory() as tmp:
            ids = [f"i{i:03d}" for i in range(85)]
            gallery = _make_image_gallery(Path(tmp) / "g", ids, varied_sizes=True)
            ds = Dataset("circo", "val", [], {}, gallery, {"circo": ids})
            q = {"id": "0", "reference": ids[0], "instruction": "make it blue", "group": "circo"}
            hyp = {"q_core": "a blue object"}
            vlm = _MockVLM()
            verifier = verify.SegmentedVerifier(vlm, cfg)

            logits50, tel50 = verifier.score_candidates(ds, q, hyp, ids[1:51])
            self.assertEqual(tel50["actual_vlm_calls"], 50)
            logits80, tel80 = verifier.score_candidates(ds, q, hyp, ids[1:81], existing_logits=logits50)
            self.assertEqual(tel80["actual_vlm_calls"], 30)
            self.assertEqual(tel80["cache_hits"], 50)
            # Every ID score matches exact image mean deterministic formula despite bucketing!
            for cid in ids[1:81]:
                expected = float((np.asarray(gallery[cid].open(), dtype=np.float32).mean() / 127.5) * 3.0 - 1.5)
                self.assertAlmostEqual(logits80[cid], expected, places=5)

    def test_rolling_zip_crash_recovery_and_soft_stop_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val_ds, _, gids, vecs = _make_synthetic_circo(root / "data", n_val=4, n_test=2, n_gallery=80)
            out_root = root / "out"

            # Simulate crash on query 3 (after segment 1 completes query 1 & 2).
            crashing_vlm = _MockVLM(fail_on_call=12)
            # First run stage1 + stage2 cleanly.
            runner.run_live_pipeline(
                "circo",
                "smoke",
                root / "data",
                out_root,
                policy="m2_margin",
                run_id="r_crash",
                stages=["stage1", "stage2"],
                ds_override=val_ds,
                vlm_override=_MockVLM(),
                encode_texts_override=_fake_encode,
                gallery_override=(gids, vecs),
            )
            with self.assertRaisesRegex(RuntimeError, "simulated GPU crash"):
                runner.run_live_pipeline(
                    "circo",
                    "smoke",
                    root / "data",
                    out_root,
                    policy="m2_margin",
                    run_id="r_crash",
                    stages=["stage3_policy"],
                    zip_every_queries=1,
                    ds_override=val_ds,
                    vlm_override=crashing_vlm,
                    encode_texts_override=_fake_encode,
                    gallery_override=(gids, vecs),
                )

            ckpt_zip = out_root / "checkpoints_zip" / "circo_val_m2_margin_checkpoint_latest.zip"
            self.assertTrue(ckpt_zip.is_file())
            with zipfile.ZipFile(ckpt_zip, "r") as zf:
                self.assertIsNone(zf.testzip())

            # Resume into a brand-new clean out_root purely from checkpoint ZIP.
            resumed_root = root / "resumed_out"
            res = runner.run_live_pipeline(
                "circo",
                "smoke",
                root / "data",
                resumed_root,
                policy="m2_margin",
                run_id="r_crash",
                prev_checkpoint_zip=ckpt_zip,
                stages=["stage1", "stage2", "stage3_policy"],
                ds_override=val_ds,
                vlm_override=_MockVLM(),
                encode_texts_override=_fake_encode,
                gallery_override=(gids, vecs),
            )
            self.assertEqual(res["status"], "complete")
            self.assertEqual(res["done_count"], 4)
            pq = cache.load_jsonl_by_id(Path(res["run_dir"]) / "per_query.jsonl")
            self.assertEqual(sorted(pq.keys()), ["0", "1", "2", "3"])


class CircoTestAndBenchmarksTests(unittest.TestCase):
    def test_real_circo_test_json_schema_if_present(self):
        real_dir = PROJECT / "notebook" / "ZSCIR" / "data" / "circo"
        if not (real_dir / "annotations" / "test.json").is_file():
            self.skipTest("Real CIRCO test.json not present locally")
        ds_test = evaluate.load_circo_test_split(real_dir, mode="full", strict=True)
        self.assertEqual(len(ds_test.queries), 800)
        self.assertEqual(len(ds_test.gallery), 123403)
        for q in ds_test.queries:
            self.assertNotIn("shared_concept", q)
        ds_smoke = evaluate.load_circo_test_split(real_dir, mode="smoke", smoke_limit=10, seed=17, strict=True)
        self.assertEqual(len(ds_smoke.queries), 10)

    def test_export_circo_test_and_unlabeled_scorer_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, test_ds, gids, _ = _make_synthetic_circo(root / "d", n_val=2, n_test=2, n_gallery=70)
            rankings = {q["id"]: [c for c in gids if c != q["reference"]][:60] for q in test_ds.queries}
            out = evaluate.export_circo_test(test_ds, rankings, root / "pred", strict=False, make_zip=True)
            data = json.loads(out["json"].read_text(encoding="utf-8"))
            self.assertEqual(sorted(data.keys()), ["0", "1"])
            for q in test_ds.queries:
                preds = data[q["id"]]
                self.assertEqual(len(preds), 50)
                self.assertTrue(all(isinstance(x, int) for x in preds))
                self.assertNotIn(int(q["reference"]), preds)
            self.assertTrue(out["zip"].is_file())
            with zipfile.ZipFile(out["zip"], "r") as zf:
                self.assertIsNone(zf.testzip())
                self.assertIn("submission.json", zf.namelist())

            # Scorer must strictly refuse unlabeled splits.
            with self.assertRaisesRegex(ValueError, "unlabeled"):
                evaluate.score_labeled_predictions("circo", test_ds.queries, None, {"v61_k80": rankings})

    def test_genecis_small_pool_crop_and_task_aware_prompt(self):
        cfg, _, _ = config.resolve_config(
            overrides={"genecis_prompt_mode": "task_aware"}, force_stdlib_yaml=True
        )
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "raw.png"
            # Left half red, right half blue so crop_attribute visibly changes the image!
            img = Image.new("RGB", (100, 100), (255, 0, 0))
            img.paste(Image.new("RGB", (50, 100), (0, 0, 255)), (50, 0))
            img.save(img_path)

            gallery = {
                "ref": ImageSpec(img_path, (55.0, 10.0, 40.0, 40.0)),
                **{f"c{i}": ImageSpec(img_path, (5.0, 10.0, 30.0, 30.0)) for i in range(10)},
            }
            q = {"id": "focus_attribute-0", "reference": "ref", "instruction": "color", "group": "focus_attribute"}
            use_ref, prompt = verify.format_verify_prompt(cfg, q, {"q_core": "color"})
            self.assertTrue(use_ref)
            self.assertIn("SAME \"color\"", prompt)

            pool = sorted(k for k in gallery if k != "ref")
            dec = policy.decide_stage3_cutoff(pool, {c: 1.0 for c in pool}, {c: 0.5 for c in pool}, cfg)
            self.assertEqual(dec["branch_reason"], "small_pool_exhaustive")
            self.assertEqual(dec["k_chosen"], 10)
            exp_dec = policy.decide_lever2_expansion(pool, {c: 1.0 for c in pool}, {c: 0.5 for c in pool}, k_chosen=10, cfg=cfg)
            self.assertFalse(exp_dec["run_expansion"])

    def test_fashioniq_and_genecis_macro_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            gids = [f"g{i}" for i in range(20)]
            gallery = _make_image_gallery(Path(tmp) / "g", gids)
            # FashionIQ 3 groups
            fiq_qs = [
                {"id": f"{grp}-0", "reference": gids[0], "instruction": "red and short", "group": grp}
                for grp in ("dress", "shirt", "toptee")
            ]
            fiq_labs = {q["id"]: {"targets": [gids[1]], "members": []} for q in fiq_qs}
            ranks_ctrl = {q["id"]: gids[2:12] + [gids[1]] for q in fiq_qs}
            ranks_new = {q["id"]: [gids[1]] + gids[2:12] for q in fiq_qs}
            res = evaluate.score_labeled_predictions(
                "fashioniq",
                fiq_qs,
                fiq_labs,
                {"v61_k80": ranks_ctrl, "m2_margin": ranks_new},
                control_method="v61_k80",
                bootstrap=100,
            )
            self.assertTrue(res["macro_computed"])
            macro_row = next(r for r in res["metrics_rows"] if r["group"] == "macro" and r["method"] == "m2_margin")
            self.assertAlmostEqual(macro_row["R@10"], 100.0, places=5)

    def test_end_to_end_circo_live_and_autotest_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val_ds, test_ds, gids, vecs = _make_synthetic_circo(root / "data", n_val=3, n_test=2, n_gallery=70)
            out_root = root / "out"
            mock_vlm = _MockVLM()

            live_res = runner.run_live_pipeline(
                "circo",
                "smoke",
                root / "data",
                out_root,
                policy="m2_margin",
                run_id="e2e",
                ds_override=val_ds,
                vlm_override=mock_vlm,
                encode_texts_override=_fake_encode,
                gallery_override=(gids, vecs),
            )
            self.assertEqual(live_res["status"], "complete")

            # With run_test=False (default), CIRCO Test MUST be skipped (0 extra VLM calls).
            calls_before = len(mock_vlm.yesno_calls)
            auto_no_test = runner.run_autotest(
                "circo",
                "smoke",
                root / "data",
                out_root,
                policy="m2_margin",
                run_id="e2e",
                run_test=False,
                ds_override=val_ds,
                test_ds_override=test_ds,
                vlm_override=mock_vlm,
                encode_texts_override=_fake_encode,
                gallery_override=(gids, vecs),
            )
            self.assertEqual(auto_no_test["status"], "complete")
            self.assertIsNone(auto_no_test["circo_test"])
            self.assertEqual(len(mock_vlm.yesno_calls), calls_before)

            # With run_test=True, auto-test scores Val AND runs CIRCO Test + packs final bundle ZIP.
            auto_res = runner.run_autotest(
                "circo",
                "smoke",
                root / "data",
                out_root,
                policy="m2_margin",
                run_id="e2e",
                run_test=True,
                strict_export=False,
                ds_override=val_ds,
                test_ds_override=test_ds,
                vlm_override=mock_vlm,
                encode_texts_override=_fake_encode,
                gallery_override=(gids, vecs),
            )
            self.assertEqual(auto_res["status"], "complete")
            self.assertEqual(auto_res["circo_test"]["query_count"], 2)
            final_zip = Path(auto_res["final_bundle_zip"])
            self.assertTrue(final_zip.is_file())
            with zipfile.ZipFile(final_zip, "r") as zf:
                self.assertIsNone(zf.testzip())
                names = set(zf.namelist())
                self.assertIn("metrics.csv", names)
                self.assertIn("budget.csv", names)
                self.assertIn("circo_test/predictions/circo_test_predictions.json", names)
                self.assertIn("circo_test/predictions/circo_test_submission.zip", names)

    def test_single_notebook_fresh_and_resume(self):
        folder = PROJECT / "notebook"
        self.assertEqual(sorted(p.name for p in folder.glob("VARE_V7*.ipynb")), ["VARE_V7.ipynb"])
        nb = json.loads((folder / "VARE_V7.ipynb").read_text())
        code = [compile("".join(c["source"]), "VARE_V7.ipynb", "exec")
                for c in nb["cells"] if c["cell_type"] == "code"]
        env = {}
        exec(code[0], env)
        self.assertIs(env["RESUME"], False)
        self.assertEqual(env["DATASET"], "circo")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            env.update(PROJECT_DIR=PROJECT, DATA_DIR=root, CHECKPOINT=root / "ignored.zip")
            with mock.patch.object(Path, "cwd", return_value=root):
                exec(code[1], env)
            env.update(INPUT=root / "input", OUTPUTS=root / "out")
            env["OUTPUTS"].mkdir(exist_ok=True)
            save(root / "annotations/val.json", [])
            exec(code[2], env)
            first = env["OUT_ROOT"]
            self.assertEqual(env["PREV"], [])
            exec(code[2], env)
            self.assertNotEqual(first, env["OUT_ROOT"])
            env.update(RESUME=True, CHECKPOINT=None)
            with self.assertRaises(FileNotFoundError):
                exec(code[2], env)
            ckpt = first / "circo_smoke_all_checkpoint_latest.zip"
            _, digest, _ = config.resolve_config(policy_name="all")
            with zipfile.ZipFile(ckpt, "w") as z:
                z.writestr("manifest.json", json.dumps(dict(
                    dataset="circo", split="smoke", policy="all", config_hash=digest,
                    run_id="previous", updated_at="2026-12-26T00:00:00Z")))
            exec(code[2], env)
            self.assertEqual(env["PREV"], ["--prev-checkpoint-zip", ckpt])
            self.assertIn("previous", env["COMMON"])
            self.assertFalse(env["DO_TEST"])
            env["run_v7"] = mock.Mock()
            exec(code[3], env)
            exec(code[4], env)
            calls = env["run_v7"].call_args_list
            self.assertEqual([c.args[0] for c in calls], ["live", "autotest"])
            self.assertIn(ckpt, calls[0].args)
            self.assertNotIn("--run-test", calls[1].args)
            self.assertIn("--test-policy", calls[1].args)

            # Auto-dispatch checks by DATASET with MODE in ('smoke', 'full') only
            env_auto = dict(env, RESUME=False, CHECKPOINT=None)
            save(root / "captions/cap.rc2.val.json", [])
            save(root / "captions/cap.rc2.test1.json", [])
            save(root / "captions/cap.dress.val.json", [])
            # CIRCO full + RUN_TEST=True -> do_test=True
            _, c_circo, _, _, do_t, eff_p, eff_tp = env_auto["prepare_run"](
                False, "circo", "full", True, "all", "m2_margin", root, None
            )
            self.assertTrue(do_t)
            self.assertEqual(eff_p, "all")
            self.assertEqual(eff_tp, "m2_margin")
            self.assertIn("full", c_circo)
            # CIRR full + RUN_TEST=True -> Val then test1
            _, c_cirr, _, _, do_t, eff_p, eff_tp = env_auto["prepare_run"](
                False, "cirr", "full", True, "all", "m1_m2", root, None
            )
            self.assertTrue(do_t)
            self.assertEqual(eff_p, "all")
            self.assertEqual(eff_tp, "m1_m2")
            self.assertIn("full", c_cirr)
            # CIRR full + RUN_TEST='only' -> test1 standalone with locked TEST_POLICY
            _, c_t1, _, _, do_t, eff_p, eff_tp = env_auto["prepare_run"](
                False, "cirr", "full", "only", "all", "m2_margin", root, None
            )
            self.assertFalse(do_t)
            self.assertEqual(eff_p, "m2_margin")
            self.assertIn("test1", c_t1)
            # FashionIQ + RUN_TEST=True -> no hidden test split
            _, _, _, _, do_t, _, _ = env_auto["prepare_run"](
                False, "fashioniq", "full", True, "all", "m2_margin", root, None
            )
            self.assertFalse(do_t)
            # Invalid MODE rejected
            with self.assertRaises(ValueError):
                env_auto["prepare_run"](False, "circo", "full_test", False, "all", "m2_margin", root, None)
            with self.assertRaises(ValueError):
                env_auto["prepare_run"](False, "circo", "full", "only", "all", "m2_margin", root, None)

            env.update(POLICY="m1_m2", CHECKPOINT=ckpt, RESUME=True)
            with self.assertRaises(FileNotFoundError):
                exec(code[2], env)

    def test_policy_all_single_gpu_pass_evaluates_all_10_policies(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            val_ds, test_ds, gids, vecs = _make_synthetic_circo(root / "data", n_val=3, n_test=2, n_gallery=90)
            out_root = root / "out"
            mock_vlm = _MockVLM()

            live = runner.run_live_pipeline(
                "circo",
                "smoke",
                root / "data",
                out_root,
                policy="all",
                run_id="all10",
                ds_override=val_ds,
                vlm_override=mock_vlm,
                encode_texts_override=_fake_encode,
                gallery_override=(gids, vecs),
            )
            self.assertEqual(live["status"], "complete")
            val_dir = Path(live["run_dir"])
            self.assertTrue((val_dir / "lever2_expansion_logits_k50.jsonl").is_file())
            self.assertTrue((val_dir / "lever2_expansion_logits.jsonl").is_file())

            # Unlabeled Test splits must reject policy='all'
            with self.assertRaisesRegex(ValueError, "policy='all'"):
                runner.run_live_pipeline(
                    "circo", "smoke", root / "data", out_root, policy="all", run_id="bad", is_circo_test=True, ds_override=test_ds
                )

            auto = runner.run_autotest(
                "circo",
                "smoke",
                root / "data",
                out_root,
                policy="all",
                run_id="all10",
                run_test=True,
                test_policy="m2_margin",
                strict_export=False,
                ds_override=val_ds,
                test_ds_override=test_ds,
                vlm_override=mock_vlm,
                encode_texts_override=_fake_encode,
                gallery_override=(gids, vecs),
            )
            self.assertEqual(auto["status"], "complete")
            self.assertEqual(len(auto["metrics_rows"]), 10)
            methods = {r["method"] for r in auto["metrics_rows"]}
            self.assertEqual(methods, set(config.POLICY_NAMES))
            self.assertEqual(auto["circo_test"]["policy"], "m2_margin")
            self.assertEqual(auto["circo_test"]["query_count"], 2)

            # Verify budget.csv records real live_gpu collection pass + 10 replay policy rows
            import csv

            with (val_dir / "budget.csv").open(encoding="utf-8") as f:
                b_rows = list(csv.DictReader(f))
            b_methods = {r["method"] for r in b_rows}
            self.assertIn("all_live_gpu_pass", b_methods)
            self.assertEqual(len(b_rows), 11)
            gpu_row = next(r for r in b_rows if r["method"] == "all_live_gpu_pass")
            self.assertEqual(gpu_row["execution_mode"], "live_gpu")
            with (val_dir / "paired_ci.csv").open(encoding="utf-8") as f:
                ci_rows = list(csv.DictReader(f))
            self.assertEqual(len(ci_rows), 9)


class ReviewFixRegressionTests(unittest.TestCase):
    def test_cirr_full_ranking_preserves_all_300_candidates_and_subset_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gids = [f"cirr-{i:03d}" for i in range(300)]
            gallery = _make_image_gallery(root / "imgs", gids)
            rng = np.random.default_rng(123)
            vecs = _unit_mat(rng.standard_normal((300, 8)))

            ref = gids[0]
            # Place 3 of 5 non-reference group members at the tail (outside Top-200)
            queries = [{"id": "42", "reference": ref, "instruction": "change color", "group": "cirr"}]
            members_init = [ref, gids[1], gids[2], gids[250], gids[260], gids[270]]
            test_ds = InferenceDataset(
                "cirr", "test1", queries, gallery, {"cirr": sorted(gallery)}, {"42": members_init}
            )
            out_root = root / "out"
            live = runner.run_live_pipeline(
                "cirr",
                "test1",
                root,
                out_root,
                policy="v61_k80",
                run_id="t1",
                ds_override=test_ds,
                vlm_override=_MockVLM(),
                encode_texts_override=_fake_encode,
                gallery_override=(sorted(gallery), vecs),
            )
            self.assertEqual(live["status"], "complete")
            run_dir = Path(live["run_dir"])
            s2_npz = run_dir / "stage2_pools.npz"
            pools, _ = cache.load_stage2_pools_npz(s2_npz)
            full_orders = cache.load_stage2_full_orders_npz(s2_npz)
            self.assertEqual(len(pools["42"]), 200)
            self.assertEqual(len(full_orders["42"]), 299)
            self.assertNotIn(ref, full_orders["42"])

            # Verify autotest reconstructs all 299 candidates (so all 5 non-ref subset members survive)
            pq_map = cache.load_jsonl_by_id(run_dir / "per_query.jsonl")
            reconstructed = runner._reconstruct_rankings(
                pq_map, pools, full_orders=full_orders, dataset_name="cirr"
            )
            self.assertEqual(len(reconstructed["42"]), 299)
            self.assertEqual(len(set(reconstructed["42"])), 299)
            self.assertNotIn(ref, reconstructed["42"])

            auto = runner.run_autotest(
                "cirr",
                "test1",
                root,
                out_root,
                policy="v61_k80",
                run_id="t1",
                strict_export=False,
                ds_override=test_ds,
                vlm_override=_MockVLM(),
                encode_texts_override=_fake_encode,
                gallery_override=(sorted(gallery), vecs),
            )
            self.assertEqual(auto["status"], "complete")
            self.assertIsNotNone(auto["cirr_test1"])
            self.assertFalse((run_dir / "metrics.csv").exists())
            recall_p = Path(auto["cirr_test1"]["exported"]["recall"])
            subset_p = Path(auto["cirr_test1"]["exported"]["recall_subset"])
            self.assertTrue(recall_p.is_file() and subset_p.is_file())
            subset_data = json.loads(subset_p.read_text(encoding="utf-8"))
            self.assertEqual(len(subset_data["42"]), 3)
            # Budget reports live_gpu actual calls (> 0)
            budget_text = (run_dir / "budget.csv").read_text(encoding="utf-8")
            self.assertIn("live_gpu", budget_text)

    def test_cirr_test1_mode_rejected_for_non_cirr_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "test1"):
                runner.run_live_pipeline("circo", "test1", tmp, tmp)
            with self.assertRaisesRegex(ValueError, "test1"):
                runner.run_autotest("fashioniq", "test1", tmp, tmp)

    def test_replay_from_nested_zip_10_policies_and_budget_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Build minimal synthetic CIRCO Val dataset (2 queries, 90 gallery images)
            data_dir = root / "circo_data"
            ann_dir = data_dir / "annotations"
            img_dir = data_dir / "unlabeled2017"
            ann_dir.mkdir(parents=True)
            img_dir.mkdir(parents=True)
            coco_imgs = []
            for i in range(90):
                fname = f"{i:012d}.jpg"
                Image.new("RGB", (16, 16), (i, 0, 0)).save(img_dir / fname)
                coco_imgs.append({"id": i, "file_name": fname})
            save(ann_dir / "image_info_unlabeled2017.json", {"images": coco_imgs})
            val_rows = [
                {
                    "id": 0,
                    "reference_img_id": 0,
                    "target_img_id": 2,
                    "gt_img_ids": [2, 3],
                    "relative_caption": "make it red",
                },
                {
                    "id": 1,
                    "reference_img_id": 1,
                    "target_img_id": 4,
                    "gt_img_ids": [4, 5],
                    "relative_caption": "make it blue",
                },
            ]
            save(ann_dir / "val.json", val_rows)

            cdir = root / "cache_v61"
            cdir.mkdir()
            p0 = [str(i) for i in range(1, 86)]
            p1 = [str(i) for i in range(2, 87)]
            np.savez_compressed(
                cdir / "stage2_pools.npz",
                qids=np.asarray(["0", "1"]),
                ids_0=np.asarray(p0),
                sr_0=np.linspace(1.0, 0.1, len(p0), dtype=np.float32),
                ids_1=np.asarray(p1),
                sr_1=np.linspace(1.0, 0.1, len(p1), dtype=np.float32),
            )
            s3_0 = {str(i): (2.5 if i <= 7 else -0.5) for i in range(1, 81)}
            s3_1 = {str(i): (0.8 if i <= 6 else -0.8) for i in range(2, 82)}
            (cdir / "stage3_global_logits.jsonl").write_text(
                json.dumps({"id": "0", "logits": s3_0}) + "\n" + json.dumps({"id": "1", "logits": s3_1}) + "\n",
                encoding="utf-8",
            )
            l2_0 = {"id": "0", "anchors": ["2"], "logits": {"88": 2.6, "89": -1.0}}
            l2_1 = {"id": "1", "anchors": ["3"], "logits": {"87": 1.9, "88": 0.2}}
            (cdir / "lever2_expansion_logits_k50.jsonl").write_text(
                json.dumps(l2_0) + "\n" + json.dumps(l2_1) + "\n", encoding="utf-8"
            )
            (cdir / "lever2_expansion_logits.jsonl").write_text(
                json.dumps(l2_0) + "\n" + json.dumps(l2_1) + "\n", encoding="utf-8"
            )

            # Pack cache_v61 inside a nested directory inside a ZIP archive.
            cache_zip = root / "old_v61_cache.zip"
            with zipfile.ZipFile(cache_zip, "w") as zf:
                for p in sorted(cdir.iterdir()):
                    zf.write(p, arcname=f"nested/cache_v61/{p.name}")
            zip_bytes_before = cache_zip.read_bytes()

            rep_dir = runner.run_replay(
                cdir, data_dir, root / "out_dir", strict_cache=False, verify_v61_anchor=False, bootstrap=20
            )
            rep_zip = runner.run_replay(
                cache_zip, data_dir, root / "out_zip", strict_cache=False, verify_v61_anchor=False, bootstrap=20
            )
            self.assertEqual(cache_zip.read_bytes(), zip_bytes_before)
            self.assertEqual(rep_dir["metrics_rows"], rep_zip["metrics_rows"])

            methods = {r["method"] for r in rep_zip["metrics_rows"]}
            self.assertEqual(len(methods), 10)
            self.assertIn("m1_m3", methods)
            self.assertIn("m2_m3", methods)

            # Verify replay budget accounting reports 0 actual VLM calls and full cache hits!
            for brow in rep_zip["budget_rows"]:
                self.assertEqual(brow["execution_mode"], "replay_cpu")
                self.assertEqual(brow["total_actual_vlm_calls"], 0)
                self.assertEqual(brow["total_cache_hits"], brow["total_logical_verifs"])
                self.assertGreater(brow["total_logical_verifs"], 0)
                self.assertEqual(brow["gpu_time_s"], 0.0)

            # Verify compare_live_vs_replay helper on matching records.
            pq_zip = Path(rep_zip["run_dir"]) / "per_query.jsonl"
            pq_live = root / "mock_live_pq.jsonl"
            rows = []
            for line in pq_zip.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                if rec["policy"] == "m1_m2":
                    rec["rank_after"] = rec["top5_after"]
                    rows.append(json.dumps(rec))
            pq_live.write_text("\n".join(rows) + "\n", encoding="utf-8")
            cmp_res = evaluate.compare_live_vs_replay(pq_live, pq_zip, policy_name="m1_m2", top_n=5)
            self.assertEqual(cmp_res["compared"], 2)
            self.assertEqual(cmp_res["k_used_match"], 2)
            self.assertEqual(cmp_res["rank_match"], 2)
            self.assertIsNone(cmp_res["first_mismatch"])


if __name__ == "__main__":
    unittest.main()
