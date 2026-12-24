"""Tests T01–T13 for tools/resume_audit.py, tools/resume_manager.py, and the resume notebook."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

from tools.resume_audit import (
    audit_run,
    discover_runs,
    format_audit_table,
    normalized_posix_lf_digest,
    write_audit_artifacts,
)
from tools.resume_manager import (
    build_resume_context,
    run_resume,
    stage_checkpoint,
    verify_compatibility,
)
from zscir import cost
from zscir import proposal_pipeline as pipeline
from zscir.common import PROJECT, digest, file_hash, read, save, source_versions


def _make_demo_config(tmp: Path, shard_size: int = 1) -> Path:
    cfg_dir = tmp / "config"
    shutil.copytree(PROJECT / "config", cfg_dir)
    default = read(cfg_dir / "default.json")
    default["shard_size"] = shard_size
    save(cfg_dir / "default.json", default)
    return cfg_dir


class ResumeManagerTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.cfg_dir = _make_demo_config(self.root, shard_size=1)

    def _run_full_demo(self, out_dir: Path):
        ctx = pipeline.setup_run(output_dir=out_dir, config_dir=self.cfg_dir, bootstrap=50, random_seeds=2)
        pipeline.lock_data(ctx)
        pipeline.build_evidence(ctx)
        pipeline.run_methods(ctx)
        pipeline.evaluate(ctx)
        pipeline.verify_export(ctx)
        return ctx

    def test_t01_complete_checkpoint_skips_inference(self):
        out = self.root / "runs"
        ctx = self._run_full_demo(out)
        audit = audit_run(ctx.root)
        self.assertTrue(audit["compatible"])
        self.assertEqual(audit["stages"]["evidence"]["complete"], 3)
        self.assertEqual(audit["stages"]["replay"]["complete"], 3)
        self.assertEqual(audit["stages"]["evaluation"]["complete"], 1)
        self.assertEqual(audit["stages"]["report"]["complete"], 1)
        self.assertIn("evidence", format_audit_table(audit))
        status_p, csv_p = write_audit_artifacts(audit, self.root / "audit_out")
        self.assertTrue(status_p.is_file() and csv_p.is_file())

        rctx = build_resume_context(
            ctx.root, None, out, config_dir=self.cfg_dir, measure_live=False
        )
        with (
            patch.object(pipeline, "_run_evidence_shard", side_effect=AssertionError("should skip")),
            patch.object(pipeline, "_run_replay_shard", side_effect=AssertionError("should skip")),
        ):
            res = run_resume(rctx, run_mode="auto", measure_live=False, export_dir=self.root / "exp")
        self.assertFalse(res["stopped_for_time"])
        self.assertTrue(res["pre_live_exported"])
        self.assertTrue((self.root / "exp/partial_metrics.csv").is_file())

    def test_t02_missing_evidence_shard_recomputes_only_dependent(self):
        out = self.root / "runs"
        ctx = self._run_full_demo(out)
        shutil.rmtree(ctx.root / "shards/0001")
        shutil.rmtree(ctx.root / "replay/0001")
        audit = audit_run(ctx.root)
        self.assertEqual(audit["stages"]["evidence"]["pending"], 1)
        self.assertEqual(audit["stages"]["replay"]["pending"], 1)
        self.assertEqual(audit["next_stage"], "evidence")

        orig_ev = pipeline._run_evidence_shard
        orig_rp = pipeline._run_replay_shard
        rctx = build_resume_context(ctx.root, None, out, config_dir=self.cfg_dir, measure_live=False)
        with (
            patch.object(pipeline, "_run_evidence_shard", wraps=orig_ev) as m_ev,
            patch.object(pipeline, "_run_replay_shard", wraps=orig_rp) as m_rp,
        ):
            run_resume(rctx, run_mode="auto", measure_live=False)
        self.assertEqual(m_ev.call_count, 1)
        self.assertEqual(m_rp.call_count, 1)

    def test_t03_missing_replay_shard_recomputes_only_missing(self):
        out = self.root / "runs"
        ctx = self._run_full_demo(out)
        shutil.rmtree(ctx.root / "replay/0002")
        audit = audit_run(ctx.root)
        self.assertEqual(audit["stages"]["evidence"]["complete"], 3)
        self.assertEqual(audit["stages"]["replay"]["pending"], 1)
        self.assertEqual(audit["next_stage"], "replay")

        orig_rp = pipeline._run_replay_shard
        rctx = build_resume_context(ctx.root, None, out, config_dir=self.cfg_dir, measure_live=False)
        with (
            patch.object(pipeline, "_run_evidence_shard", side_effect=AssertionError("should skip")),
            patch.object(pipeline, "_run_replay_shard", wraps=orig_rp) as m_rp,
        ):
            run_resume(rctx, run_mode="auto", measure_live=False)
        self.assertEqual(m_rp.call_count, 1)

    def test_t04_corrupted_rankings_detected_and_recovered(self):
        out = self.root / "runs"
        ctx = self._run_full_demo(out)
        (ctx.root / "replay/0000/rankings.npz").write_bytes(b"corrupted")
        audit = audit_run(ctx.root)
        self.assertEqual(audit["stages"]["replay"]["corrupted"], 1)
        self.assertEqual(audit["next_stage"], "replay")

        rctx = build_resume_context(ctx.root, None, out, config_dir=self.cfg_dir, measure_live=False)
        res = run_resume(rctx, run_mode="auto", measure_live=False)
        self.assertEqual(res["audit"]["stages"]["replay"]["corrupted"], 0)
        self.assertEqual(res["audit"]["stages"]["replay"]["complete"], 3)

    def test_t05_t06_t07_incompatibility_checks(self):
        out = self.root / "runs"
        ctx = self._run_full_demo(out)
        # T05: source hash mismatch
        with self.assertRaises(RuntimeError) as cm:
            verify_compatibility(ctx.root, expected_code="0" * 64)
        self.assertIn("code_mismatch", str(cm.exception))
        # T06: prompt mismatch
        bad_prompts = dict(read(self.cfg_dir / "prompts.json"), initial="modified")
        with self.assertRaises(RuntimeError) as cm:
            verify_compatibility(ctx.root, expected_prompts=bad_prompts)
        self.assertIn("prompts_mismatch", str(cm.exception))
        # T07: dataset gallery fingerprint mismatch
        with self.assertRaises(RuntimeError) as cm:
            verify_compatibility(ctx.root, expected_gallery_hash="f" * 64)
        self.assertIn("gallery_hash_mismatch", str(cm.exception))

    def test_t08_time_limit_during_replay_preserves_completed_shards(self):
        out = self.root / "runs"
        ctx = pipeline.setup_run(output_dir=out, config_dir=self.cfg_dir, bootstrap=50, random_seeds=2)
        pipeline.lock_data(ctx)
        pipeline.build_evidence(ctx)
        orig_replay = pipeline._replay_batch

        def stop_on_second(c, b, src, dest, skips):
            if dest.name == "0001":
                raise pipeline.SessionTimeLimit("simulated limit")
            return orig_replay(c, b, src, dest, skips)

        rctx = build_resume_context(ctx.root, None, out, config_dir=self.cfg_dir, measure_live=False)
        with patch.object(pipeline, "_replay_batch", stop_on_second):
            res = run_resume(rctx, run_mode="auto", measure_live=False)
        self.assertTrue(res["stopped_for_time"])
        self.assertFalse(res["pre_live_exported"])
        self.assertEqual(res["audit"]["stages"]["replay"]["complete"], 1)
        self.assertEqual(res["audit"]["stages"]["replay"]["pending"], 2)

    def test_t09_time_limit_during_live_preserves_pre_live_metrics(self):
        out = self.root / "runs"
        ctx = pipeline.setup_run(output_dir=out, config_dir=self.cfg_dir, bootstrap=50, random_seeds=2)
        pipeline.lock_data(ctx)
        pipeline.build_evidence(ctx)
        pipeline.run_methods(ctx)

        rctx = build_resume_context(ctx.root, None, out, config_dir=self.cfg_dir, measure_live=True)
        with patch.object(cost, "measure", side_effect=pipeline.SessionTimeLimit("live timeout")):
            res = run_resume(rctx, run_mode="auto", measure_live=True, export_dir=self.root / "exp9")
        self.assertTrue(res["stopped_for_time"])
        self.assertTrue(res["pre_live_exported"])
        self.assertFalse(res["live_completed"])
        self.assertTrue((ctx.root / "report/tables/table_main.csv").is_file())
        self.assertTrue((self.root / "exp9/partial_metrics.csv").is_file())
        self.assertTrue((ctx.root / "replay/scored.jsonl").is_file())

    def test_t10_t11_three_session_resume_matches_uninterrupted(self):
        clean_out = self.root / "clean"
        clean_ctx = self._run_full_demo(clean_out)

        res_out = self.root / "resumed"
        ctx = pipeline.setup_run(output_dir=res_out, config_dir=self.cfg_dir, bootstrap=50, random_seeds=2)
        pipeline.lock_data(ctx)
        pipeline.build_evidence(ctx)
        orig_replay = pipeline._replay_batch

        for stop_shard in ("0001", "0002"):
            def stopper(c, b, src, dest, skips, target=stop_shard):
                if dest.name == target:
                    raise pipeline.SessionTimeLimit(f"stop at {target}")
                return orig_replay(c, b, src, dest, skips)

            rctx = build_resume_context(ctx.root, None, res_out, config_dir=self.cfg_dir, measure_live=False)
            with patch.object(pipeline, "_replay_batch", stopper):
                res = run_resume(rctx, run_mode="auto", measure_live=False)
            self.assertTrue(res["stopped_for_time"])

        # Third session completes
        rctx = build_resume_context(ctx.root, None, res_out, config_dir=self.cfg_dir, measure_live=False)
        res = run_resume(rctx, run_mode="auto", measure_live=False)
        self.assertFalse(res["stopped_for_time"])
        self.assertEqual(res["audit"]["stages"]["replay"]["complete"], 3)
        self.assertEqual(
            file_hash(ctx.root / "replay/predictions.csv"),
            file_hash(clean_ctx.root / "replay/predictions.csv"),
        )
        self.assertEqual(
            file_hash(ctx.root / "replay/scored.jsonl"),
            file_hash(clean_ctx.root / "replay/scored.jsonl"),
        )

    def test_t12_rejects_log_only_and_results_only_zips(self):
        log_zip = self.root / "fashioniq_full_log.zip"
        with zipfile.ZipFile(log_zip, "w") as z:
            z.writestr("console.log", "hello")
            z.writestr("session.json", "{}")
        with self.assertRaises(ValueError) as cm:
            stage_checkpoint(log_zip, self.root / "work")
        self.assertIn("log_only_not_resumable", str(cm.exception))

        out = self.root / "runs"
        ctx = self._run_full_demo(out)
        with self.assertRaises(ValueError) as cm:
            stage_checkpoint(ctx.root / "results.zip", self.root / "work")
        self.assertIn("results_only_not_resumable", str(cm.exception))

        found = discover_runs([self.root])
        kinds = {item["kind"] for item in found}
        self.assertIn("resumable_dir", kinds)
        self.assertIn("log_only_not_resumable", kinds)
        self.assertIn("results_only_not_resumable", kinds)

    def test_t13_stage_from_input_dir_and_checkpoint_zip(self):
        out = self.root / "source_runs"
        ctx = self._run_full_demo(out)
        # Stage directory into a new writable directory
        work_a = self.root / "work_a"
        staged_dir = stage_checkpoint(ctx.root, work_a)
        self.assertEqual(staged_dir.parent, work_a.resolve())
        self.assertEqual(audit_run(staged_dir)["stages"]["replay"]["complete"], 3)

        # Pack full checkpoint ZIP and stage from ZIP
        ckpt_zip = self.root / "full_ckpt.zip"
        with zipfile.ZipFile(ckpt_zip, "w", zipfile.ZIP_DEFLATED) as z:
            for p in ctx.root.rglob("*"):
                if p.is_file():
                    z.write(p, f"{ctx.root.name}/{p.relative_to(ctx.root).as_posix()}")
        work_b = self.root / "work_b"
        staged_zip = stage_checkpoint(ckpt_zip, work_b)
        self.assertEqual(staged_zip.name, ctx.root.name)
        self.assertTrue(audit_run(staged_zip)["compatible"])

    def test_resume_notebook_compiles_and_v31_frozen_hash_unchanged(self):
        nb_path = PROJECT / "notebook/ZSCIR_Resume_Kaggle_Colab.ipynb"
        book = json.loads(nb_path.read_text(encoding="utf-8"))
        for cell in book["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), str(nb_path), "exec")
        # Invariant only enforced while repo is still at v3.1-resume (before v3.2 edits).
        default_version = read(PROJECT / "config/default.json")["version"]
        if default_version == "zscir-v3.1-qwen7b":
            self.assertEqual(normalized_posix_lf_digest()[:12], "ec90f80545ce")

    def test_mismatched_run_hash_refused(self):
        out = self.root / "runs"
        ctx = self._run_full_demo(out)
        fake_name = out / "zscir-v3.1-qwen7b-cirr-demo-000000000000"
        shutil.copytree(ctx.root, fake_name)
        with self.assertRaises(RuntimeError) as cm:
            build_resume_context(fake_name, None, out, config_dir=self.cfg_dir, measure_live=False)
        self.assertIn("Run hash mismatch", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
