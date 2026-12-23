import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from zscir import cost
from zscir import proposal_pipeline as p


class Cost(unittest.TestCase):
    def test_direct_repeats_and_resume_with_mock_device(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = p.setup_run(output_dir=d)
            ctx.cfg["experiments"]["live"].update(warmup=2)
            ctx.cfg["methods"] = [
                "P",
                "P-stop",
                "P-all",
                "B0",
                "P-gate",
                "P-noFB",
                "R1",
                "R2",
                "R3",
                "R4",
            ]
            p.lock_data(ctx)
            p.build_evidence(ctx)
            p.run_methods(ctx)
            ctx.model.load = Mock()
            ctx.model.load_seconds = {"clip": 0.0, "vlm": 0.0}

            def reset():
                ctx.model.stats = dict(
                    calls=0,
                    images=0,
                    tokens_in=0,
                    tokens_out=0,
                    image_tokens=0,
                    text_tokens_in=0,
                    clip_batches=0,
                    batches=0,
                )

            ctx.model.reset_stats = reset
            torch = Mock()
            torch.cuda.get_device_name.return_value = "fake"
            torch.cuda.max_memory_allocated.return_value = 0
            with patch.dict(sys.modules, {"torch": torch}):
                cost.measure(ctx, {})
                torch.cuda.synchronize.reset_mock()
                cost.measure(ctx, {})
                torch.cuda.synchronize.assert_not_called()
                (ctx.root / "live/0-0-00000/times.jsonl").write_text("interrupted")
                cost.measure(ctx, {})
                self.assertEqual(torch.cuda.synchronize.call_count, 3 * 4 * 2)
            out = cost.summary(ctx.root, ctx.cfg, p._join(ctx))
            self.assertTrue(all(r["complete"] and r["n"] == 3 and r["repeats"] == 3 for r in out))

    def test_subsampled_stratified_live_measure_and_summary(self):
        from zscir import demo
        from zscir.common import read

        def make_model(ctx):
            ctx.model.load = Mock()
            ctx.model.load_seconds = {"clip": 0.0, "vlm": 0.0}

            def reset():
                ctx.model.stats = dict(
                    calls=0,
                    images=0,
                    tokens_in=0,
                    tokens_out=0,
                    image_tokens=0,
                    text_tokens_in=0,
                    clip_batches=0,
                    batches=0,
                )

            ctx.model.reset_stats = reset

        with tempfile.TemporaryDirectory() as d:
            ctx = p.setup_run(output_dir=d, live_max_queries=6, core_only=True)
            ctx.cfg["experiments"]["live"].update(warmup=2)
            ctx.cfg["methods"] = ["P", "P-all", "B0", "B4", "R1"]
            ds = demo.dataset()
            base_q = ds.queries
            base_l = ds.labels
            ds.queries = [
                dict(base_q[j % len(base_q)], id=f"{g}-{j}", group=g)
                for g in ("a", "b", "c")
                for j in range(3)
            ]
            ds.labels = {
                q["id"]: base_l[base_q[int(q["id"].split("-")[1]) % len(base_q)]["id"]]
                for q in ds.queries
            }
            ds.pools = {g: sorted(demo.NAMES[:4]) for g in ("a", "b", "c")}
            ctx.cfg["experiments"]["expected"]["demo"] = 9
            with patch.object(p.demo, "dataset", return_value=ds):
                p.lock_data(ctx)
            p.build_evidence(ctx)
            p.run_methods(ctx)
            make_model(ctx)
            torch = Mock()
            torch.cuda.get_device_name.return_value = "fake"
            torch.cuda.max_memory_allocated.return_value = 0
            with patch.dict(sys.modules, {"torch": torch}):
                cost.measure(ctx, {})
                res = read(ctx.root / "live/resources.json")
                self.assertEqual(len(res["live_queries"]), 6)
                groups = [qid.split("-")[0] for qid in res["live_queries"]]
                self.assertEqual({g: groups.count(g) for g in ("a", "b", "c")}, {"a": 2, "b": 2, "c": 2})
                torch.cuda.synchronize.reset_mock()
                cost.measure(ctx, {})
                torch.cuda.synchronize.assert_not_called()
            out = {r["method"]: r for r in cost.summary(ctx.root, ctx.cfg, p._join(ctx))}
            for m in ("P", "P-all", "B0", "B4"):
                self.assertEqual(out[m]["source"], "live")
                self.assertTrue(out[m]["complete"])
                self.assertEqual(out[m]["n"], 6)
            self.assertEqual(out["R1"]["source"], "logical")
            self.assertEqual(out["R1"]["n"], 9)
            self.assertEqual(read(ctx.root / "live/paired_seconds.json")["n"], 6)

    def test_deadline_stops_cleanly_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            ctx = p.setup_run(output_dir=d)
            ctx.cfg["experiments"]["live"].update(warmup=2)
            ctx.cfg["methods"] = ["P", "B0", "B4"]
            p.lock_data(ctx)
            ctx.deadline = 0.0
            with self.assertRaises(p.SessionTimeLimit):
                p.build_evidence(ctx)
            ctx.deadline = None
            p.build_evidence(ctx)
            p.run_methods(ctx)
            ctx.model.load = Mock()
            ctx.model.load_seconds = {"clip": 0.0, "vlm": 0.0}

            def reset():
                ctx.model.stats = dict(
                    calls=0,
                    images=0,
                    tokens_in=0,
                    tokens_out=0,
                    image_tokens=0,
                    text_tokens_in=0,
                    clip_batches=0,
                    batches=0,
                )

            ctx.model.reset_stats = reset
            torch = Mock()
            torch.cuda.get_device_name.return_value = "fake"
            torch.cuda.max_memory_allocated.return_value = 0
            ctx.deadline = 0.0
            with patch.dict(sys.modules, {"torch": torch}), self.assertRaises(p.SessionTimeLimit):
                cost.measure(ctx, {})
            ctx.deadline = None
            with patch.dict(sys.modules, {"torch": torch}):
                cost.measure(ctx, {})
            out = cost.summary(ctx.root, ctx.cfg, p._join(ctx))
            self.assertTrue(all(r["complete"] and r["n"] == 3 and r["repeats"] == 3 for r in out))
