import tempfile
import unittest
import zipfile
from unittest.mock import patch

from zscir import proposal_pipeline as p
from zscir.common import lines, read


class Project(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.ctx = p.setup_run(output_dir=temp.name, bootstrap=80)
        p.lock_data(self.ctx)
        p.build_evidence(self.ctx)

    def test_demo(self):
        ctx = self.ctx
        self.assertEqual(p.run_methods(ctx), 150)
        self.assertFalse((ctx.root / "replay/scored.jsonl").exists())
        p.evaluate(ctx)
        report = p.verify_export(ctx)
        self.assertEqual(report["H1"], "not_tested")
        self.assertEqual(report["H3"], "not_tested")
        rows = list(lines(ctx.root / "replay/scored.jsonl"))
        self.assertEqual([r["top"] for r in rows if r["method"] == "P"], ["M2", "F", "A"])
        self.assertEqual([r["top"] for r in rows if r["method"] == "B4"], ["A", "F", "A"])
        self.assertEqual(sum(1 for r in rows if r["method"] == "B3"), 30)
        self.assertFalse(any(r["error"] for r in rows))
        cpu = p.setup_run(mode="posthoc", run_dir=ctx.root)
        self.assertIsNone(cpu.model)
        p.posthoc(cpu)
        with zipfile.ZipFile(ctx.root / "results.zip") as z:
            self.assertIsNone(z.testzip())
            self.assertIn("posthoc/gate.csv", z.namelist())
            self.assertFalse(any(n.startswith("human/") or n.endswith(".npy") for n in z.namelist()))
        self.assertTrue(read(ctx.root / "report/checks.json")["complete"])

    def test_live_does_not_consume_replay(self):
        ctx = self.ctx
        for m in ctx.cfg["methods"]:
            ctx.model.reset_stats()
            session = ctx.session(ctx.data.queries[0])
            result = session.run(m, 17, live=True)
            self.assertEqual(result["calls"], ctx.model.stats["calls"], m)
            self.assertEqual(result["images"], ctx.model.stats["images"], m)
        ctx.cfg["thresholds"] = [0, 0, 0]
        ctx.model.reset_stats()
        result = ctx.session(ctx.data.queries[0]).run("P-gate", 17, live=True)
        self.assertTrue(result["skip"])
        self.assertEqual(ctx.model.stats["calls"], 1)

    def test_fallback_keeps_query(self):
        ctx = self.ctx
        with patch.object(ctx.model, "generate", return_value="not JSON"):
            result = ctx.session(ctx.data.queries[0]).run("P", 17, live=True)
        self.assertEqual(result["error"], "initial")
        self.assertEqual(result["calls"], 1)
        self.assertEqual(len(result["ranking"]), 4)

    def test_protocol_gates(self):
        for mode in ("pilot", "full"):
            self.assertRaises(ValueError, p.setup_run, mode=mode)
        self.assertRaises(ValueError, p.setup_run, mode="demo", measure_live=True)
