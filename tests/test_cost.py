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
