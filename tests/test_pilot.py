"""Exercise the real stage locks using temporary, synthetic inputs and mocked CUDA."""

import tempfile
import unittest
from unittest.mock import Mock, patch

from zscir import demo
from zscir import proposal_pipeline as pipeline
from zscir.common import read, save


class Pilot(unittest.TestCase):
    def test_dev_thresholds_pilot_screen_and_locked_validation(self):
        def synthetic(dataset, root, mode, seed):
            ds = demo.dataset()
            ds.split = "train"
            # Two disjoint references, 40/120 unique synthetic query IDs.
            index, count = (1, 40) if mode == "dev" else (0, 120)
            ds.queries = [dict(ds.queries[index], id=f"{mode}-{j}") for j in range(count)]
            ds.labels = {q["id"]: ds.labels[str(index + 1)] for q in ds.queries}
            return ds

        model = demo.DemoModels()
        model.load = Mock()
        torch = Mock()
        torch.cuda.get_device_name.return_value = "mock"

        def run(path, mode, **args):
            ctx = pipeline.setup_run(mode, output_dir=path, data_dir=path, **args)
            pipeline.lock_data(ctx)
            pipeline.build_evidence(ctx)
            pipeline.run_methods(ctx)
            pipeline.evaluate(ctx)
            pipeline.verify_export(ctx)
            return ctx

        with (
            tempfile.TemporaryDirectory() as out,
            patch.dict("sys.modules", {"torch": torch}),
            patch.object(pipeline.data, "load_dataset", synthetic),
            patch.object(pipeline.data, "validate_images", return_value="test"),
            patch.object(pipeline.Context, "image", staticmethod(demo.picture)),
            patch.object(pipeline, "Models", return_value=model),
        ):
            dev = run(out, "dev")
            pilot = run(out, "pilot", dev_run=dev.root)
            decision = read(pilot.root / "pilot_decision.json")
            self.assertTrue(decision["continue"])
            self.assertEqual(decision["h2_status"], "pending")
            self.assertEqual(pilot.cfg["thresholds"], dev.cfg["thresholds"])
            full = pipeline.setup_run("full", output_dir=out, data_dir=out, pilot_run=pilot.root)
            self.assertEqual(full.cfg["thresholds"], dev.cfg["thresholds"])
            save(pilot.root / "pilot_decision.json", {"continue": True})
            with self.assertRaises(ValueError):
                pipeline.setup_run("full", output_dir=out, data_dir=out, pilot_run=pilot.root)
