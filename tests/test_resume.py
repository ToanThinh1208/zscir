import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from zscir import proposal_pipeline as p
from zscir.common import PROJECT, file_hash, read, save


class Resume(unittest.TestCase):
    def test_partial_shard_changed_file_and_changed_protocol(self):
        with tempfile.TemporaryDirectory() as folder:
            config = Path(folder) / "config"
            shutil.copytree(PROJECT / "config", config)
            save(config / "default.json", dict(read(config / "default.json"), shard_size=1))

            def start(dest=folder):
                ctx = p.setup_run(output_dir=dest, config_dir=config)
                p.lock_data(ctx)
                p.build_evidence(ctx)
                return ctx

            ctx = start()
            fn = p._replay_batch

            def interrupt(c, b, source, dest, skips):
                fn(c, b, source, dest, skips)
                if dest.name == "0001":
                    raise KeyboardInterrupt

            with patch.object(p, "_replay_batch", interrupt):
                self.assertRaises(KeyboardInterrupt, p.run_methods, ctx)
            folder0 = ctx.root / "replay/0000"
            self.assertTrue((folder0 / "shard_done.json").exists())
            self.assertFalse((ctx.root / "replay/0001/shard_done.json").exists())
            self.assertRaises(ValueError, p.evaluate, ctx)
            self.assertFalse(read(ctx.root / "report/checks.json")["complete"])
            with patch.object(p, "_replay_batch", wraps=fn) as replay:
                ctx = start()
                p.run_methods(ctx)
                self.assertEqual(replay.call_count, 2)
            other = start(Path(folder) / "clean")
            p.run_methods(other)
            self.assertEqual(
                file_hash(ctx.root / "replay/predictions.csv"),
                file_hash(other.root / "replay/predictions.csv"),
            )
            (folder0 / "rankings.npz").write_bytes(b"corrupt")
            self.assertRaises(ValueError, p.evaluate, ctx)
            with patch.object(p, "_replay_batch", wraps=fn) as replay:
                p.run_methods(ctx)
                self.assertEqual(replay.call_count, 1)
            save(config / "default.json", dict(read(config / "default.json"), beta=0.8))
            updated = start()
            self.assertNotEqual(updated.root, ctx.root)
            self.assertEqual(updated.cfg["keys"]["index"], ctx.cfg["keys"]["index"])
            self.assertEqual(updated.cfg["keys"]["generation"], ctx.cfg["keys"]["generation"])
            save(config / "prompts.json", dict(read(config / "prompts.json"), initial="changed"))
            self.assertNotEqual(start().cfg["keys"]["generation"], ctx.cfg["keys"]["generation"])
