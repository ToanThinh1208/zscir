"""Regression tests for V7 worker boundaries without CUDA or model downloads."""
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from zscir.common import read, save
from zscir.vare_v7 import cache, retrieval, runner


class RuntimeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_reused_index_is_aligned_persisted_and_packaged_for_workers(self):
        old = self.root / "old"
        save(old / "gallery_ids.json", ["b", "a"])
        np.save(old / "embeddings.npy", np.eye(2, dtype=np.float32))
        local = self.root / "run/index"
        ds = SimpleNamespace(name="circo", gallery={"a": None, "b": None})
        ids, vecs, _ = retrieval.resolve_or_build_v7_index(
            ds, self.root, local, {}, prev_index_dirs=[old], zip_dir=self.root,
        )
        self.assertEqual(read(local / "gallery_ids.json"), ["a", "b"])
        np.testing.assert_array_equal(np.load(local / "embeddings.npy"), np.eye(2)[::-1])
        np.testing.assert_array_equal(vecs, np.eye(2)[::-1])
        self.assertEqual(read(old / "gallery_ids.json"), ["b", "a"])
        with zipfile.ZipFile(self.root / "circo_clip_index.zip") as arch:
            self.assertEqual(json.loads(arch.read("gallery_ids.json")), ids)
            self.assertIsNone(arch.testzip())

    def test_parent_snapshots_two_live_shards_and_recovers_completed_lines(self):
        run = self.root / "run"
        shards = run / ".shards"
        procs = []
        for rank in range(2):
            p = shards / f"per_query_rank{rank}.jsonl"
            cache.append_jsonl_atomic_line(p, {"id": str(rank)})
            with p.open("ab") as f:
                f.write(b'{"id":"unfinished')
            proc = Mock()
            proc.poll.side_effect = [None, None, 0]
            procs.append((rank, proc))
        zipper = cache.CheckpointZipper(self.root / "zips")
        callback = Mock(side_effect=lambda: zipper.pack_checkpoint_zip(run, "latest.zip"))
        with patch.object(runner, "sleep"):
            runner._monitor_workers(procs, "stage3_policy", shards, {"zip_every_queries": 2}, callback)
        callback.assert_called_once()
        dest = self.root / "restored"
        cache.restore_from_checkpoint_zip(zipper.zip_dir / "latest.zip", dest)
        for path in (dest / ".shards").glob("*.jsonl"):
            self.assertNotIn(b"unfinished", path.read_bytes())
        recovered = cache.merge_stage_shards(dest / "per_query.jsonl", dest / ".shards", "per_query")
        self.assertEqual(set(recovered), {"0", "1"})

    def test_stage1_time_threshold_without_query_threshold(self):
        proc = Mock()
        proc.poll.side_effect = [None, 0]
        callback = Mock()
        with patch.object(runner, "monotonic", side_effect=[0, 60, 61]), patch.object(runner, "sleep"):
            runner._monitor_workers([(0, proc)], "stage1_hypotheses", self.root,
                                    {"zip_every_minutes": 1}, callback)
        callback.assert_called_once()

    def test_budget_never_substitutes_wall_time_for_cuda(self):
        rows = [{"elapsed_s": 5.0, "gpu_time_s": 0.25}, {"elapsed_s": 3.0, "gpu_time_s": 0.5}]
        summary = runner._summarize_budget(rows, extra_wall_s=6)
        self.assertEqual(summary["gpu_time_s"], 0.75)
        self.assertEqual(summary["query_elapsed_sum_s"], 8)
        self.assertEqual(summary["wall_s"], 6)
        self.assertIsNone(runner._summarize_budget([{"elapsed_s": 5}])["gpu_time_s"])
        self.assertEqual(runner._summarize_budget(rows, is_replay=True)["gpu_time_s"], 0)

    def test_replay_uses_bundled_val_without_image_metadata(self):
        with patch.object(runner, "load_v61_cache", return_value={
            "val_rows": [{"id": 42, "reference_img_id": 7, "relative_caption": "red", "gt_img_ids": [8]}],
            "pools": {}, "stage3_map": {},
        }):
            with self.assertRaisesRegex(ValueError, "query IDs differ"):
                runner.run_replay("bundle.zip", None, self.root)

    def test_two_processes_publish_a_resumable_zip_before_exit(self):
        import subprocess
        import sys

        run = self.root / "live"
        shards = run / ".shards"
        shards.mkdir(parents=True)
        archive = self.root / "live.zip"
        # Both producers wait for the parent's intermediate ZIP, then append a final line.
        script = """
import json, pathlib, sys, time
path, archive = map(pathlib.Path, sys.argv[1:])
def append(n):
    with path.open('a') as f:
        print(json.dumps({'id': path.stem + str(n)}), file=f)
append(1)
deadline = time.monotonic() + 12
while not archive.exists():
    if time.monotonic() >= deadline:
        sys.exit(2)
    time.sleep(0.05)
append(2)
"""
        procs = []
        try:
            for rank in range(2):
                path = shards / f"per_query_rank{rank}.jsonl"
                proc = subprocess.Popen([sys.executable, "-c", script, str(path), str(archive)])
                procs.append((rank, proc))
            zipper = cache.CheckpointZipper(self.root)
            runner._monitor_workers(procs, "stage3_policy", shards, {"zip_every_queries": 2},
                                    lambda: zipper.pack_checkpoint_zip(run, archive.name))
            self.assertEqual([p.wait() for _, p in procs], [0, 0])
            dest = self.root / "resume"
            cache.restore_from_checkpoint_zip(archive, dest)
            recovered = cache.merge_stage_shards(dest / "per_query.jsonl", dest / ".shards", "per_query")
            self.assertEqual(set(recovered), {"per_query_rank01", "per_query_rank11"})
            self.assertEqual(len(cache.merge_stage_shards(run / "per_query.jsonl", shards, "per_query")), 4)
        finally:
            for _, proc in procs:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
