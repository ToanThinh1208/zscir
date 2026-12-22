import tempfile
import unittest
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import patch

from tools.dataset_workflow import COCO, COCO_ALT, fetch


class CocoFetch(unittest.TestCase):
    def test_https_resume_after_tls_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "val2017.zip"
            part = path.with_suffix(".zip.part")
            part.write_bytes(b"prefix")

            def run(cmd, **kwargs):
                self.assertIn("=https", cmd)
                self.assertIn("-C", cmd)
                self.assertNotIn("-k", cmd)
                if cmd[-1] == COCO + "zips/val2017.zip":
                    return CompletedProcess(cmd, 60, stderr="certificate error")
                self.assertEqual(cmd[-1], COCO_ALT + "zips/val2017.zip")
                part.write_bytes(part.read_bytes() + b"end")
                return CompletedProcess(cmd, 0)

            with patch("tools.dataset_workflow.subprocess.run", side_effect=run):
                fetch(COCO + "zips/val2017.zip", path)
                self.assertEqual(path.read_bytes(), b"prefixend")
                self.assertFalse(part.exists())

    def test_bad_index_is_not_published(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "index.zip"
            path.with_suffix(".zip.part").write_bytes(b"invalid")
            with patch("tools.dataset_workflow.subprocess.run", return_value=CompletedProcess([], 0)):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    fetch(COCO + "annotations/image_info_unlabeled2017.zip", path)
            self.assertFalse(path.exists())
