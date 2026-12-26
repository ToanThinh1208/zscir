"""Compile checks for all kept notebooks and ZIP extraction safety tests."""

from __future__ import annotations

import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.dataset_workflow import unpack_zip
from zscir.common import PROJECT


class NotebookTest(unittest.TestCase):
    def test_compile(self):
        notebooks = sorted((PROJECT / "notebook").glob("*.ipynb"))
        self.assertTrue(notebooks, "Expected at least one notebook in notebook/")
        for path in notebooks:
            book = json.loads(path.read_text())
            for cell in book["cells"]:
                if cell["cell_type"] == "code":
                    compile("".join(cell["source"]), str(path), "exec")

    def test_selected_images_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with zipfile.ZipFile(root / "a.zip", "w") as f:
                f.writestr("nested/img.png", b"test")
                f.writestr("nested/skip.png", b"unused")
            unpack_zip(root / "a.zip", root, {"img.png": "dev/img.png"}.get)
            self.assertEqual((root / "dev/img.png").read_bytes(), b"test")
            self.assertEqual(len(list(root.rglob("*.png"))), 1)
            with self.assertRaises(ValueError):
                unpack_zip(root / "a.zip", root, lambda f: "../escape")


if __name__ == "__main__":
    unittest.main()
