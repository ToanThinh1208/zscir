import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.dataset_workflow import unpack_zip
from zscir.common import PROJECT


class NotebookTest(unittest.TestCase):
    def test_compile(self):
        for path in (PROJECT / "notebook").glob("*.ipynb"):
            book = json.loads(path.read_text())
            for c in book["cells"]:
                if c["cell_type"] == "code":
                    compile("".join(c["source"]), str(path), "exec")

    def test_run_logs(self):
        cell = json.loads((PROJECT / "notebook/ZSCIR_Kaggle_Colab.ipynb").read_text())["cells"][0]
        code = "".join(cell["source"]).split("with _logged(0):")[0]
        code = code.replace('IS_KAGGLE = Path("/kaggle/working").is_dir()', "IS_KAGGLE = True")
        with tempfile.TemporaryDirectory() as tmp:
            state = {}
            exec(code.replace("BASE = WORK", f"BASE = Path({tmp!r})"), state)
            with state["_logged"](0):
                print("start run")
            with self.assertRaises(ValueError), state["_logged"](1):
                raise ValueError("bad image")
            with zipfile.ZipFile(state["LOG_ZIP"]) as z:
                log = z.read("console.log")
                self.assertIn(b"start run", log)
                self.assertIn(b"ValueError: bad image", log)
                self.assertEqual(
                    [s["status"] for s in json.loads(z.read("session.json"))["steps"]],
                    ["ok", "ValueError"],
                )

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

    def test_single_dataset_notebooks_are_standalone(self):
        expected = {
            "CIRCO.ipynb": "circo",
            "CIRR.ipynb": "cirr",
            "FashionIQ.ipynb": "fashioniq",
            "GeneCIS.ipynb": "genecis",
        }
        forbidden = ("CIRR_SOURCE", "CIRR_DATA_DIR", "PILOT_RUN", "_ensure_stage")
        for filename, dataset in expected.items():
            book = json.loads((PROJECT / "notebook" / filename).read_text(encoding="utf8"))
            code = "\n".join("".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code")
            self.assertIn(f"DATASET = '{dataset}'", code)
            self.assertIn(f"if DATASET != '{dataset}':", code)
            self.assertIn("pilot_run=None", code)
            self.assertIn("MAX_SESSION_HOURS", code)
            self.assertIn("STOPPED_FOR_RESUME", code)
            self.assertIn("live_max_queries=120", code)
            self.assertIn("core_only=True", code)
            for token in forbidden:
                self.assertNotIn(token, code, f"{filename} still references {token}")
