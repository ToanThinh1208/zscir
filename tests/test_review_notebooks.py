"""Exercise the exact standalone CPU cell shipped in all five notebooks."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

from PIL import Image

from zscir.common import PROJECT


class ReviewNotebookTest(unittest.TestCase):
    def test_review_cell_and_blinding(self):
        sources = set()
        for name in ("CIRR", "CIRCO", "FashionIQ", "GeneCIS", "ZSCIR_Kaggle_Colab"):
            book = json.loads((PROJECT / "notebook" / (name + ".ipynb")).read_text())
            cells = ["".join(c["source"]) for c in book["cells"] if c["cell_type"] == "code"]
            self.assertTrue(any("HUMAN_EVAL = True" in c for c in cells))
            helper = next(c for c in cells if "def human_review(" in c)
            sources.add(helper)
            exec(next(c for c in cells if c.startswith("# XUẤT PHIẾU")), {"HUMAN_EVAL": False})
        self.assertEqual(len(sources), 1)
        env = {}
        exec(sources.pop(), env)
        review = env["human_review"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for folder in ("lock", "replay", "report/tables"):
                (root / folder).mkdir(parents=True)
            cfg = dict(dataset="fashioniq", mode="smoke", methods=["B0", "P", "B4"], seed=17, bootstrap=50)
            query = dict(id="1", reference="private-ref", instruction="add blue sleeves")
            (root / "lock/queries.jsonl").write_text(json.dumps(query))
            rows = [json.dumps(dict(id="1", method=m, top=m)) for m in cfg["methods"]]
            (root / "replay/scored.jsonl").write_text("\n".join(rows))
            pic = SimpleNamespace(open=lambda: Image.new("RGB", (4, 4)))
            gallery = dict.fromkeys(["private-ref", *cfg["methods"]], pic)
            ctx = SimpleNamespace(root=root, cfg=cfg, data=SimpleNamespace(gallery=gallery))
            status, files = review(ctx=ctx, output=root, show=False)
            self.assertEqual(status["comparator"], "B4")
            self.assertEqual(status["H2"], "not_tested")
            for role in ("rater1", "rater2"):
                with ZipFile(files[role]) as z:
                    self.assertEqual(set(z.namelist()), {"conditions.csv", "images/Q0001_ref.png"})
                    self.assertNotIn(b"private-ref", z.read("conditions.csv"))
            resumed, _ = review(owner=files["PRIVATE"], output=root, show=False)
            self.assertEqual(status, resumed)
