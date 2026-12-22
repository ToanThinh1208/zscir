import tempfile
import unittest
from pathlib import Path

import numpy as np

from baseline.clip_slerp import slerp, unit
from zscir import proposal_pipeline as p
from zscir.authors import PINS, compare, paired
from zscir.common import file_hash, lines, read, save, save_lines


class Authors(unittest.TestCase):
    def test_branch(self):
        a = np.array([1.0, 0])
        b = unit([-1.0, 0.02])
        np.testing.assert_allclose(slerp(a, b, 0.3), unit(a + 0.3 * (b - a)))

    def test_compare(self):
        with tempfile.TemporaryDirectory() as temp:
            ctx = p.setup_run(output_dir=temp, bootstrap=50)
            for step in (p.lock_data, p.build_evidence, p.run_methods, p.evaluate):
                step(ctx)
            root = ctx.root
            lock = root / "lock"
            pools = read(lock / "pools.json")
            rows = [
                dict(
                    id=q["id"],
                    reference=q["reference"],
                    ranking=sorted(set(pools[q["group"]]) - {q["reference"]}),
                )
                for q in lines(lock / "queries.jsonl")
            ]
            path = Path(temp) / "rank.jsonl"
            save_lines(path, rows[::-1])
            meta = path.with_suffix(".json")
            save(
                meta,
                dict(
                    method="WISER",
                    commit=PINS["WISER"]["commit"],
                    protocol_sha256=file_hash(lock / "locked.json"),
                    predictions=path.name,
                    sha256=file_hash(path),
                ),
            )
            compare(root, meta)
            self.assertIn("subset@1", next((root / "authors").rglob("paired.csv")).read_text())
            for invalid in (
                rows[:-1],
                rows + rows[:1],
                [dict(rows[0], ranking=rows[0]["ranking"][:-1])] + rows[1:],
            ):
                save_lines(path, invalid)
                with self.assertRaises(ValueError):
                    list(paired(ctx, path))
            with self.assertRaises(ValueError):
                compare(root, meta)

    def test_circo_map(self):
        from zscir.authors import predictions

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "rank.json"
            save(path, {"1": list(range(51))})
            qs = {"1": {"reference": "0"}}
            order = next(predictions(path, qs, "circo", "circo-map"))["ranking"]
            self.assertEqual(order, list(map(str, range(1, 51))))
            path.write_text('{"1":[0],"1":[1]}')
            with self.assertRaises(ValueError):
                list(predictions(path, qs, "circo", "circo-map"))
