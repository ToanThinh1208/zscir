import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from zscir import human


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def fill(path, column, fn):
    rows = read(path)
    for row in rows:
        row[column] = fn(row)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(reversed(rows))  # reordered sheets must still pair


class HumanTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.base = self.root / "human"
        self.cfg = dict(dataset="cirr", mode="pilot", seed=17, bootstrap=100)
        self.queries = [
            dict(id=f"id{i}", instruction="keep a white hat, add a bag", reference=f"ref{i // 2}")
            for i in range(120)
        ]
        self.rows = [
            dict(
                id=q["id"],
                method=method,
                M="secret intermediate",
                top=top,
                target="private target",
                verdict="VLM label",
            )
            for q in self.queries
            for method, top in zip(human.METHODS, ["secretA", "secretA", "secretF", "secretF"])
        ]

    def run_eval(self):
        return human.evaluate(self.root, self.cfg, self.queries, self.rows, {})

    def prepare(self, conditions="hat|bag|shirt"):
        initial = self.run_eval()
        self.assertEqual(initial["missing"], 120)
        self.assertFalse((self.base / "blinded.csv").exists())
        self.assertFalse((self.base / "consensus.csv").exists())
        for person in ("rater1", "rater2"):
            fill(self.base / person / "conditions.csv", "conditions", lambda _: "hat")
        self.assertEqual(self.run_eval()["stage"], "conditions")
        fill(self.base / "consensus.csv", "conditions", lambda _: conditions)
        return self.run_eval()

    def test_stages_and_metrics(self):
        result = self.prepare()
        self.assertEqual(result["stage"], "ratings")
        self.assertEqual(result["n_ge3"], 120)
        self.assertEqual(result["unique_items"], 720)
        self.assertIsNone(result["count_loss"])
        public = (self.base / "blinded.csv").read_text()
        for hidden in ["secret", "VLM", "target", "method", "rank", "ref10", "P-count"]:
            self.assertNotIn(hidden, public)
        key = json.loads((self.base / "private/key.json").read_text())
        self.assertEqual(len({v["methods"]["P"][-1] for v in key.values()}), 2)

        def judge(row):
            alias = row["candidate"]
            is_a = key[row["query"]]["methods"]["B0"] == alias
            if row["condition"] == "hat":
                if is_a:
                    return "đạt"
                return "fail" if row["query"] <= "Q0060" else "unclear"
            return "vi phạm" if is_a else "pass"

        first = self.base / "rater1/ratings.csv"
        second = self.base / "rater2/ratings.csv"
        fill(first, "label", judge)
        snapshot = first.read_bytes()
        self.assertEqual(self.run_eval()["missing_cells"], 720)
        self.assertEqual(first.read_bytes(), snapshot)
        self.assertFalse((self.base / "ratings.csv").exists())
        fill(second, "label", lambda r: "chưa rõ" if r["query"] == "Q0001" else judge(r))
        pending = self.run_eval()
        self.assertEqual(pending["missing"], 1)
        self.assertEqual(pending["stage"], "adjudication")
        self.assertAlmostEqual(pending["agreement"], 714 / 720)
        self.assertLess(pending["kappa"], 1)
        self.assertIsNone(pending["p_loss"])
        self.assertEqual(pending["conflicts"], 6)
        fill(self.base / "adjudication.csv", "label", judge)
        self.queries.reverse()
        self.rows.reverse()
        result = self.run_eval()
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["kappa"], pending["kappa"])
        self.assertEqual(result["denominator"], 120)
        self.assertEqual(result["p_loss"], 0)
        self.assertEqual(result["count_loss"], 60)
        self.assertEqual(result["delta"], -0.5)
        self.assertLess(result["ci_low"], -0.5)
        self.assertGreater(result["ci_high"], -0.5)
        self.assertEqual(result["recovery_denominator"], 240)
        self.assertEqual(result["P-count_recovered_n"], 240)
        self.assertEqual(result["missed"], 0)
        self.assertAlmostEqual(result["unclear_rate"], 60 / 720)
        table = read(self.root / "report/tables/table_h2.csv")
        self.assertEqual([row["analysis"] for row in table], ["primary", "pessimistic"])
        self.assertEqual(float(table[1]["delta"]), -1)
        self.assertEqual(result, self.run_eval())

    def test_missed_repair_and_lock(self):
        self.prepare("hat|bag")
        key = json.loads((self.base / "private/key.json").read_text())

        def judge(row):
            is_a = row["candidate"] == key[row["query"]]["methods"]["B0"]
            return "fail" if is_a and row["condition"] == "bag" else "pass"

        for person in ("rater1", "rater2"):
            fill(self.base / person / "ratings.csv", "label", judge)
        result = self.run_eval()
        self.assertEqual(result["missed"], 120)
        self.assertEqual(result["kappa"], 1)
        self.assertEqual(result["count_loss"], 0)
        fill(self.base / "consensus.csv", "conditions", lambda _: "new requirement")
        with self.assertRaisesRegex(ValueError, "lock mismatch"):
            self.run_eval()

    def test_empty_denominators(self):
        result = self.prepare("-")
        self.assertTrue(result["complete"])
        self.assertEqual(result["status"], "undefined")
        for field in ["delta", "ci_low", "ci_high", "kappa", "agreement", "P_recovery_rate"]:
            self.assertIsNone(result[field])
        self.assertEqual(result["bootstrap_valid"], 0)

    def test_selection_is_independent_of_predictions(self):
        self.cfg["mode"] = "full"
        self.assertEqual(self.run_eval()["stage"], "predictions")
        q = [dict(id=f"id{i}", instruction="change color", reference=f"ref{i}") for i in range(500)]
        rows = [dict(id=x["id"], method=m, top="first") for x in q for m in human.METHODS]
        _, before = human._sample(self.cfg, q, rows, 300)
        self.assertEqual(len(before), 300)
        for i, row in enumerate(rows):
            row["top"] = str(i)
        _, after = human._sample(self.cfg, list(reversed(q)), rows, 300)
        self.assertEqual([x["id"] for x in before.values()], [x["id"] for x in after.values()])

    def test_demo_and_invalid_paired_input(self):
        self.cfg["mode"] = "demo"
        self.assertEqual(self.run_eval()["status"], "not_applicable")
        self.assertFalse(self.base.exists())
        self.cfg["mode"] = "pilot"
        self.rows[1]["M"] = "other"
        with self.assertRaisesRegex(ValueError, "identical M"):
            self.run_eval()

    def test_image_export_is_local_and_staged(self):
        self.run_eval()
        image = MagicMock()
        gallery = {q["reference"]: image for q in self.queries}
        human.export_images(self.root, gallery)  # candidate images not available yet
        self.assertEqual(image.open.call_count, 120)
        self.prepare("hat")
        gallery.update(secretA=image, secretF=image)
        human.export_images(self.root, gallery)
        self.assertEqual(image.open.call_count, 120 + 360)

    def test_cluster_draws_are_not_individual_query_draws(self):
        samples = [("same", True, 1), ("same", True, -1), ("none", False, 0)]
        lo, hi, valid = human._cluster_ci(samples, self.cfg)
        self.assertEqual((lo, hi), (0, 0))
        self.assertTrue(0 < valid < self.cfg["bootstrap"])

    def test_invalid_rating_is_not_an_unclear_label(self):
        self.prepare("hat")
        fill(self.base / "rater1/ratings.csv", "label", lambda _: "maybe")
        with self.assertRaisesRegex(ValueError, "pass/fail/unclear"):
            self.run_eval()
