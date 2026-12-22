"""CPU-only, deterministic checks for the R comparisons."""

import json
import unittest

import numpy as np

from baseline import gmixer
from baseline.clip_slerp import slerp
from baseline.reference import run


def direction(degrees):
    angle = np.deg2rad(degrees)
    return np.array([np.cos(angle), np.sin(angle)])


class FakeModel:
    def __init__(self):
        self.log = []
        self.texts = []
        self.responses = {
            "caption": '{"caption":"a blue coat"}',
            "edit": '{"caption":"a red coat"}',
            "gmixer": '{"description":"a red coat","include":["red","coat"],"exclude":["blue"]}',
        }

    def generate(self, task, images, **fields):
        self.log.append((task, images, fields))
        return self.responses[task]

    def encode_images(self, images):
        return np.stack([direction(0) for _ in images])

    def encode_texts(self, texts):
        angles = {"modify": 90, "a red coat": 45, "red and coat": 50, "blue": 0, "": 10}
        self.texts.extend(texts)
        return np.stack([direction(angles[t]) for t in texts])


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.model = FakeModel()
        self.image = object()
        self.ids = ["image", "sum", "text", "cirr", "transfer", "history"]
        self.vectors = np.stack([direction(a) for a in (0, 45, 90, 81, 72, 18)])

    def run_method(self, name, dataset="cirr", **kwargs):
        result = run(name, dataset, self.ids, self.vectors, self.image, "modify", self.model, **kwargs)
        self.assertCountEqual(result["ranking"], self.ids)
        self.assertEqual(result["top"], result["ranking"][0])
        json.dumps(result, allow_nan=False)
        return result

    def test_slerp_endpoints_and_degenerate_arcs(self):
        a, b = direction(0), direction(90)
        np.testing.assert_allclose(slerp(2 * a, 3 * b, 0), a)
        np.testing.assert_allclose(slerp(2 * a, 3 * b, 1), b)
        np.testing.assert_allclose(slerp(2 * a, 3 * b, 0.25), direction(22.5))
        np.testing.assert_allclose(slerp(a, a, 0.5), a)
        np.testing.assert_allclose(slerp(a, -a, 0.5), b, atol=1e-12)
        self.assertAlmostEqual(np.linalg.norm(slerp(a, a + b * 1e-9, 0.7)), 1)

    def test_clip_modalities_and_dataset_weights(self):
        for method, dataset, winner in [
            ("R0-image", "cirr", "image"),
            ("R0-text", "cirr", "text"),
            ("R0-sum", "cirr", "sum"),
            ("R1", "cirr", "cirr"),
            ("R1", "fashioniq", "transfer"),
            ("R1", "circo", "transfer"),
        ]:
            result = self.run_method(method, dataset)
            self.assertEqual((result["top"], result["calls"], result["images"]), (winner, 0, 0))
        self.assertEqual(self.model.log, [])

    def test_cirevl_edits_text_only(self):
        result = self.run_method("R2")
        self.assertEqual((result["top"], result["calls"], result["images"]), ("sum", 2, 1))
        self.assertEqual(
            self.model.log,
            [
                ("caption", [self.image], {}),
                ("edit", [], {"caption": "a blue coat", "instruction": "modify"}),
            ],
        )
        self.assertEqual(self.model.texts, ["a red coat"])

    def test_corr_weights_history_and_does_not_regenerate(self):
        result = self.run_method("R3", t0=direction(0), t1=direction(90))
        self.assertEqual((result["top"], result["calls"], result["images"]), ("history", 2, 5))
        self.assertEqual(self.model.log, [])
        with self.assertRaises(ValueError):
            self.run_method("R3")

    def test_gmixer_explicit_score_signs_and_generation(self):
        values = gmixer.explicit_scores(
            np.array([0.6, 0.6]), np.array([0.2, 0.2]), np.array([0.8, 0.3]), np.array([0.1, 0.9])
        )
        np.testing.assert_allclose(values, [1.3, 0.5])
        result = self.run_method("R4")
        self.assertEqual(result["extra"]["candidates"], len(self.ids))
        self.assertEqual((result["calls"], result["images"]), (1, 1))
        self.assertEqual(self.model.texts, ["a red coat", "modify", "red and coat", "blue"])

    def test_gmixer_union_boundary_tie_and_complete_tail(self):
        ids = ["zz", "cc", "bb", "aa", "dd"]
        vectors = np.stack([direction(a) for a in (45, 32, 8, 45, 12)])
        ranking, size = gmixer.rank(
            ids,
            vectors,
            self.image,
            "modify",
            self.model,
            "a red coat",
            ["red", "coat"],
            ["blue"],
            top_k=1,
        )
        # At 0.7 the nearest image is cc, at 1.0 aa wins a tie with zz.
        self.assertEqual(size, 2)
        self.assertEqual(set(ranking[:2]), {"aa", "cc"})
        self.assertEqual(ranking[2:], ["zz", "dd", "bb"])

    def test_bad_generations_keep_query_and_count_attempts(self):
        for method, task, calls in [("R2", "edit", 2), ("R2", "caption", 1), ("R4", "gmixer", 1)]:
            self.model.responses[task] = "malformed"
            result = self.run_method(method)
            self.assertEqual((result["top"], result["calls"], result["images"]), ("text", calls, 1))
            self.assertIn(task, result["reason"])


if __name__ == "__main__":
    unittest.main()
