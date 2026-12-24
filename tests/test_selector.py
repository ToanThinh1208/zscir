"""Small label-free protocol checks and a brute-force envelope oracle."""

import itertools
import unittest

import numpy as np

from baseline.rankers import METHODS, rank, selector_selftest
from zscir import path, selector


def brute_force(ids, a, b):
    """Enumerate every open cell of the line arrangement for a small gallery."""

    def best(t):
        return min(range(len(ids)), key=lambda i: (-(a[i] * (1 - t) + b[i] * t), ids[i]))

    cuts = {0.0, 1.0}
    for i, j in itertools.combinations(range(len(ids)), 2):
        d = (b[i] - a[i]) - (b[j] - a[j])
        if d != 0:
            x = (a[j] - a[i]) / d
            if 0 < x < 1:
                cuts.add(x)
    cuts = sorted(cuts)
    ends = {best(0), best(1)}
    intervals = {}
    for left, right in zip(cuts, cuts[1:]):
        if right - left < 1e-14:
            continue
        i = best((left + right) / 2)
        if i not in ends:
            intervals.setdefault(ids[i], [left, None])[1] = right
    return {i: (left, r) for i, (left, r) in intervals.items() if r - left > path.MIN_WIDTH}


def unexpected(*args):
    raise AssertionError(f"Unexpected work for {args}")


class EnvelopeTest(unittest.TestCase):
    def test_brute_force_with_parallel_lines_and_ties(self):
        rng = np.random.default_rng(17)
        for n in range(1, 12):
            for _ in range(50):
                ids = [str(i) for i in rng.permutation(n)]
                a, b = rng.integers(-9, 10, size=(2, n)) / 16
                oracle = brute_force(ids, a, b)
                actual = path.intermediates(ids, a, b)
                self.assertEqual([r["id"] for r in actual], list(oracle))
                for row in actual:
                    i, left, r = row["id"], row["left"], row["right"]
                    self.assertAlmostEqual(oracle[i][0], left)
                    self.assertAlmostEqual(oracle[i][1], r)
                    self.assertAlmostEqual(row["width"], r - left)
                    self.assertEqual(path.order(ids, a + (left + r) / 2 * (b - a))[0], i)

    def test_very_narrow_intervals_and_point_ties(self):
        ids = ["A", "F", "M"]
        for delta, count in [(1e-8, 1), (1e-11, 0), (0.0, 0)]:
            a, b = [1, 0, 0.5 + delta], [0, 1, 0.5 + delta]
            self.assertEqual(len(path.intermediates(ids, a, b)), count)
        # Exact winner between two adjacent grid points is missed by Grid.
        a, b = [1.0, 0.0, 0.503], [0.0, 0.99, 0.493]
        self.assertEqual(len(path.intermediates(ids, a, b)), 1)
        self.assertEqual(path.grid_intermediates(ids, a, b), [])

    def test_lexicographic_ties_and_invalid_input(self):
        ids = ["z", "a", "b", "d"]
        a, b = [0.75, 0.75, 1.0, 0.0], [0.75, 0.75, 0.0, 1.0]
        self.assertEqual(path.order(ids, a), ["b", "a", "z", "d"])
        self.assertEqual(path.intermediates(ids, a, b)[0]["id"], "a")
        for bad in ([0.1], [1, 0, np.nan, 0], [1, np.inf, 0, 0]):
            with self.assertRaises(ValueError):
                path.intermediates(ids, a, bad)
        with self.assertRaises(ValueError):
            rank("B0", ["a", "a"], [0, 1], None, unexpected, unexpected)


class SelectorTest(unittest.TestCase):
    def test_mandatory_example(self):
        self.assertTrue(selector_selftest())

    def test_tau_and_extreme_scores(self):
        p = selector.sigmoid_scores([0.02, 0, -1], [0, 0, 1])
        np.testing.assert_allclose(p, [1 / (1 + np.exp(-1)), 0.5, 1 / (1 + np.exp(100))])
        with self.assertRaises(ValueError):
            selector.sigmoid_scores([0], [0], tau=0)

    def test_ablations_and_ties(self):
        rows = [{"id": "X", "width": 0.125}, {"id": "Y", "width": 0.25}]
        p = {"A": [0.5, 0.75], "X": [1, 0.25], "Y": [1, 0.25]}
        for method, u in [("P", -0.0625), ("P-L", 0.125), ("P-G", -0.1875), ("P-W", -0.0625)]:
            scores = selector.score_intervals(rows, "A", p, method=method, gamma=0)
            self.assertEqual(scores[0]["U"], u)
            first = selector.preference(scores, method)[0]
            self.assertEqual(first["id"], "X" if method == "P-W" else "Y")
        self.assertIsNone(selector.score_intervals(rows, "A", {})[0]["U"])
        missing_a = selector.score_intervals(rows, "A", {"X": [1, 0.25], "Y": [1, 0.25]})
        self.assertTrue(all(r["G"] is None and r["L"] is None and r["U"] is None for r in missing_a))
        missing_item = selector.score_intervals(rows, "A", {"A": [0.5, 0.75], "X": [1, 0.25]})
        self.assertTrue(all(r["G"] is None and r["L"] is None and r["U"] is None for r in missing_item))

    def test_count_only_can_lose_an_attribute(self):
        labels = {
            "A": {"hat": "pass", "shirt": "fail", "bag": "fail"},
            "F": {"hat": "unclear", "shirt": "pass", "bag": "pass"},
        }
        self.assertEqual(selector.accept("A", "F", [], labels), "A")
        self.assertEqual(selector.accept("A", "F", [], labels, count_only=True), "F")


class RankerTest(unittest.TestCase):
    def setUp(self):
        self.ids = ["A", "M1", "M2", "F"]
        self.a = [0.35, 0.33, 0.27, 0.20]
        self.b = [0.20, 0.28, 0.32, 0.35]
        self.p = {"A": [0.2], "M1": [0.2], "M2": [0.9], "F": [0.0]}
        self.labels = {
            "A": {"hat": "pass", "bag": "fail"},
            "M1": {"hat": "pass", "bag": "pass"},
            "M2": {"hat": "pass", "bag": "pass"},
            "F": {"hat": "unclear", "bag": "pass"},
        }

    def run_rank(self, method, **kwargs):
        return rank(method, self.ids, self.a, self.b, lambda ids: self.p, self.labels.get, **kwargs)

    def test_matrix_and_logical_cost(self):
        for method in sorted(METHODS):
            with self.subTest(method=method):
                result = self.run_rank(method)
                self.assertCountEqual(result["ranking"], self.ids)
                self.assertEqual(result["ranking"][0], result["top"])
                self.assertEqual(len(set(result["verified"])), len(result["verified"]))
        for method, expected in {
            "B0": (1, 1),
            "B1": (2, 5),
            "B2": (4, 9),
            "B4": (5, 11),
            "P": (5, 11),
            "P-all": (6, 13),
            "P-noFB": (5, 8),
            "P-noV": (2, 5),
        }.items():
            result = self.run_rank(method)
            self.assertEqual((result["calls"], result["images"]), expected)
        self.assertEqual(self.run_rank("P-all")["top"], "M2")
        self.labels["F"] = self.labels["M1"]
        self.assertEqual(self.run_rank("P-all")["top"], "F")

    def test_k0_k1_and_empty_pairs(self):
        for middle, expected in [(0, None), (0.75, "M")]:
            result = rank(
                "P",
                ["A", "M", "F"],
                [1, middle, 0],
                [0, middle, 1],
                unexpected,
                lambda name: {"hat": "pass" if name == "M" else "fail"},
            )
            self.assertEqual(result["M"], expected)
            self.assertEqual(result["calls"], 4 + int(expected is not None))
        self.p = {}
        self.assertEqual(self.run_rank("P")["M"], self.run_rank("B4")["M"])
        self.assertIn("empty_D", self.run_rank("P")["reason"])
        self.assertEqual(len(self.run_rank("P-all")["verified"]), 4)

    def test_same_endpoints_keep_initial_order(self):
        self.b = [1.0, 0.0, 0.1, 0.2]
        self.assertEqual(self.run_rank("P")["ranking"], self.ids)
        self.assertEqual(self.run_rank("B1")["ranking"], ["A", "F", "M2", "M1"])
        self.assertEqual(self.run_rank("P")["calls"], 2)

    def test_stopping_and_gates(self):
        self.labels["A"] = self.labels["M1"]
        result = rank("P-stop", self.ids, self.a, self.b, unexpected, self.labels.get)
        self.assertEqual(result["verified"], ["A"])
        self.labels["A"] = {"hat": "fail", "bag": "fail"}
        self.labels["F"] = self.labels["M1"]
        result = rank("P-stop", self.ids, self.a, self.b, unexpected, self.labels.get)
        self.assertEqual(result["verified"], ["A", "F"])
        for method in ["P-gate", "P-random"]:
            opts = {"skip": True} if method == "P-random" else {"threshold": 0.01}
            result = rank(method, self.ids, self.a, None, unexpected, unexpected, **opts)
            self.assertEqual(result["calls"], 1)
        self.assertEqual(self.run_rank("P-gate", threshold=self.a[0] - self.a[1])["calls"], 4)

    def test_p_stop_matches_p_across_verdict_combinations(self):
        states = [
            None,
            *[
                dict(zip(["x", "y"], pair))
                for pair in itertools.product(("pass", "fail", "unclear"), repeat=2)
            ],
        ]
        for A, M, F in itertools.product(states, repeat=3):
            self.labels.update(A=A, M2=M, F=F)
            full, stop = self.run_rank("P"), self.run_rank("P-stop")
            for key in ("top", "lambda", "ranking"):
                self.assertEqual(full[key], stop[key])
            self.assertLessEqual(stop["calls"], full["calls"])

    def test_invalid_json_and_verifiers(self):
        for error, calls in (("initial", 1), ("empty", 1), ("rewrite", 2)):
            result = rank("P", self.ids, self.a, None, unexpected, unexpected, error=error)
            self.assertEqual(result["ranking"], self.ids)
            self.assertEqual(result["calls"], calls)
        self.labels["F"] = None
        self.assertEqual(self.run_rank("P")["top"], "M2")
        self.labels["M2"] = None
        self.assertEqual(self.run_rank("P")["top"], "A")
        self.labels["A"] = None
        self.assertEqual(self.run_rank("P-all")["top"], "A")
        self.assertEqual(self.run_rank("P-stop")["calls"], 3)

    def test_outside_promotion_and_b3(self):
        self.assertEqual(self.run_rank("P-out")["ranking"], ["M2", "A", "M1", "F"])
        picks = [self.run_rank("B3", seed=i)["M"] for i in range(10)]
        self.assertEqual(set(picks), {"M1", "M2"})
        self.assertEqual(picks, [self.run_rank("B3", seed=i)["M"] for i in range(10)])


if __name__ == "__main__":
    unittest.main()
