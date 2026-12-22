import unittest

import numpy as np

from zscir.metrics import cluster_ci, cluster_draws, metrics
from zscir.reports import _conclusions, _paired, _vlm_counts, pilot_decision


class Reports(unittest.TestCase):
    def test_full_permutation_subset(self):
        order = list(map(str, range(99)))
        m = metrics("cirr", order, dict(targets=["85"], members=["87", "88", "85"]))
        self.assertEqual((m["R@50"], m["subset@1"]), (0, 1))
        self.assertRaises(ValueError, metrics, "cirr", order + ["1"], dict(targets=["1"]))

    def test_circo_multi_target(self):
        scores = metrics("circo", list("abcdef"), dict(targets=list("bdf")))
        self.assertAlmostEqual(scores["mAP@5"], 1 / 3)
        self.assertAlmostEqual(scores["mAP@10"], 0.5)
        self.assertEqual(scores["R@1"], 0)

    def test_paired_reference_bootstrap(self):
        samples = cluster_draws([[1, 2], [1, 2], [0, 0]], ["a", "a", "b"], 17, 500)
        self.assertTrue(np.all(samples[:, 0] * 2 == samples[:, 1]))
        self.assertEqual(set(samples[:, 0]), {0, 2 / 3, 1})
        self.assertEqual(cluster_ci([], []), (None, None))

    def test_pilot_boundaries(self):
        counts = dict(unclear_rate=0.30)
        h1 = dict(n=120, K_ge2=12, changed_M=6, changed_top=1)
        self.assertTrue(pilot_decision(h1, counts, {})["continue"])
        for field in ("changed_M", "K_ge2"):
            self.assertFalse(pilot_decision(dict(h1, **{field: 0}), counts, {})["continue"])
        self.assertFalse(pilot_decision(h1, dict(unclear_rate=0.30001), {})["continue"])
        x = dict(id="q", image="i", labels=dict(c1="unclear"))
        self.assertEqual(_vlm_counts([x, x])["n_labels"], 1)

    def test_h3_cannot_be_confirmed_from_replay_or_boundary(self):
        cfg = dict(dataset="cirr", mode="full", bootstrap=10000)
        contrast = dict(method="P-all", scope="all", delta=0, ci_low=-0.01, ci_high=0.02)

        def result(cost):
            return _conclusions(cfg, 4181, dict(ci_low=0), {}, [contrast], cost)

        self.assertEqual(result({})["H3"], "not_tested")
        item = dict(source="live", complete=True, n=4181, repeats=3, gpu="T4", seconds=1.0)
        timing = {"P": item, "P-all": dict(item, seconds=1.2)}
        self.assertEqual(result(timing)["H3"], "inconclusive")
        contrast["ci_high"] = 0.0199
        self.assertEqual(result(timing)["H3"], "supported")
        self.assertEqual(result(timing)["H1"], "inconclusive")
        timing["P-all"]["gpu"] = "L4"
        self.assertEqual(result(timing)["H3"], "not_tested")

    def test_b3_is_averaged_before_pairing(self):
        rows = [
            dict(id="q", method=m, seed=i, error="", metrics={"R@1": i % 2})
            for m, n in [("P", 1), ("B4", 1), ("B3", 10)]
            for i in range(n)
        ]
        data = _paired({}, rows, [{"id": "q"}])[1]
        self.assertEqual(data["B3"]["q"]["metrics"]["R@1"], 0.5)
        with self.assertRaises(ValueError):
            _paired({}, rows[:-1], [{"id": "q"}])
