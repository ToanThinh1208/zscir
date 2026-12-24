"""Tests for the five research pillars and ablations of ZSCIR v4.0."""

from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from baseline import clip_slerp, rankers
from zscir import engine, montage, path, selector
from zscir import proposal_pipeline as pipeline
from zscir.metrics import metrics


class V40PillarsTests(unittest.TestCase):
    def test_pillar1_ref_embedding_slerp_rescues_dropped_subject(self):
        # Text caption t0 points along y-axis (wrong object); ref vector points along x-axis.
        # Target sits between ref and t0, while distractor matches only t0.
        ids = ["distractor", "target"]
        v_ref = np.array([1.0, 0.0])
        t0 = np.array([0.0, 1.0])
        vectors = np.array(
            [
                [0.0, 1.0],  # distractor: matches text only
                [0.7, 0.7141428],  # target: matches ref + text
            ]
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        a_text_only = vectors @ t0
        a_ref = vectors @ clip_slerp.slerp(v_ref, t0, 0.7)
        self.assertEqual(path.winner(ids, a_text_only), "distractor")
        self.assertEqual(path.winner(ids, a_ref), "target")
        res = rankers.rank(
            "P-v4-ref",
            ids,
            a_text_only,
            a_text_only,
            lambda _: {},
            lambda _: {},
            a_ref=a_ref,
            b_ref=a_ref,
        )
        self.assertEqual(res["top"], "target")

    def test_pillar2_candidate_union_works_when_endpoints_equal_and_misses_envelope(self):
        # A == F, and "gt" is ranked #2 in both a and b (never on linear envelope).
        ids = ["A", "gt", "d1", "d2"]
        a = [0.9, 0.7, 0.5, 0.2]
        b = [0.85, 0.75, 0.4, 0.1]
        self.assertEqual(path.intermediates(ids, a, b), [])
        union = path.candidate_union(ids, a, b, k=2)
        self.assertEqual([r["id"] for r in union], ["A", "gt"])

    def test_pillar3_score_pool_improves_map_even_with_fixed_top1(self):
        ids = ["A", "wrong2", "wrong3", "gt1", "gt2"]
        a = [0.95, 0.70, 0.65, 0.60, 0.55]
        b = [0.95, 0.68, 0.64, 0.61, 0.56]
        probs = {
            "A": [0.9, 0.9],
            "wrong2": [0.1, 0.1],
            "wrong3": [0.1, 0.2],
            "gt1": [0.95, 0.95],
            "gt2": [0.92, 0.90],
        }
        v3_res = rankers.rank("P", ids, a, b, lambda _: probs, lambda _: {"c1": "pass", "c2": "pass"})
        v4_res = rankers.rank(
            "P-v4-rerank",
            ids,
            a,
            b,
            lambda _: probs,
            lambda _: {"c1": "pass", "c2": "pass"},
            v4_cfg={"pool_k": 5, "eta_g": 0.4, "eta_l": 0.5},
        )
        label = {"targets": ["gt1", "gt2"], "members": []}
        v3_map = metrics("circo", v3_res["ranking"], label)["mAP@5"]
        v4_map = metrics("circo", v4_res["ranking"], label)["mAP@5"]
        self.assertGreater(v4_map, v3_map)

    def test_pillar4_query145_tiebreak_and_preservation_filter(self):
        # Reproduce CIRCO query 145: A (wrong) and M (correct) both pass 2/2.
        # v3.1/v3.2 blindly kept A; v4.0 breaks ties via S_rerank and picks M!
        verdicts = {
            "A": {"c1": "pass", "c2": "pass"},
            "M": {"c1": "pass", "c2": "pass"},
            "bad_flip": {"c1": "fail", "c2": "pass"},
            "unclear_c": {"c1": "unclear", "c2": "pass"},
        }
        tie_scores = {"A": 0.60, "M": 0.72, "bad_flip": 0.99, "unclear_c": 0.95}
        winner, reason = selector.accept_v4(
            "A", ["bad_flip", "unclear_c", "M"], verdicts, tie_scores, unclear_penalty=0.25
        )
        self.assertEqual(winner, "M")
        self.assertEqual(reason, "v4_verified_tiebreak")
        # Legacy accept() kept A on tie
        self.assertEqual(selector.accept("A", "M", ["M"], verdicts), "A")

    def test_pillar5_adaptive_drift_guard_dampens_rewrite_weight(self):
        a = np.array([0.8, 0.2])
        b = np.array([0.1, 0.9])
        _, w_high_drift = selector.adaptive_base_scores(a, b, drift_cos=0.2, gap=0.05, drift_floor=0.70)
        _, w_no_drift = selector.adaptive_base_scores(a, b, drift_cos=0.95, gap=0.05, drift_floor=0.70)
        _, w_off = selector.adaptive_base_scores(a, b, drift_cos=0.2, gap=0.05, use_drift_guard=False)
        self.assertEqual(w_high_drift, 0.0)
        self.assertGreater(w_no_drift, 0.0)
        self.assertEqual(w_off, 0.5)

    def test_v4_methods_live_accounting_and_full_permutations(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = pipeline.setup_run(output_dir=tmp, bootstrap=50, random_seeds=2)
            pipeline.lock_data(ctx)
            pipeline.build_evidence(ctx)
            for m in ("P-v4", "P-v4-ref", "P-v4-rerank", "P-v4-clip-tie", "P-v4-nodrift"):
                ctx.model.reset_stats()
                session = ctx.session(ctx.data.queries[0])
                res = session.run(m, 17, live=True)
                self.assertCountEqual(res["ranking"], session.ids)
                self.assertEqual(res["top"], res["ranking"][0])
                self.assertEqual(res["calls"], ctx.model.stats["calls"], m)
                self.assertEqual(res["images"], ctx.model.stats["images"], m)

    def test_candidate_record_handles_missing_A_in_probs(self):
        query = {"id": "q1", "reference": "ref", "instruction": "change color", "group": "circo"}
        pool = ["ref", "132007", "M1", "other_v4_A"]
        vectors = np.eye(len(pool), dtype=np.float32)
        lookup = {name: idx for idx, name in enumerate(pool)}
        session = engine.QuerySession(
            {"beta": 1.0, "gamma": 0.05},
            object(),
            query,
            pool,
            vectors,
            lookup,
            lambda _: None,
        )
        session.evidence = {
            "id": "q1",
            "A": "132007",
            "intervals": [{"id": "M1", "left": 0.2, "right": 0.8, "width": 0.6}],
        }
        session.probs = {"M1": [0.8], "other_v4_A": [0.6]}
        rec = session.candidate_record()
        self.assertIsNone(rec["intervals"][0]["G"])
        self.assertIsNone(rec["intervals"][0]["L"])
        self.assertIsNone(rec["intervals"][0]["U"])

    def test_montage_grid_layouts(self):
        expected = {
            1: (1, 1),
            4: (2, 2),
            6: (3, 2),
            9: (3, 3),
            12: (4, 3),
        }
        for n, (cols, rows) in expected.items():
            imgs = [Image.new("RGB", (60 + i * 5, 40 + i * 3), (i * 15, 100, 200)) for i in range(n)]
            grid = montage.build_candidate_grid(imgs, cell_size=64, pad=4)
            self.assertEqual(grid.mode, "RGB")
            self.assertEqual(grid.size, (cols * 64 + (cols + 1) * 4, rows * 64 + (rows + 1) * 4))
        with self.assertRaises(ValueError):
            montage.build_candidate_grid([])

    def test_score_pool_role_scores_when_D_zero(self):
        # D == 0 (empty probabilities), role debiasing promotes target without unwanted object.
        entries = [{"id": "bad_with_car", "width": 0.0}, {"id": "good_no_car", "width": 0.0}]
        base_map = {"bad_with_car": 0.51, "good_no_car": 0.50}
        role_scores = {"bad_with_car": -0.6, "good_no_car": 0.8}
        res = selector.score_pool(
            entries, "bad_with_car", {}, base_map, role_scores=role_scores, eta_role=0.05
        )
        self.assertEqual([r["id"] for r in res], ["good_no_car", "bad_with_car"])

    def test_fuse_grid_rerank_multi_position_and_dampening(self):
        grid_ids = [f"c{i}" for i in range(1, 10)]
        stage1 = {cid: 1.0 - 0.05 * i for i, cid in enumerate(grid_ids)}
        vlm_order = [5, 8, 2, 1, 3, 4, 6, 7, 9]
        vlm_scores = {5: 9.5, 8: 9.0, 2: 8.0, 1: 5.0, 3: 4.0, 4: 3.5, 6: 3.0, 7: 2.0, 9: 1.0}
        fused, reason = selector.fuse_grid_rerank(grid_ids, vlm_order, vlm_scores, stage1, vlm_weight=0.7)
        self.assertEqual(reason, "v4_grid_rerank")
        self.assertEqual(fused[:2], ["c5", "c2"])
        self.assertLess(fused.index("c8"), 4)
        self.assertGreater(fused.index("c1"), 0)
        # Flat scores preserving order stay identical
        flat_scores = {i: 5.0 for i in range(1, 10)}
        fused_flat, reason_flat = selector.fuse_grid_rerank(
            grid_ids, list(range(1, 10)), flat_scores, stage1, vlm_weight=0.7
        )
        self.assertEqual(reason_flat, "v4_grid_retain")
        self.assertEqual(fused_flat, grid_ids)

    def test_p_v4_grid_rerank_accounting_and_graceful_skip(self):
        with tempfile.TemporaryDirectory() as tmp:
            ctx = pipeline.setup_run(output_dir=tmp, bootstrap=50, random_seeds=2)
            pipeline.lock_data(ctx)
            pipeline.build_evidence(ctx)
            q = ctx.data.queries[0]

            # Valid grid rerank: 3 VLM calls (initial, rewrite, rerank_grid), 7 images (1+4+2)
            ctx.model.reset_stats()
            session = ctx.session(q)
            res = session.run("P-v4", 17, live=True)
            self.assertEqual(res["calls"], 3)
            self.assertEqual(res["images"], 7)
            self.assertEqual(res["calls"], ctx.model.stats["calls"])
            self.assertEqual(res["images"], ctx.model.stats["images"])
            self.assertEqual(res["error"], "")

            # Malformed grid rerank output: graceful zero-error recovery
            orig_gen = ctx.model.generate

            def bad_grid(task, images, **fields):
                if task == "rerank_grid":
                    return "not valid json"
                return orig_gen(task, images, **fields)

            ctx.model.reset_stats()
            session2 = ctx.session(q)
            with patch.object(ctx.model, "generate", side_effect=bad_grid):
                res2 = session2.run("P-v4", 17, live=True)
            self.assertEqual(res2["error"], "")
            self.assertIn("grid_parse_skip", res2["reason"])
            self.assertNotIn("fallback", res2["reason"])
            self.assertEqual(res2["calls"], 3)
            self.assertEqual(res2["images"], 7)
            self.assertCountEqual(res2["ranking"], session2.ids)

    def test_initial_uses_multi_alpha_slerp_and_a_ref_feedback(self):
        # Construct gallery where text-only `a` winner is `distractor` (along y-axis),
        # while multi-alpha SLERP `a_ref` prefers `anchor` (between ref x-axis and y-axis).
        ids = ["ref", "distractor", "anchor", "other"]
        vectors = np.array(
            [
                [1.0, 0.0],
                [0.0, 1.0],
                [0.6, 0.8],
                [0.9, -0.4358899],
            ],
            dtype=np.float32,
        )
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
        lookup = {name: i for i, name in enumerate(ids)}

        class FakeModel:
            def generate(self, task, images, **fields):
                return json.dumps({"q0": "target", "conditions": []})

            def encode_texts(self, texts):
                return np.array([[0.0, 1.0]], dtype=np.float32)

        cfg = {
            "dataset": "circo",
            "v4": {"alphas": [0.55, 0.75, 0.9], "alpha_weights": [0.25, 0.5, 0.25]},
        }
        q = {"id": "q1", "reference": "ref", "instruction": "edit", "group": "circo"}
        s = engine.QuerySession(cfg, FakeModel(), q, ids, vectors, lookup, lambda _: None)
        s.initial()
        self.assertEqual(s.evidence["A"], "distractor")
        self.assertEqual(s.evidence["feedback"][0], "anchor")


if __name__ == "__main__":
    unittest.main()
