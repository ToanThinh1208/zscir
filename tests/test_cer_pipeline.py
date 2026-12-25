"""CPU unit tests for the isolated CER-CIR (ZSCIR v6) 3-lever pilot package."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from cer import config, index as cer_index, retrieval, run as cer_run, schema, scoring, vlm
from zscir.common import save
from zscir.data import Dataset, ImageSpec


def _unit_mat(rows: list[list[float]]) -> np.ndarray:
    arr = np.asarray(rows, dtype=np.float32)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True)


def _fake_encode(texts: list[str]) -> np.ndarray:
    # Deterministic orthogonal-ish 4D vectors keyed by simple keywords
    out = []
    for t in texts:
        tl = t.lower()
        if "cat" in tl:
            out.append([1.0, 0.2, 0.0, 0.0])
        elif "dog" in tl:
            out.append([0.0, 1.0, 0.0, 0.0])
        elif "sofa" in tl or "couch" in tl:
            out.append([0.7, 0.0, 0.7, 0.0])
        elif "red" in tl:
            out.append([0.5, 0.0, 0.5, 0.5])
        else:
            out.append([0.4, 0.4, 0.4, 0.4])
    return _unit_mat(out)


class CerSchemaTests(unittest.TestCase):
    def test_parse_cer_initial_valid_and_fenced(self):
        raw = """```json
        {
          "q_core": "A white cat lying on a red sofa.",
          "positives": [
            "A white cat lying on a red sofa.",
            "White domestic cat resting on a red couch.",
            "Red sofa with a white cat indoors."
          ],
          "roles": {
            "edit": ["white cat"],
            "keep": ["red sofa"],
            "remove": ["black dog"]
          },
          "counterfactuals": {
            "cf_ref": "A black dog lying on a red sofa.",
            "cf_edit": "A white dog lying on a red sofa.",
            "cf_preserve": "A white cat lying on a blue sofa."
          }
        }
        ```"""
        parsed = schema.parse_cer_initial(raw, "Change dog to white cat")
        self.assertFalse(parsed["fallback"])
        self.assertEqual(parsed["q_core"], "A white cat lying on a red sofa.")
        self.assertEqual(len(parsed["positives"]), 3)
        self.assertEqual(parsed["roles"]["edit"], ["white cat"])
        self.assertEqual(parsed["roles"]["remove"], ["black dog"])
        self.assertEqual(len(parsed["counterfactuals"]), 3)
        self.assertEqual([c["kind"] for c in parsed["counterfactuals"]], ["cf_ref", "cf_edit", "cf_preserve"])

    def test_parse_cer_initial_decoupled_and_truncated(self):
        # Malformed counterfactuals/roles should never drop q_core
        raw_bad_cf = json.dumps(
            {
                "q_core": "A blue bicycle near a tree",
                "positives": ["Blue bike next to a tree"],
                "roles": "not-a-dict",
                "counterfactuals": {"cf_ref": "A blue bicycle near a tree", "cf_edit": ""},
            }
        )
        parsed = schema.parse_cer_initial(raw_bad_cf, "make bike blue")
        self.assertFalse(parsed["fallback"])
        self.assertEqual(parsed["q_core"], "A blue bicycle near a tree")
        self.assertEqual(parsed["roles"], {"edit": [], "keep": [], "remove": []})
        # cf_ref duplicated q_core -> deduplicated out
        self.assertEqual(parsed["counterfactuals"], [])

        # Truncated JSON recovers q_core via regex
        raw_trunc = '{"q_core": "A smiling woman in a red dress", "positives": ["woman'
        parsed_t = schema.parse_cer_initial(raw_trunc, "change dress to red")
        self.assertTrue(parsed_t["fallback"])
        self.assertEqual(parsed_t["q_core"], "A smiling woman in a red dress")

        # Complete garbage falls back cleanly to instruction
        parsed_g = schema.parse_cer_initial("sorry cannot help", "add a hat")
        self.assertTrue(parsed_g["fallback"])
        self.assertEqual(parsed_g["q_core"], "add a hat")

    def test_parse_reflect_and_critic_ranking(self):
        ref = schema.parse_reflect('Here is the fix: {"q_reflect":"red hat man","edit_phrases":["red hat"]}', "old")
        self.assertFalse(ref["fallback"])
        self.assertEqual(ref["q_reflect"], "red hat man")
        self.assertEqual(ref["edit_phrases"], ["red hat"])

        order, valid = schema.parse_critic_ranking('{"ranking": [3, 1, 2, 6, 4, 5]}', 6)
        self.assertTrue(valid)
        self.assertEqual(order, [2, 0, 1, 5, 3, 4])

        # Partial / duplicate fallback keeps all indices in valid permutation
        order_p, valid_p = schema.parse_critic_ranking("Best is #4 then #2 then #4", 6)
        self.assertTrue(valid_p)
        self.assertEqual(order_p, [3, 1, 0, 2, 4, 5])

        order_bad, valid_bad = schema.parse_critic_ranking("no numbers here", 4)
        self.assertFalse(valid_bad)
        self.assertEqual(order_bad, [0, 1, 2, 3])


class CerRetrievalAndIndexTests(unittest.TestCase):
    def test_logsumexp_stability_and_softmax_behavior(self):
        sim = np.array([[0.9, 0.1, 0.1], [0.5, 0.5, 0.5]], dtype=np.float64)
        out = retrieval.logsumexp_scores(sim, tau=0.05)
        # Matching one view strongly (0.9) beats mediocre agreement (0.5)
        self.assertGreater(out[0], out[1])
        self.assertTrue(np.all(np.isfinite(out)))

    def test_retrieve_role_multivector_masks_ref_and_uses_hubness(self):
        ids = ["ref", "cat_sofa", "dog_sofa", "hub", "other"]
        vecs = _unit_mat(
            [
                [0.1, 0.9, 0.3, 0.0],  # ref: dog
                [0.95, 0.0, 0.3, 0.1],  # cat_sofa (true target)
                [0.1, 0.95, 0.2, 0.0],  # dog_sofa (wrong)
                [0.8, 0.2, 0.5, 0.2],  # hub
                [0.0, 0.0, 0.1, 0.99],  # other
            ]
        )
        lookup = {k: i for i, k in enumerate(ids)}
        hyp = {
            "q_core": "white cat on red sofa",
            "positives": ["white cat on red sofa", "cat resting on couch"],
            "roles": {"edit": ["white cat"], "keep": ["red sofa"], "remove": ["black dog"]},
            "counterfactuals": [{"kind": "cf_ref", "text": "black dog on red sofa"}],
        }
        cfg = config.make_config({"k1": 3, "pool_save_k": 10, "hubness_gamma": 0.3})
        hub = np.array([0.0, -0.2, 0.0, 0.8, 0.0], dtype=np.float32)
        res = retrieval.retrieve_role_multivector(ids, vecs, lookup, "ref", hyp, _fake_encode, cfg, hubness=hub)
        self.assertNotIn("ref", res["pool_ids"])
        self.assertEqual(res["pool_ids"][0], "cat_sofa")
        self.assertEqual(len(res["top_k1"]), 3)

    def test_expand_real_i2i_excludes_ref_and_seen(self):
        ids = ["ref", "a1", "n1", "n2", "far"]
        vecs = _unit_mat(
            [
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.98, 0.1, 0.0, 0.0],
                [0.95, 0.2, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ]
        )
        lookup = {k: i for i, k in enumerate(ids)}
        new_ids, new_scores = retrieval.expand_real_i2i(
            ids, vecs, lookup, "ref", ["a1"], [2.0], {"a1"}, top_k=2
        )
        self.assertEqual(new_ids, ["n1", "n2"])
        self.assertGreater(new_scores[0], new_scores[1])
        self.assertNotIn("ref", new_ids)
        self.assertNotIn("a1", new_ids)

    def test_find_existing_index_and_hubness_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            idx_dir = root / "prev" / "index"
            idx_dir.mkdir(parents=True)
            gids = ["g1", "g2", "g3"]
            vecs = _unit_mat([[1, 0, 0], [0, 1, 0], [0.9, 0.1, 0]])
            save(idx_dir / "gallery_ids.json", gids)
            np.save(idx_dir / "embeddings.npy", vecs)

            found = cer_index.find_existing_index(["g3", "g1", "g2"], [root])
            self.assertIsNotNone(found)
            aligned = cer_index._load_aligned_index(found[0], found[1], ["g3", "g1", "g2"])
            np.testing.assert_allclose(aligned[0], vecs[2], atol=1e-6)

            hub_p = idx_dir / "hubness.npy"
            hub = cer_index.compute_i2i_hubness(vecs, k=1, cache_path=hub_p)
            self.assertEqual(hub.shape, (3,))
            self.assertAlmostEqual(float(hub.mean()), 0.0, places=5)
            self.assertTrue(hub_p.is_file())


class CerScoringAndGridTests(unittest.TestCase):
    def test_build_critic_grid_and_resize_budget(self):
        imgs = [Image.new("RGB", (500, 300), (i * 40, 80, 120)) for i in range(6)]
        grid = vlm.build_critic_grid(imgs, [5, 4, 3, 2, 1, 0], cell_size=120, cols=3, padding=4)
        self.assertEqual(grid.mode, "RGB")
        self.assertEqual(grid.size, (3 * 120 + 4 * 4, 2 * 120 + 3 * 4))

        big = Image.new("RGB", (1024, 1024), (10, 20, 30))
        small = vlm.resize_to_pixel_budget(big, max_pixels=150528)
        self.assertLessEqual(small.size[0] * small.size[1], 150528)

    def test_worst_case_cf_avoids_double_negative_and_dilution(self):
        # Garbage image: both pos and cf strongly negative -> near-zero penalty
        p_garbage = scoring.worst_case_cf_penalty(-5.0, [-6.0, -5.5])
        self.assertLess(p_garbage, 0.05)

        # Good image: high pos, low cfs -> tiny penalty
        p_good = scoring.worst_case_cf_penalty(4.0, [-2.0, -1.5, -3.0])
        self.assertLess(p_good, 0.05)

        # White-dog trap: 2 cfs passed easily, 1 fatal cf violated strongly -> large penalty!
        p_trap = scoring.worst_case_cf_penalty(2.0, [-4.0, -3.5, 3.0])
        self.assertGreater(p_trap, 1.0)
        self.assertGreater(p_trap, p_good * 10.0)

        # rank_tier2_cf must keep tier1_ranking[k2:] strictly unchanged
        t1 = ["trap", "good", "tail1", "tail2"]
        s1 = {"trap": 1.0, "good": 0.9, "tail1": -0.5, "tail2": -1.0}
        cf_recs = {
            "trap": {"l_pos": 2.0, "l_cfs": [-4.0, -3.5, 3.0]},
            "good": {"l_pos": 4.0, "l_cfs": [-2.0, -1.5, -3.0]},
        }
        t2, _ = scoring.rank_tier2_cf(t1, s1, cf_recs, k2=2, lambda_cf=0.45, mode="worst_case")
        self.assertEqual(t2, ["good", "trap", "tail1", "tail2"])

    def test_dual_order_critic_agreement_and_guard(self):
        t2 = ["c0", "c1", "c2", "c3", "tail"]
        s2 = {"c0": 1.0, "c1": 0.95, "c2": 0.2, "c3": 0.1}

        # Strong agreement promotes c1 over c0
        rec_agree = {
            "candidates": ["c0", "c1", "c2", "c3"],
            "fwd_order": [1, 0, 2, 3],
            "rev_order": [1, 0, 2, 3],
            "fwd_valid": True,
            "rev_valid": True,
        }
        r_agree = scoring.rank_tier3_critic(t2, s2, rec_agree, k3=4, w_critic=0.8, min_tau=0.0)
        self.assertEqual(r_agree[0], "c1")
        self.assertEqual(r_agree[-1], "tail")

        # Complete disagreement (tau = -1.0 < 0) triggers anti-regression guard
        rec_disagree = {
            "candidates": ["c0", "c1", "c2", "c3"],
            "fwd_order": [3, 2, 1, 0],
            "rev_order": [0, 1, 2, 3],
            "fwd_valid": True,
            "rev_valid": True,
        }
        r_guard = scoring.rank_tier3_critic(t2, s2, rec_disagree, k3=4, w_critic=1.0, min_tau=0.0)
        self.assertEqual(r_guard, t2)

    def test_oracle_and_evaluate_cache_full_and_partial(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = config.make_config({"k1": 4, "k2": 3, "critic_top_k": 3})
            queries = [
                {"id": "q1", "reference": "r1", "instruction": "swap", "group": "circo"},
                {"id": "q2", "reference": "r2", "instruction": "swap", "group": "circo"},
            ]
            labels = {
                "q1": {"targets": ["t1"], "members": []},
                "q2": {"targets": ["t2"], "members": []},
            }
            np.savez_compressed(
                root / "stage2_pools.npz",
                qids=np.asarray(["q1", "q2"]),
                ids_q1=np.asarray(["d1", "d2", "t1", "d3"]),
                sr_q1=np.asarray([0.5, 0.4, 0.3, 0.2], dtype=np.float32),
                ids_q2=np.asarray(["t2", "d4", "d5", "d6"]),
                sr_q2=np.asarray([0.6, 0.4, 0.3, 0.2], dtype=np.float32),
            )
            # Partial cache (only Stage 2 + Stage 3)
            with (root / "stage3_global_logits.jsonl").open("w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "q1", "logits": {"d1": 0.5, "d2": 1.0, "t1": 3.0, "d3": -1.0}}) + "\n")
                f.write(json.dumps({"id": "q2", "logits": {"t2": 2.5, "d4": 0.2, "d5": -0.5, "d6": -1.0}}) + "\n")

            rep_partial = scoring.evaluate_cache("circo", queries, labels, root, cfg, bootstrap=80)
            self.assertEqual(rep_partial["oracle"][-1]["Oracle_mAP@5"], 100.0)
            names_p = [m["method"] for m in rep_partial["methods"]]
            self.assertIn("CER-R (Lever 1)", names_p)
            self.assertIn("E@K=4 (Stage 3)", names_p)
            self.assertEqual(rep_partial["methods"][-1]["mAP@5"], 100.0)

            # Full cache with Lever 2 + Stage 4 + Stage 5
            with (root / "lever2_expansion_logits.jsonl").open("w", encoding="utf-8") as f:
                f.write(json.dumps({"id": "q1", "logits": {"new1": -2.0}}) + "\n")
                f.write(json.dumps({"id": "q2", "logits": {}}) + "\n")
            with (root / "stage4_cf_logits.jsonl").open("w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": "q1",
                            "cf": {
                                "t1": {"l_pos": 3.0, "l_cfs": [-2.0]},
                                "d2": {"l_pos": 1.0, "l_cfs": [2.5]},
                            },
                        }
                    )
                    + "\n"
                )
            with (root / "stage5_critic.jsonl").open("w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {
                            "id": "q1",
                            "candidates": ["t1", "d2", "d1"],
                            "fwd_order": [0, 1, 2],
                            "rev_order": [0, 1, 2],
                            "fwd_valid": True,
                            "rev_valid": True,
                        }
                    )
                    + "\n"
                )
            rep_full = scoring.evaluate_cache("circo", queries, labels, root, cfg, bootstrap=80)
            text = scoring.format_report(rep_full)
            self.assertIn("+Lever 2 (Real-I2I/Reflect)", text)
            self.assertIn("+Lever 3A (CF Worst-Case)", text)
            self.assertIn("+Lever 3B (Dual-Order Critic)", text)

    def test_stage1_worker_resume_skips_completed_queries(self):
        class _FakeVLM:
            def __init__(self):
                self.seen = 0

            def generate_json(self, prompt, images, **kwargs):
                self.seen += 1
                return json.dumps({"q_core": f"generated_{self.seen}", "positives": [], "roles": {}, "counterfactuals": {}})

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            img_p = root / "img.png"
            Image.new("RGB", (32, 32), (1, 2, 3)).save(img_p)
            spec = ImageSpec(img_p)
            queries = [
                {"id": "q1", "reference": "r1", "instruction": "a", "group": "circo"},
                {"id": "q2", "reference": "r1", "instruction": "b", "group": "circo"},
            ]
            ds = Dataset("circo", "val", queries, {}, {"r1": spec}, {"circo": ["r1"]})
            out = root / "stage1_hypotheses.jsonl"
            # Pre-seed q1 as already finished
            cer_run._append_jsonl_record(out, {"id": "q1", "q_core": "cached_q1", "positives": ["cached_q1"], "roles": {}, "counterfactuals": []})
            fake_vlm = _FakeVLM()
            cer_run._run_stage1_worker(ds, queries, fake_vlm, out, config.make_config())
            self.assertEqual(fake_vlm.seen, 1)
            loaded = cer_run._load_jsonl_map(out)
            self.assertEqual(loaded["q1"]["q_core"], "cached_q1")
            self.assertEqual(loaded["q2"]["q_core"], "generated_1")


if __name__ == "__main__":
    unittest.main()
