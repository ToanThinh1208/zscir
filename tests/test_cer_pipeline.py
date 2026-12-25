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
            self.assertIn("Stage 2 (Hybrid Retrieval)", names_p)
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
            self.assertIn("+Lever 2 (Full VARE)", text)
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


class VareV61Tests(unittest.TestCase):
    def test_minimal_load_single_sentence_and_unclosed_quote_recovery(self):
        raw_min = '{"q_core": "A white cat sitting on a wooden bench near trees."}'
        parsed = schema.parse_cer_initial(raw_min, "replace dog with white cat")
        self.assertFalse(parsed["fallback"])
        self.assertEqual(parsed["q_core"], "A white cat sitting on a wooden bench near trees.")
        self.assertEqual(parsed["positives"], [parsed["q_core"]])
        self.assertEqual(parsed["roles"], {"edit": [], "keep": [], "remove": []})
        self.assertEqual(parsed["counterfactuals"], [])

        raw_unclosed = '{"q_core": "A red sports car parked outside a cafe'
        parsed_u = schema.parse_cer_initial(raw_unclosed, "make car red")
        self.assertTrue(parsed_u["fallback"])
        self.assertEqual(parsed_u["q_core"], "A red sports car parked outside a cafe")

    def test_hybrid_3branch_retrieval_with_instruction_and_fallback(self):
        ids = ["ref", "cat_match", "dog_ref", "unrelated"]
        vecs = _unit_mat(
            [
                [0.2, 0.9, 0.3, 0.0],  # ref: dog
                [0.95, 0.1, 0.25, 0.0],  # cat_match
                [0.05, 0.98, 0.1, 0.0],  # dog_ref
                [0.0, 0.0, 0.0, 1.0],  # unrelated
            ]
        )
        lookup = {k: i for i, k in enumerate(ids)}
        cfg = config.make_config({"k1": 2, "pool_save_k": 10})
        self.assertEqual(cfg["hubness_gamma"], 0.0)
        self.assertEqual(cfg["alphas"], (0.55, 0.75, 0.90))

        hyp = {
            "q_core": "a white cat on the sofa",
            "positives": ["a white cat on the sofa"],
            "roles": {"edit": [], "keep": [], "remove": []},
            "counterfactuals": [],
            "fallback": False,
        }
        res = retrieval.retrieve_role_multivector(
            ids, vecs, lookup, "ref", hyp, _fake_encode, cfg, hubness=None, instruction="change to a cat"
        )
        self.assertIn("s_r1", res)
        self.assertEqual(res["pool_ids"][0], "cat_match")
        self.assertEqual(res["s_role"], {})

        # Fallback uses instruction vector for SLERP branch cleanly
        hyp_fb = {"q_core": "sofa", "positives": ["sofa"], "fallback": True}
        res_fb = retrieval.retrieve_role_multivector(
            ids, vecs, lookup, "ref", hyp_fb, _fake_encode, cfg, hubness=None, instruction="cat"
        )
        self.assertEqual(res_fb["pool_ids"][0], "cat_match")

    def test_expand_real_i2i_per_anchor_max_vs_centroid_and_steering(self):
        # Two orthogonal anchors a1=[1,0,0,0] and a2=[0,1,0,0]; n_a2 sits right next to a2.
        # Centroid blurs into [0.707,0.707,0,0], favoring mid=[0.707,0.707,0,0] over n_a2.
        # per_anchor_max must rank n_a2 ahead of mid!
        ids = ["ref", "a1", "a2", "n_a2", "mid"]
        vecs = _unit_mat(
            [
                [0.0, 0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.99, 0.05, 0.0],
                [0.707, 0.707, 0.0, 0.0],
            ]
        )
        lookup = {k: i for i, k in enumerate(ids)}
        seen = {"a1", "a2"}
        ids_cent, _ = retrieval.expand_real_i2i(
            ids, vecs, lookup, "ref", ["a1", "a2"], [3.0, 1.0], seen, top_k=2, aggregate="centroid"
        )
        ids_max, _ = retrieval.expand_real_i2i(
            ids, vecs, lookup, "ref", ["a1", "a2"], [3.0, 1.0], seen, top_k=2, aggregate="per_anchor_max"
        )
        self.assertEqual(ids_cent[0], "mid")
        self.assertEqual(ids_max[0], "n_a2")

        # Semantic steering nudges anchor toward q_core_vec
        q_core_vec = _unit_mat([[0.0, 0.0, 0.0, 1.0]])[0]
        ids_steer, _ = retrieval.expand_real_i2i(
            ids,
            vecs,
            lookup,
            "ref",
            ["a1", "a2"],
            [1.0, 1.0],
            seen,
            top_k=2,
            q_core_vec=q_core_vec,
            beta_anchor=0.25,
            aggregate="per_anchor_max",
        )
        self.assertEqual(len(ids_steer), 2)
        self.assertNotIn("ref", ids_steer)

    def test_expand_contrastive_rocchio_avoids_hard_negs_and_r1_rescues(self):
        ids = ["ref", "neg1", "bad_cluster", "good_r1", "neutral"]
        vecs = _unit_mat(
            [
                [0.2, 0.0, 0.98, 0.0],   # ref
                [0.98, 0.0, 0.1, 0.0],   # neg1 (wrong direction)
                [0.96, 0.1, 0.1, 0.0],   # bad_cluster (near neg1)
                [0.0, 0.95, 0.3, 0.0],   # good_r1 (aligned with instr)
                [0.0, 0.0, 0.0, 1.0],    # neutral
            ]
        )
        lookup = {k: i for i, k in enumerate(ids)}
        q_core_wrong = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        instr_right = np.asarray([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        out_ids, _ = retrieval.expand_contrastive_rocchio(
            ids,
            vecs,
            lookup,
            "ref",
            q_core_wrong,
            instr_right,
            [],
            [],
            ["neg1"],
            {"neg1"},
            top_k=2,
            pos_weight=0.0,
            neg_weight=0.5,
            use_r1_branch=True,
        )
        self.assertEqual(out_ids[0], "good_r1")
        self.assertNotIn("neg1", out_ids)
        self.assertNotIn("ref", out_ids)

    def test_rank_tier1_zr_discontinuity_fix_and_z_clip(self):
        # c180 is inside s_r_map (rank #180 in Stage 2) but OUTSIDE cutoff_k=2;
        # c201 is outside s_r_map altogether. Both must receive identical z_r = 0.0!
        pool_ids = ["b1", "b2", "c180"]
        s_r_map = {"b1": 0.9, "b2": 0.8, "c180": 0.01}
        l_glob = {"b1": 1.0, "b2": 1.0, "c180": 2.0, "c201": 2.0}
        _, s1 = scoring.rank_tier1(pool_ids, s_r_map, l_glob, cutoff_k=2, w_r=0.25, z_clip=5.0, extra_ids=["c180", "c201"])
        self.assertAlmostEqual(s1["c180"], s1["c201"], places=10)

        # z_clip=5.0 preserves separation for a strong outlier above 3.0 std
        many = {f"d{i}": 0.0 for i in range(40)}
        many["gt_super"] = 10.0
        many["gt_good"] = 7.0
        _, s1_wide = scoring.rank_tier1(list(many.keys()), {}, many, cutoff_k=42, w_r=0.0, z_clip=5.0)
        self.assertGreater(s1_wide["gt_super"], s1_wide["gt_good"])

    def test_stage3_incremental_qid_cid_resume(self):
        class _CountingVLM:
            def __init__(self):
                self.calls = []

            def score_yesno_batch(self, items, **kwargs):
                self.calls.append(len(items))
                return [float(i) for i in range(len(items))]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            imgs = {}
            for name in ("r1", "c1", "c2", "c3", "c4"):
                p = root / f"{name}.png"
                Image.new("RGB", (16, 16), (10, 20, 30)).save(p)
                imgs[name] = ImageSpec(p)
            queries = [{"id": "q1", "reference": "r1", "instruction": "edit", "group": "circo"}]
            ds = Dataset("circo", "val", queries, {}, imgs, {"circo": list(imgs)})
            stage1 = {"q1": {"q_core": "target"}}
            pools = {"q1": ["c1", "c2", "c3", "c4"]}
            canonical = root / "stage3_global_logits.jsonl"
            shard_dir = root / ".shards"
            shard_dir.mkdir()
            shard1 = shard_dir / "stage3_global_logits_rank0.jsonl"

            vlm1 = _CountingVLM()
            cer_run._run_stage3_worker(ds, queries, stage1, pools, vlm1, shard1, config.make_config({"k1": 2}))
            self.assertEqual(vlm1.calls, [2])
            merged1 = cer_run._merge_stage_shards(canonical, shard_dir, "stage3_global_logits")
            self.assertEqual(set(merged1["q1"]["logits"].keys()), {"c1", "c2"})

            # Expand k1=2 -> k1=4: must score ONLY the 2 new candidates (c3, c4)
            vlm2 = _CountingVLM()
            shard2 = shard_dir / "stage3_global_logits_rank0.jsonl"
            cer_run._run_stage3_worker(
                ds, queries, stage1, pools, vlm2, shard2, config.make_config({"k1": 4}), canonical_map=merged1
            )
            self.assertEqual(vlm2.calls, [2])
            merged2 = cer_run._merge_stage_shards(canonical, shard_dir, "stage3_global_logits")
            self.assertEqual(set(merged2["q1"]["logits"].keys()), {"c1", "c2", "c3", "c4"})

    def test_lever2_3regime_2hop_and_component_ablation_report(self):
        class _ScriptedVLM:
            def score_yesno_batch(self, items, **kwargs):
                # Return high logit (2.5) for every newly expanded candidate so 2-hop triggers.
                return [2.5] * len(items)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            gids = ["r1", "a1", "n1", "n2", "n3", "n4", "neg1", "neg2"]
            vecs = _unit_mat(
                [
                    [0.0, 0.0, 1.0, 0.0],   # r1
                    [1.0, 0.0, 0.0, 0.0],   # a1
                    [0.98, 0.1, 0.0, 0.0],  # n1
                    [0.95, 0.2, 0.0, 0.0],  # n2
                    [0.1, 0.98, 0.0, 0.0],  # n3
                    [0.15, 0.95, 0.0, 0.0], # n4
                    [0.0, 0.0, 0.1, 0.99],  # neg1
                    [0.05, 0.0, 0.1, 0.99], # neg2
                ]
            )
            gallery = {}
            for gid in gids:
                p = root / f"{gid}.png"
                Image.new("RGB", (16, 16), (30, 40, 50)).save(p)
                gallery[gid] = ImageSpec(p)

            queries = [
                {"id": "q_high", "reference": "r1", "instruction": "cat", "group": "circo"},
                {"id": "q_mid", "reference": "r1", "instruction": "cat", "group": "circo"},
                {"id": "q_low", "reference": "r1", "instruction": "dog", "group": "circo"},
            ]
            labels = {
                "q_high": {"targets": ["n1"], "members": []},
                "q_mid": {"targets": ["n2"], "members": []},
                "q_low": {"targets": ["n3"], "members": []},
            }
            ds = Dataset("circo", "val", queries, labels, gallery, {"circo": gids})
            pools = {q["id"]: ["a1", "neg1", "neg2"] for q in queries}
            sr_maps = {q["id"]: {"a1": 0.9, "neg1": 0.5, "neg2": 0.4} for q in queries}
            stage1 = {q["id"]: {"q_core": q["instruction"]} for q in queries}
            stage3 = {
                "q_high": {"id": "q_high", "logits": {"a1": 2.2, "neg1": -2.0, "neg2": -1.5}},
                "q_mid": {"id": "q_mid", "logits": {"a1": 0.8, "neg1": -1.8, "neg2": -1.2}},
                "q_low": {"id": "q_low", "logits": {"a1": -0.5, "neg1": -2.5, "neg2": -2.0}},
            }
            cfg = config.make_config(
                {"k1": 3, "real_i2i_k": 2, "hybrid_i2i_k": 1, "hybrid_rocchio_k": 1, "low_expand_k": 2, "two_hop_k": 1}
            )
            out_l2 = root / "lever2_expansion_logits.jsonl"
            cer_run._run_lever2_worker(
                ds,
                queries,
                gids,
                vecs,
                None,
                stage1,
                pools,
                sr_maps,
                stage3,
                _ScriptedVLM(),
                out_l2,
                cfg,
                encode_texts=_fake_encode,
            )
            l2_map = cer_run._load_jsonl_map(out_l2)
            self.assertEqual(l2_map["q_high"]["mode"], "real_i2i")
            self.assertEqual(l2_map["q_mid"]["mode"], "hybrid")
            self.assertEqual(l2_map["q_low"]["mode"], "rocchio_neg")
            self.assertGreaterEqual(len(l2_map["q_mid"]["new_ids_2hop"]), 1)
            self.assertGreaterEqual(len(l2_map["q_low"]["new_ids_2hop"]), 1)

            # Write minimal cache and verify evaluate_cache + format_report
            np.savez_compressed(
                root / "stage2_pools.npz",
                qids=np.asarray([q["id"] for q in queries]),
                **{f"ids_{q['id']}": np.asarray(pools[q["id"]]) for q in queries},
                **{f"sr_{q['id']}": np.asarray([0.9, 0.5, 0.4], dtype=np.float32) for q in queries},
            )
            with (root / "stage3_global_logits.jsonl").open("w", encoding="utf-8") as f:
                for rec in stage3.values():
                    f.write(json.dumps(rec) + "\n")

            rep = scoring.evaluate_cache("circo", queries, labels, root, cfg, bootstrap=80)
            self.assertIsNotNone(rep["oracle_after_lever2"])
            self.assertEqual(rep["lever2_stats"]["modes"], {"hybrid": 1, "real_i2i": 1, "rocchio_neg": 1})
            names = [m["method"] for m in rep["methods"]]
            self.assertIn("Stage 2 (Hybrid Retrieval)", names)
            self.assertIn("+Lever 2 (Real-I2I only)", names)
            self.assertIn("+Lever 2 (Rocchio/Reflect)", names)
            self.assertIn("+Lever 2 (No 2-Hop)", names)
            self.assertIn("+Lever 2 (Full VARE)", names)
            text = scoring.format_report(rep)
            self.assertIn("Oracle after Lever 2", text)
            self.assertIn("Lever 2 Mode Breakdown", text)
            self.assertIn("R@1", text)


if __name__ == "__main__":
    unittest.main()
