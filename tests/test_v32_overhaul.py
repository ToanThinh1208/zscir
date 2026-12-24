"""Regression tests for ZSCIR v3.2: resilient schema, retry/fallback, telemetry, and metrics."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from baseline.clip_slerp import slerp
from zscir import demo, schema
from zscir import proposal_pipeline as pipeline
from zscir.authors import paired
from zscir.common import read, save_lines
from zscir.presentation.benchmark import pivot
from zscir.reports import _METRICS, _comparisons, _diagnostics, _figures, _groups, _means, _paired, posthoc


class SchemaV32Tests(unittest.TestCase):
    def test_extra_keys_and_surrounding_prose(self):
        raw = (
            'Here is the JSON result: '
            '{"q0":"A green car on the road","extra_note":"ignored","conditions":['
            '{"id":"c1","object":"car","attribute":"green","role":"add",'
            '"evidence":"make the car green","positive":"a car painted green","negative":"a car painted red"}'
            ']} Hope this helps!'
        )
        q0, conds, diag = schema.parse_initial_detailed(raw, "make the car green.")
        self.assertEqual(q0, "A green car on the road")
        self.assertEqual(len(conds), 1)
        self.assertEqual(conds[0]["positive"], "a car painted green")
        self.assertEqual(diag["extra_top_keys"], ["extra_note"])
        self.assertEqual(diag["valid_pairs"], 1)

    def test_duplicate_ids_repaired_without_losing_q0(self):
        raw = json.dumps(
            {
                "q0": "A person in a blue jacket with a hat",
                "conditions": [
                    {
                        "id": "c1",
                        "object": "jacket",
                        "attribute": "blue",
                        "role": "add",
                        "evidence": "blue jacket",
                        "positive": "blue jacket",
                        "negative": "red jacket",
                    },
                    {
                        "id": "c1",
                        "object": "hat",
                        "attribute": "present",
                        "role": "add",
                        "evidence": "a hat",
                        "positive": "the hat on head",
                        "negative": "no hat on head",
                    },
                ],
            }
        )
        q0, conds, diag = schema.parse_initial_detailed(raw, "add a blue jacket and a hat")
        self.assertEqual(q0, "A person in a blue jacket with a hat")
        self.assertEqual(len({c["id"] for c in conds}), 2)
        self.assertEqual(diag["deduped_ids"], 1)

    def test_pair_handles_articles_midphrase_and_plurals(self):
        # Articles
        p1 = schema._pair({"positive": "a dog sitting", "negative": "the dog standing"}, "dog")
        self.assertEqual(p1, ("a dog sitting", "the dog standing"))
        # Mid-phrase subject with common suffix
        p2 = schema._pair(
            {"positive": "green car on road", "negative": "black car on road"}, "car"
        )
        self.assertEqual(p2, ("green car on road", "black car on road"))
        # Singular / plural
        p3 = schema._pair(
            {"positive": "two people walking", "negative": "one person walking"}, "person"
        )
        self.assertEqual(p3, ("two people walking", "one person walking"))
        # Still rejects different subjects and multi-clause
        self.assertEqual(
            schema._pair({"positive": "blue background", "negative": "red foreground"}, "background"),
            (None, None),
        )
        self.assertEqual(
            schema._pair(
                {"positive": "blue background", "negative": "red and striped background"},
                "background",
            ),
            (None, None),
        )

    def test_pair_handles_head_noun_and_abstract_subjects(self):
        # Multi-word head noun fallback
        self.assertEqual(
            schema._pair(
                {"positive": "stone-colored hydrant", "negative": "yellow hydrant"},
                "fire hydrant",
            ),
            ("stone-colored hydrant", "yellow hydrant"),
        )
        # Must NOT match non-head adjective
        self.assertEqual(
            schema._pair({"positive": "blue car", "negative": "blue truck"}, "blue car"),
            (None, None),
        )
        # Abstract scene/property subjects with concrete shared noun frame
        for subj, pos, neg in (
            ("color", "photo in color", "photo in grayscale"),
            ("image brightness", "darker image", "brighter image"),
            ("viewpoint", "side view", "front view"),
            ("location", "riders in shallow water", "riders in deep water"),
        ):
            self.assertEqual(schema._pair({"positive": pos, "negative": neg}, subj), (pos, neg), subj)
        # Abstract subject without concrete shared noun must be rejected
        self.assertEqual(
            schema._pair({"positive": "in the shallows", "negative": "in deep water"}, "location"),
            (None, None),
        )

    def test_parse_conditions_only_variants(self):
        item = {
            "id": "c1",
            "object": "bus",
            "attribute": "stopped",
            "role": "add",
            "evidence": "is stopped",
            "positive": "stopped bus",
            "negative": "moving bus",
        }
        instr = "has the same color, is in a congested street and is stopped"
        # Wrapped in prose + markdown fence
        raw_obj = 'Result:\n```json\n' + json.dumps({"conditions": [item], "note": "x"}) + "\n```"
        conds, diag = schema.parse_conditions_only(raw_obj, instr)
        self.assertEqual(len(conds), 1)
        self.assertEqual(conds[0]["positive"], "stopped bus")
        self.assertEqual(diag["extra_top_keys"], ["note"])
        self.assertEqual(diag["valid_pairs"], 1)
        # Bare JSON list
        conds_list, diag_list = schema.parse_conditions_only(json.dumps([item]), instr)
        self.assertEqual(len(conds_list), 1)
        self.assertEqual(diag_list["extra_top_keys"], [])
        # Missing conditions key
        conds_miss, diag_miss = schema.parse_conditions_only('{"other": 1}', instr)
        self.assertEqual(conds_miss, [])
        self.assertTrue(diag_miss["missing_conditions_list"])

    def test_circo_173_grounding_and_secondary_fallback(self):
        raw = json.dumps(
            {
                "q0": "A black dog in the snow.",
                "conditions": [
                    {
                        "id": "c1",
                        "object": "snow",
                        "attribute": "present",
                        "role": "add",
                        "evidence": "add snow to the scene",
                    },
                    {
                        "id": "c2",
                        "object": "dog",
                        "attribute": "black",
                        "role": "add",
                        "evidence": "replace the golden retriever with a black dog",
                    },
                    {
                        "id": "c3",
                        "object": "dog",
                        "attribute": "black",
                        "role": "add",
                        "evidence": "black dog in scene",
                    },
                ],
            }
        )
        _, conds, diag = schema.parse_initial_detailed(raw, "has a black dog and snow")
        self.assertEqual(len(conds), 3)
        self.assertEqual(diag["dropped_evidence"], 0)
        self.assertGreaterEqual(diag["grounded_fuzzy"], 1)

    def test_parse_rewrite_and_verdict_hardened(self):
        self.assertEqual(
            schema.parse_rewrite('Answer:\n```json\n{"q1": "A blue car"}\n``` Done.'),
            "A blue car",
        )
        with self.assertRaises(ValueError):
            schema.parse_rewrite('{"q1":"a","q1":"b"}')

        conds = [{"id": "c1"}, {"id": "c2"}]
        self.assertEqual(
            schema.parse_verdict(
                'Result: {"verdicts":{"c1":"PASS","c2":" Unclear "}}', conds
            ),
            {"c1": "pass", "c2": "unclear"},
        )
        with self.assertRaises(ValueError):
            schema.parse_verdict('{"verdicts":{"c1":"pass"}}', conds)

    def test_attribute_null_defaults_and_conditions_only_fallbacks(self):
        raw = json.dumps(
            {
                "q0": "A black dog in the snow.",
                "conditions": [
                    {
                        "id": "c1",
                        "object": "snow",
                        "attribute": None,
                        "role": "add",
                        "evidence": "snow",
                    },
                    {
                        "id": "c2",
                        "object": "cars",
                        "attribute": "   ",
                        "role": "remove",
                        "evidence": "no cars",
                    },
                ],
            }
        )
        _, conds, diag = schema.parse_initial_detailed(raw, "has a black dog, snow, and no cars")
        self.assertEqual([c["attribute"] for c in conds], ["present", "absent"])
        self.assertEqual(diag["dropped_fields"], 0)

        # Single condition dict and "requirements" list fallback in parse_conditions_only
        single_raw = json.dumps(
            {"id": "c1", "object": "snow", "role": "add", "evidence": "snow"}
        )
        s_conds, s_diag = schema.parse_conditions_only(single_raw, "has snow")
        self.assertEqual(len(s_conds), 1)
        self.assertEqual(s_conds[0]["attribute"], "present")
        self.assertFalse(s_diag["missing_conditions_list"])

        req_raw = json.dumps(
            {"requirements": [{"object": "cars", "role": "remove", "evidence": "no cars"}]}
        )
        r_conds, r_diag = schema.parse_conditions_only(req_raw, "no cars")
        self.assertEqual(len(r_conds), 1)
        self.assertEqual(r_conds[0]["attribute"], "absent")
        self.assertFalse(r_diag["missing_conditions_list"])

    def test_circo_subjectless_evidence_grounding(self):
        cases = [
            (
                "are in the same number and in the shallows",
                [
                    ("c1", "birds", "same number", "keep", "birds are in the same number"),
                    ("c2", "birds", "shallow water", "add", "in the shallow water"),
                ],
            ),
            (
                "is on a windowsill, is transparent and there are trees in the background",
                [
                    ("c1", "vase", "on windowsill", "add", "vase is on a windowsill"),
                ],
            ),
            (
                "has two of them and they are vertical",
                [
                    ("c1", "bottles", "count two", "add", "two bottles"),
                ],
            ),
            (
                "is wearing a hat and the picture is shot in color",
                [
                    ("c1", "man", "hat", "add", "the man is wearing a hat"),
                    ("c2", "photo", "color", "add", "color photo"),
                ],
            ),
            (
                "has a different color and the photo shows no people and is taken outdoors",
                [
                    ("c1", "people", "absent", "remove", "without people"),
                ],
            ),
        ]
        total_fuzzy = 0
        for instruction, items in cases:
            raw = json.dumps(
                {
                    "q0": "A target image matching the edit.",
                    "conditions": [
                        {
                            "id": cid,
                            "object": obj,
                            "attribute": attr,
                            "role": role,
                            "evidence": ev,
                            "positive": None,
                            "negative": None,
                        }
                        for cid, obj, attr, role, ev in items
                    ],
                }
            )
            _, conds, diag = schema.parse_initial_detailed(raw, instruction)
            self.assertEqual(len(conds), len(items), instruction)
            self.assertEqual(diag["dropped_evidence"], 0, instruction)
            total_fuzzy += diag["grounded_fuzzy"]
        self.assertGreater(total_fuzzy, 0)

    def test_hallucinated_evidence_still_rejected(self):
        raw = json.dumps(
            {
                "q0": "A green car on the road.",
                "conditions": [
                    {
                        "id": "c1",
                        "object": "car",
                        "attribute": "green",
                        "role": "add",
                        "evidence": "guessed",
                        "positive": None,
                        "negative": None,
                    },
                    {
                        "id": "c2",
                        "object": "car",
                        "attribute": "shiny",
                        "role": "add",
                        "evidence": "car is shiny",
                        "positive": None,
                        "negative": None,
                    },
                ],
            }
        )
        _, conds, diag = schema.parse_initial_detailed(raw, "make the car green")
        self.assertEqual(conds, [])
        self.assertEqual(diag["dropped_evidence"], 2)

    def test_role_synonyms_normalized(self):
        raw = json.dumps(
            {
                "q0": "A blue car without roof rack and same wheels.",
                "conditions": [
                    {
                        "id": "c1",
                        "object": "car",
                        "attribute": "blue",
                        "role": "change",
                        "evidence": "blue car",
                    },
                    {
                        "id": "c2",
                        "object": "wheels",
                        "attribute": "same",
                        "role": "preserve",
                        "evidence": "same wheels",
                    },
                    {
                        "id": "c3",
                        "object": "roof rack",
                        "attribute": "absent",
                        "role": "delete",
                        "evidence": "no roof rack",
                    },
                    {
                        "id": "c4",
                        "object": "car",
                        "attribute": "blue",
                        "role": "invalid_role",
                        "evidence": "blue car",
                    },
                ],
            }
        )
        _, conds, diag = schema.parse_initial_detailed(
            raw, "change to a blue car, preserve same wheels, no roof rack"
        )
        self.assertEqual([c["role"] for c in conds], ["add", "keep", "remove"])
        self.assertEqual(diag["mapped_role"], 3)
        self.assertEqual(diag["dropped_role"], 1)


class EngineV32Tests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.out = Path(self._tmp.name)
        self.ctx = pipeline.setup_run(output_dir=self.out, bootstrap=50, random_seeds=2)
        pipeline.lock_data(self.ctx)
        pipeline.build_evidence(self.ctx)

    def test_keeps_q0_when_conditions_empty(self):
        q = self.ctx.data.queries[0]
        session = self.ctx.session(q)
        with patch.object(
            self.ctx.model, "generate", return_value='{"q0":"A blue jacket outdoors","conditions":[]}'
        ):
            session.initial()
        self.assertEqual(session.evidence["q0"], "A blue jacket outdoors")
        self.assertEqual(session.evidence["error"], "empty")
        self.assertEqual(session.evidence["error_details"]["initial"]["reason"], "no_conditions")

    def test_retries_initial_conditions_when_initial_omits_conditions(self):
        q = self.ctx.data.queries[0]
        session = self.ctx.session(q)
        calls = []

        def fake_gen(task, images, **fields):
            calls.append(task)
            if task == "initial":
                return '{"q0":"A yellow school bus in a congested street, stopped."}'
            self.assertEqual(task, "initial_conditions")
            self.assertEqual(fields["q0"], "A yellow school bus in a congested street, stopped.")
            return json.dumps(
                {
                    "conditions": [
                        {
                            "id": "c1",
                            "object": "hat",
                            "attribute": "white",
                            "role": "keep",
                            "evidence": "white hat",
                            "positive": "white hat",
                            "negative": "black hat",
                        }
                    ]
                }
            )

        with patch.object(self.ctx.model, "generate", side_effect=fake_gen):
            session.initial()
        self.assertEqual(calls, ["initial", "initial_conditions"])
        self.assertEqual(session.evidence["error"], "")
        self.assertTrue(session.evidence["initial_retried"])
        self.assertGreaterEqual(len(session.evidence["conditions"]), 1)
        self.assertTrue(session.evidence["parse_diagnostics"]["retried_conditions"])
        self.assertTrue(session.evidence["parse_diagnostics"]["initial_missing_conditions_list"])

    def test_initial_conditions_retry_failure_still_preserves_q0(self):
        q = self.ctx.data.queries[0]
        session = self.ctx.session(q)

        def fake_gen(task, images, **fields):
            if task == "initial":
                return '{"q0":"A blue jacket outdoors"}'
            return "not json"

        with patch.object(self.ctx.model, "generate", side_effect=fake_gen):
            session.initial()
        self.assertEqual(session.evidence["q0"], "A blue jacket outdoors")
        self.assertEqual(session.evidence["error"], "empty")
        self.assertEqual(session.evidence["error_details"]["initial"]["reason"], "no_conditions")
        self.assertEqual(session.evidence["error_details"]["initial"]["retry"], "failed:ValueError")

    def test_retries_initial_q0_on_truncated_json(self):
        q = self.ctx.data.queries[0]
        session = self.ctx.session(q)
        calls = []

        def fake_gen(task, images, **fields):
            calls.append(task)
            if task == "initial":
                return '{"q0":"A cut off...'
            return '{"q0":"Recovered visual caption"}'

        with patch.object(self.ctx.model, "generate", side_effect=fake_gen):
            session.initial()
        self.assertEqual(calls, ["initial", "initial_q0"])
        self.assertEqual(session.evidence["q0"], "Recovered visual caption")
        self.assertEqual(session.evidence["error"], "empty")
        self.assertTrue(session.evidence["initial_retried"])

    def test_r1_slerp_fallback_on_total_initial_failure(self):
        q = self.ctx.data.queries[0]
        session = self.ctx.session(q)
        with patch.object(self.ctx.model, "generate", return_value="not JSON"):
            session.initial()
        self.assertEqual(session.evidence["error"], "initial")
        t_instr = self.ctx.model.encode_texts([q["instruction"]])[0]
        expected_t0 = slerp(session.ref_vector, t_instr, 0.9).astype(np.float32)
        np.testing.assert_allclose(session.scores["t0"], expected_t0, atol=1e-5)


class ReportsV32Tests(unittest.TestCase):
    def _synthetic_records(self, dataset: str, groups_map: dict[str, list[tuple[str, str]]]):
        metric_names = _METRICS[dataset]
        rows, candidates = [], []
        for g, items in groups_map.items():
            for qid, ref in items:
                candidates.append(
                    {
                        "id": qid,
                        "K": 2,
                        "D": 1,
                        "conditions": [{"id": "c1", "role": "add"}],
                        "error": "",
                        "failures": {},
                    }
                )
                for m, delta in (("P", 0.1), ("B4", 0.0), ("B0", 0.05), ("B1", 0.02)):
                    m_scores = {k: 0.4 + delta for k in metric_names}
                    m_scores.setdefault("R@1", 0.2 + delta)
                    rows.append(
                        {
                            "id": qid,
                            "method": m,
                            "seed": 17,
                            "dataset": dataset,
                            "split": "val",
                            "protocol": "p",
                            "reference": ref,
                            "group": g,
                            "error": "",
                            "top": "t1" if m == "P" else "t0",
                            "M": "m1" if m == "P" else "m0",
                            "calls": 2,
                            "images": 4,
                            "M_hit": m == "P",
                            "A_hit": False,
                            "endpoint_hit": False,
                            "target_in_M": True,
                            "metrics": m_scores,
                        }
                    )
        return rows, candidates

    def test_genecis_macro_row_and_benchmark_pivot(self):
        cfg = {"dataset": "genecis", "mode": "full", "split": "val", "seed": 17, "bootstrap": 200}
        groups_map = {
            g: [(f"{g}-{i}", f"ref-{g}-{i}") for i in range(4)]
            for g in ("focus_attribute", "change_attribute", "focus_object", "change_object")
        }
        rows, cands = self._synthetic_records("genecis", groups_map)
        evidence, data = _paired(cfg, rows, cands)
        groups = _groups(cfg, data)
        main = _means(cfg, data, groups, {})
        self.assertTrue(any(r["group"] == "macro" for r in main))
        df = pd.DataFrame(main)
        wide = pivot(df, cfg)
        self.assertIn("Avg@1", wide.columns)
        h1, abl = _comparisons(cfg, data, evidence, groups)
        self.assertTrue(any(r["group"] == "macro" for r in h1))
        self.assertTrue(any(r["group"] == "macro" for r in abl))

    def test_circo_primary_metric_in_h1_diagnostics_and_posthoc(self):
        cfg = {"dataset": "circo", "mode": "full", "split": "val", "seed": 17, "bootstrap": 200}
        rows, cands = self._synthetic_records("circo", {"circo": [("q1", "r1"), ("q2", "r2")]})
        evidence, data = _paired(cfg, rows, cands)
        groups = _groups(cfg, data)
        h1, _ = _comparisons(cfg, data, evidence, groups)
        self.assertEqual(h1[0]["primary_metric"], "mAP@5")
        self.assertAlmostEqual(h1[0]["primary_delta"], 0.1)
        diag = _diagnostics(cfg, data, evidence, groups)
        self.assertEqual(diag[0]["n_queries"], 2)
        self.assertEqual(diag[0]["P_diff_B4_M"], 2)
        self.assertEqual(diag[0]["rewrite_regressed"], 2)
        with tempfile.TemporaryDirectory() as tmp:
            posthoc(Path(tmp), cfg, rows, cands)
            err_df = pd.read_csv(Path(tmp) / "posthoc/errors.csv")
            self.assertIn("primary_metric", err_df.columns)
            self.assertEqual(set(err_df["primary_metric"]), {"mAP@5"})
            self.assertEqual(set(err_df["reason"]), {"correct"})
            sub_df = pd.read_csv(Path(tmp) / "posthoc/subgroups.csv")
            self.assertIn("P_primary", sub_df.columns)

    def test_fig_quality_cost_uses_single_macro_group(self):
        with tempfile.TemporaryDirectory() as tmp:
            main = [
                {"group": "dress", "method": "P", "timing_source": "live", "seconds": 1.0, "metric": "R@10", "R@10": 0.4},
                {"group": "shirt", "method": "P", "timing_source": "live", "seconds": 1.0, "metric": "R@10", "R@10": 0.5},
                {"group": "toptee", "method": "P", "timing_source": "live", "seconds": 1.0, "metric": "R@10", "R@10": 0.6},
                {"group": "macro", "method": "P", "timing_source": "live", "seconds": 1.0, "metric": "R@10", "R@10": 0.5},
            ]
            h1 = [{"scope": "all", "K_ge2": 1, "changed_M": 1, "changed_top": 0, "fixed": 0, "broken": 0}]
            _figures(Path(tmp), h1, main, simulated=False)
            self.assertTrue((Path(tmp) / "fig_quality_cost.png").is_file())

    def test_authors_paired_emits_macro_for_fashioniq(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = {"dataset": "fashioniq", "mode": "full", "split": "val", "seed": 17, "bootstrap": 100}
            qs, labels, pools = [], [], {}
            scored = []
            for g in ("dress", "shirt", "toptee"):
                pools[g] = [f"{g}_ref", f"{g}_t", f"{g}_d"]
                qs.append({"id": g, "reference": f"{g}_ref", "instruction": "edit", "group": g})
                labels.append({"id": g, "targets": [f"{g}_t"], "members": []})
                scored.append({"id": g, "method": "P", "metrics": {"R@1": 1.0, "R@10": 1.0, "R@50": 1.0}})
            for sub in ("lock", "replay"):
                (root / sub).mkdir()
            save_lines(root / "lock/queries.jsonl", qs)
            save_lines(root / "lock/labels.jsonl", labels)
            (root / "lock/pools.json").write_text(json.dumps(pools), encoding="utf-8")
            ext_path = root / "ext.jsonl"
            save_lines(
                ext_path,
                [
                    {"id": g, "reference": f"{g}_ref", "ranking": [f"{g}_d", f"{g}_t"]}
                    for g in ("dress", "shirt", "toptee")
                ],
            )
            ctx = type("Ctx", (), {"root": root, "cfg": cfg})()
            with patch("zscir.authors._scored", return_value=(scored, [])):
                out = list(paired(ctx, ext_path))
            aggs = {r["aggregation"] for r in out}
            self.assertEqual(aggs, {"micro", "macro"})


if __name__ == "__main__":
    unittest.main()
