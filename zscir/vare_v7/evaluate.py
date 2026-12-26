"""Strict separation between labeled evaluation (metrics/bootstrap CI) and unlabeled test export."""

from __future__ import annotations

import json
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from zscir.common import atomic, table
from zscir.data import (
    ImageSpec,
    InferenceDataset,
    expect_count,
    image_id,
    read_json,
    relative_path,
    sample_smoke_queries,
)
from zscir.metrics import cluster_draws, metrics

_METRICS_BY_DATASET: dict[str, tuple[str, ...]] = {
    "circo": ("mAP@5", "mAP@10", "mAP@25", "mAP@50", "R@1"),
    "cirr": ("R@1", "R@5", "R@10", "R@50", "subset@1", "subset@2", "subset@3"),
    "fashioniq": ("R@10", "R@50", "R@1"),
    "genecis": ("R@1", "R@2", "R@3"),
}
_PRIMARY_METRIC: dict[str, str] = {
    "circo": "mAP@5",
    "cirr": "R@1",
    "fashioniq": "R@10",
    "genecis": "R@1",
}
_EXPECTED_GROUPS: dict[str, tuple[str, ...]] = {
    "fashioniq": ("dress", "shirt", "toptee"),
    "genecis": ("focus_attribute", "change_attribute", "focus_object", "change_object"),
}


def load_circo_test_split(
    data_dir: Path | str,
    *,
    mode: str = "full",
    smoke_limit: int = 10,
    seed: int = 17,
    strict: bool = True,
    reuse_full_gallery: bool = True,
) -> InferenceDataset:
    """Load CIRCO `annotations/test.json` as an unlabeled `InferenceDataset` without touching `zscir/circo.py`.

    Deliberately ignores `shared_concept` to match the zero-shot protocol of `zscir/circo.py`.
    """
    root = Path(data_dir)
    rows = read_json(root / "annotations" / "test.json")
    coco = root / "COCO2017_unlabeled"
    if not coco.is_dir():
        coco = root
    images = read_json(coco / "annotations" / "image_info_unlabeled2017.json")["images"]
    if strict:
        expect_count("CIRCO test queries", len(rows), 800)
        expect_count("COCO unlabeled images", len(images), 123403)

    gallery: dict[str, ImageSpec] = {}
    for info in images:
        iid = image_id(info["id"])
        if iid in gallery:
            raise ValueError(f"Duplicate COCO ID {iid}")
        gallery[iid] = ImageSpec(coco / "unlabeled2017" / relative_path(info["file_name"]))

    queries: list[dict[str, Any]] = []
    seen_qids: set[str] = set()
    for row in rows:
        qid = image_id(row["id"])
        if qid in seen_qids:
            raise ValueError(f"Duplicate CIRCO test query ID {qid}")
        seen_qids.add(qid)
        ref_id = image_id(row["reference_img_id"])
        if ref_id not in gallery:
            raise ValueError(f"Missing reference image {ref_id} for CIRCO test query {qid}")
        # Explicitly ignore `shared_concept` (and any unexpected label field).
        queries.append(
            {
                "id": qid,
                "reference": ref_id,
                "instruction": row["relative_caption"],
                "group": "circo",
            }
        )
    queries.sort(key=lambda q: q["id"])

    if mode == "smoke":
        import random

        queries = sample_smoke_queries(queries, None, seed, limit=smoke_limit)
        if not reuse_full_gallery:
            required = sorted({q["reference"] for q in queries})
            extras = sorted(set(gallery) - set(required))
            random.Random(seed).shuffle(extras)
            keep = set(required) | set(extras[: max(0, 200 - len(required))])
            gallery = {k: v for k, v in gallery.items() if k in keep}
        split_name = "test_smoke"
    elif mode == "full":
        split_name = "test"
    else:
        raise ValueError(f"Unsupported CIRCO test mode: {mode!r}")

    gallery = dict(sorted(gallery.items()))
    members_by_id = {q["id"]: [] for q in queries}
    return InferenceDataset("circo", split_name, queries, gallery, {"circo": sorted(gallery)}, members_by_id)


def export_circo_test(
    dataset: InferenceDataset,
    rankings: Mapping[str, Sequence[str]],
    out_dir: Path | str,
    *,
    strict: bool = True,
    make_zip: bool = True,
    max_bytes: int = 5 * 1024 * 1024,
) -> dict[str, Path]:
    """Export CIRCO test submission JSON (`{"0": [50 int COCO IDs], ...}`) and optional Codabench ZIP."""
    if not isinstance(dataset, InferenceDataset) or dataset.name != "circo":
        raise ValueError("export_circo_test requires a CIRCO InferenceDataset")
    expected_ids = {str(q["id"]) for q in dataset.queries}
    if strict:
        expect_count("CIRCO test export queries", len(expected_ids), 800)
    actual_ids = {str(k) for k in rankings.keys()}
    if actual_ids != expected_ids:
        missing = sorted(expected_ids - actual_ids)[:5]
        extra = sorted(actual_ids - expected_ids)[:5]
        raise ValueError(f"CIRCO test ranking keys mismatch (missing={missing}, extra={extra})")

    gallery_ids = set(dataset.gallery.keys())
    top_k = 50
    payload: dict[str, list[int]] = {}
    for q in sorted(dataset.queries, key=lambda r: (int(r["id"]) if str(r["id"]).isdigit() else 0, str(r["id"]))):
        qid = str(q["id"])
        ref = str(q["reference"])
        cleaned: list[int] = []
        seen: set[str] = set()
        for raw_cid in rankings[qid]:
            cid = str(raw_cid)
            if cid == ref or cid in seen:
                continue
            if cid not in gallery_ids:
                raise ValueError(f"Unknown COCO image ID {cid!r} in CIRCO test ranking for query {qid}")
            seen.add(cid)
            try:
                cleaned.append(int(cid))
            except ValueError as exc:
                raise ValueError(f"Non-integer COCO image ID {cid!r} for query {qid}") from exc
            if len(cleaned) == top_k:
                break
        if len(cleaned) != top_k:
            raise ValueError(f"CIRCO test query {qid} expected {top_k} unique predictions, got {len(cleaned)}")
        payload[qid] = cleaned

    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    if len(encoded) > max_bytes:
        raise ValueError(f"CIRCO test submission exceeds size limit ({len(encoded)} > {max_bytes} bytes)")

    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    json_path = dest / "circo_test_predictions.json"
    with atomic(json_path, binary=True) as f:
        f.write(encoded)

    out: dict[str, Path] = {"json": json_path}
    if make_zip:
        zip_path = dest / "circo_test_submission.zip"
        tmp_zip = dest / "circo_test_submission.tmp.zip"
        tmp_zip.unlink(missing_ok=True)
        try:
            with zipfile.ZipFile(tmp_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.writestr("submission.json", encoded)
            with zipfile.ZipFile(tmp_zip, mode="r") as check_zf:
                bad = check_zf.testzip()
                if bad is not None:
                    raise zipfile.BadZipFile(f"Corrupt submission ZIP member: {bad}")
            tmp_zip.replace(zip_path)
            out["zip"] = zip_path
        except BaseException:
            tmp_zip.unlink(missing_ok=True)
            raise
    return out


def export_locked_predictions(
    dataset_name: str,
    split: str,
    rankings: Mapping[str, Sequence[str]],
    out_dir: Path | str,
    *,
    top_k: int = 50,
) -> Path:
    """Write locked top-K predictions for labeled or unlabeled evaluation runs."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    out_path = dest / f"{dataset_name}_{split}_predictions.json"
    payload = {str(qid): [str(cid) for cid in ranks[:top_k]] for qid, ranks in sorted(rankings.items())}
    encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    with atomic(out_path, binary=True) as f:
        f.write(encoded)
    return out_path


def score_labeled_predictions(
    dataset_name: str,
    queries: list[dict[str, Any]],
    labels: Mapping[str, dict[str, Any]] | None,
    rankings_by_method: Mapping[str, Mapping[str, Sequence[str]]],
    *,
    control_method: str = "v61_k80",
    seed: int = 17,
    bootstrap: int = 10000,
    budgets_by_method: Mapping[str, Mapping[str, float]] | None = None,
) -> dict[str, Any]:
    """Score labeled predictions (0-100 scale) with reference-clustered paired bootstrap CI.

    Strictly refuses unlabeled splits (raises `ValueError` instead of fabricating metrics).
    """
    if not labels:
        raise ValueError("Cannot score an unlabeled split (labels missing or empty); use exporter instead.")
    if dataset_name not in _METRICS_BY_DATASET:
        raise ValueError(f"Unsupported dataset: {dataset_name!r}")
    if not rankings_by_method:
        raise ValueError("rankings_by_method is empty")

    metric_names = _METRICS_BY_DATASET[dataset_name]
    primary = _PRIMARY_METRIC[dataset_name]
    q_by_id = {str(q["id"]): q for q in queries}
    qids = sorted(qid for qid in q_by_id if qid in labels)
    if not qids:
        raise ValueError("No overlapping query IDs between queries and labels")

    methods = list(rankings_by_method.keys())
    for m in methods:
        missing = sorted(set(qids) - {str(k) for k in rankings_by_method[m].keys()})
        if missing:
            raise ValueError(f"Method {m!r} missing {len(missing)} query predictions, e.g. {missing[:5]}")

    groups_map: dict[str, list[str]] = defaultdict(list)
    for qid in qids:
        g = str(q_by_id[qid]["group"]) if dataset_name in ("fashioniq", "genecis") else "all"
        groups_map[g].append(qid)
    groups = dict(sorted(groups_map.items()))

    expected_groups = _EXPECTED_GROUPS.get(dataset_name)
    can_macro = expected_groups is not None and set(expected_groups).issubset(groups.keys())

    # Precompute per-query metrics matrix per method.
    per_q_scores: dict[str, dict[str, dict[str, float]]] = {m: {} for m in methods}
    for m in methods:
        rmap = {str(k): list(v) for k, v in rankings_by_method[m].items()}
        for qid in qids:
            per_q_scores[m][qid] = metrics(dataset_name, rmap[qid], labels[qid])

    metrics_rows: list[dict[str, Any]] = []
    paired_ci_rows: list[dict[str, Any]] = []
    has_control = control_method in rankings_by_method

    def _emit_group_stats(
        group_name: str,
        group_qids: list[str],
        group_draws_by_method: dict[str, np.ndarray] | None,
        per_method_means: dict[str, dict[str, float]],
    ) -> None:
        for m in methods:
            row: dict[str, Any] = {
                "dataset": dataset_name,
                "group": group_name,
                "method": m,
                "n": len(group_qids),
            }
            for mk in metric_names:
                row[mk] = round(per_method_means[m][mk] * 100.0, 6)
            metrics_rows.append(row)

            if has_control and m != control_method and group_draws_by_method is not None:
                draws = group_draws_by_method[m]
                ci_low, ci_high = np.quantile(draws, [0.025, 0.975])
                if group_name == "macro":
                    # Macro delta equals mean of group deltas; counts sum across groups.
                    all_diffs = [
                        per_q_scores[m][qid][primary] - per_q_scores[control_method][qid][primary]
                        for qid in group_qids
                    ]
                    delta_pp = float(
                        np.mean(
                            [
                                np.mean(
                                    [
                                        per_q_scores[m][q][primary] - per_q_scores[control_method][q][primary]
                                        for q in groups[g]
                                    ]
                                )
                                for g in expected_groups  # type: ignore[union-attr]
                            ]
                        )
                    ) * 100.0
                else:
                    all_diffs = [
                        per_q_scores[m][qid][primary] - per_q_scores[control_method][qid][primary]
                        for qid in group_qids
                    ]
                    delta_pp = float(np.mean(all_diffs)) * 100.0
                better = sum(1 for d in all_diffs if d > 1e-12)
                worse = sum(1 for d in all_diffs if d < -1e-12)
                tied = len(all_diffs) - better - worse
                paired_ci_rows.append(
                    {
                        "dataset": dataset_name,
                        "group": group_name,
                        "method": m,
                        "control": control_method,
                        "metric": primary,
                        "n": len(group_qids),
                        "delta_pp": round(delta_pp, 6),
                        "ci_low_pp": round(float(ci_low) * 100.0, 6),
                        "ci_high_pp": round(float(ci_high) * 100.0, 6),
                        "better": better,
                        "worse": worse,
                        "tied": tied,
                        "bootstrap": int(bootstrap),
                        "seed": int(seed),
                    }
                )

    group_draws_store: dict[str, dict[str, np.ndarray]] = {}
    group_means_store: dict[str, dict[str, dict[str, float]]] = {}

    for g_idx, (g_name, g_qids) in enumerate(groups.items()):
        per_m_means: dict[str, dict[str, float]] = {}
        for m in methods:
            per_m_means[m] = {
                mk: float(np.mean([per_q_scores[m][qid][mk] for qid in g_qids])) for mk in metric_names
            }
        group_means_store[g_name] = per_m_means

        g_draws: dict[str, np.ndarray] | None = None
        if has_control:
            g_draws = {}
            refs = [q_by_id[qid]["reference"] for qid in g_qids]
            diff_methods = [m for m in methods if m != control_method]
            if diff_methods:
                diff_mat = np.column_stack(
                    [
                        np.array(
                            [
                                per_q_scores[m][qid][primary] - per_q_scores[control_method][qid][primary]
                                for qid in g_qids
                            ],
                            dtype=np.float64,
                        )
                        for m in diff_methods
                    ]
                )
                # Shared bootstrap draws per group keep paired deltas comparable across methods.
                draws_mat = cluster_draws(diff_mat, refs, seed=int(seed) + g_idx, bootstrap=int(bootstrap))
                for col, m in enumerate(diff_methods):
                    g_draws[m] = draws_mat[:, col]
            group_draws_store[g_name] = g_draws

        _emit_group_stats(g_name, g_qids, g_draws, per_m_means)

    if can_macro and expected_groups is not None:
        macro_means: dict[str, dict[str, float]] = {
            m: {
                mk: float(np.mean([group_means_store[g][m][mk] for g in expected_groups]))
                for mk in metric_names
            }
            for m in methods
        }
        macro_draws: dict[str, np.ndarray] | None = None
        if has_control:
            macro_draws = {}
            for m in methods:
                if m == control_method:
                    continue
                macro_draws[m] = np.mean([group_draws_store[g][m] for g in expected_groups], axis=0)
        macro_qids = [qid for g in expected_groups for qid in groups[g]]
        _emit_group_stats("macro", macro_qids, macro_draws, macro_means)

    budget_rows: list[dict[str, Any]] = []
    if budgets_by_method:
        for m in methods:
            if m in budgets_by_method:
                row = {"dataset": dataset_name, "method": m, **dict(budgets_by_method[m])}
                budget_rows.append(row)

    return {
        "dataset": dataset_name,
        "primary_metric": primary,
        "control_method": control_method if has_control else None,
        "macro_computed": bool(can_macro),
        "metrics_rows": metrics_rows,
        "paired_ci_rows": paired_ci_rows,
        "budget_rows": budget_rows,
    }


def write_evaluation_bundle(
    run_dir: Path | str,
    *,
    metrics_rows: list[dict[str, Any]] | None = None,
    budget_rows: list[dict[str, Any]] | None = None,
    paired_ci_rows: list[dict[str, Any]] | None = None,
    failure_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Path]:
    """Atomically write standard V7 CSV deliverables (omitting empty metrics on unlabeled splits)."""
    dest = Path(run_dir)
    dest.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if metrics_rows is not None:
        p = dest / "metrics.csv"
        table(p, metrics_rows) if metrics_rows else table(p, [], columns=["dataset", "group", "method", "n"])
        written["metrics"] = p
    if budget_rows is not None:
        p = dest / "budget.csv"
        table(p, budget_rows) if budget_rows else table(p, [], columns=["dataset", "method"])
        written["budget"] = p
    if paired_ci_rows is not None:
        p = dest / "paired_ci.csv"
        table(p, paired_ci_rows) if paired_ci_rows else table(
            p, [], columns=["dataset", "group", "method", "control", "metric", "delta_pp", "ci_low_pp", "ci_high_pp"]
        )
        written["paired_ci"] = p
    if failure_rows is not None:
        p = dest / "failures.csv"
        table(p, failure_rows) if failure_rows else table(p, [], columns=["query_id", "stage", "error"])
        written["failures"] = p
    return written


def compare_live_vs_replay(
    live_pq_path: Path | str,
    replay_pq_path: Path | str,
    *,
    policy_name: str | None = None,
    top_n: int = 50,
) -> dict[str, Any]:
    """Compare live GPU `per_query.jsonl` against CPU replay `per_query.jsonl` for parity checking."""
    from .cache import load_jsonl_by_id

    live_map = load_jsonl_by_id(live_pq_path)
    replay_map: dict[str, dict[str, Any]] = {}
    with Path(replay_pq_path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if policy_name is not None and rec.get("policy") != policy_name:
                continue
            replay_map[str(rec["id"])] = rec

    common_qids = sorted(set(live_map) & set(replay_map))
    k_match = 0
    branch_match = 0
    exp_match = 0
    rank_match = 0
    first_mismatch: dict[str, Any] | None = None

    for qid in common_qids:
        lv = live_map[qid]
        rp = replay_map[qid]
        ok_k = int(lv.get("k_used", -1)) == int(rp.get("k_used", -2))
        ok_b = str(lv.get("branch_reason", "")) == str(rp.get("branch_reason", ""))
        ok_e = int(lv.get("expansion_count", -1)) == int(rp.get("expansion_count", -2))
        lv_ranks = list(lv.get("rank_after") or [])
        rp_ranks = list(rp.get("rank_after") or rp.get("top5_after") or [])
        cmp_len = min(int(top_n), len(lv_ranks), len(rp_ranks))
        ok_r = cmp_len > 0 and lv_ranks[:cmp_len] == rp_ranks[:cmp_len]

        k_match += int(ok_k)
        branch_match += int(ok_b)
        exp_match += int(ok_e)
        rank_match += int(ok_r)
        if first_mismatch is None and not (ok_k and ok_b and ok_e and ok_r):
            first_mismatch = {
                "query_id": qid,
                "k_used": (lv.get("k_used"), rp.get("k_used")),
                "branch_reason": (lv.get("branch_reason"), rp.get("branch_reason")),
                "expansion_count": (lv.get("expansion_count"), rp.get("expansion_count")),
                "rank_match": ok_r,
            }

    return {
        "compared": len(common_qids),
        "missing_in_live": len(set(replay_map) - set(live_map)),
        "missing_in_replay": len(set(live_map) - set(replay_map)),
        "k_used_match": k_match,
        "branch_match": branch_match,
        "expansion_count_match": exp_match,
        "rank_match": rank_match,
        "first_mismatch": first_mismatch,
    }
