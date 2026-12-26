"""Unified CLI and orchestrator for VARE-CIR V7 (CPU replay, live T4x2 with rolling ZIP, auto-test)."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
from time import monotonic, perf_counter, sleep
from typing import Any

import numpy as np

from cer.schema import parse_cer_initial
from cer.scoring import rank_tier1 as v61_rank_tier1
from zscir.common import atomic, read, save, table

from .cache import (
    CheckpointZipper,
    append_jsonl_atomic_line,
    build_manifest,
    build_run_dir,
    load_jsonl_by_id,
    load_stage2_full_orders_npz,
    load_stage2_pools_npz,
    load_v61_cache,
    merge_stage_shards,
    restore_from_checkpoint_zip,
    validate_manifest,
    write_manifest,
)
from .config import CLI_POLICY_CHOICES, POLICY_NAMES, apply_policy_preset, resolve_config, save_resolved_config
from .evaluate import (
    export_circo_test,
    export_locked_predictions,
    load_circo_test_split,
    score_labeled_predictions,
    write_evaluation_bundle,
)
from .expansion import run_lever2_expansion
from .policy import (
    decide_lever2_expansion,
    decide_stage3_cutoff,
    rank_base_tier1,
    replay_query_policy,
)
from .retrieval import resolve_or_build_v7_index, run_stage2_v7
from .verify import SegmentedVerifier, format_initial_prompt

EXPECTED_V61_CIRCO_ROUND3 = {
    "mAP@5": 33.497,
    "mAP@10": 34.296,
    "mAP@25": 35.559,
    "mAP@50": 35.911,
}


def _find_first_rank_mismatch(
    qids: list[str],
    rankings: dict[str, list[str]],
    reference_rankings: dict[str, list[str]],
    top_n: int = 50,
) -> str | None:
    for qid in sorted(qids):
        if rankings.get(qid, [])[:top_n] != reference_rankings.get(qid, [])[:top_n]:
            return qid
    return None


def _summarize_budget(
    traces: list[dict[str, Any]],
    *,
    extra_wall_s: float = 0.0,
    is_replay: bool = False,
) -> dict[str, Any]:
    if not traces:
        return {}
    n = len(traces)
    verifs = [float(t.get("logical_verifications", 0)) for t in traces]
    total_logical = int(sum(verifs))
    if is_replay:
        total_actual = 0
        total_cache_hits = total_logical
        gpu_time_s = 0.0
        exec_mode = "replay_cpu"
    else:
        total_actual = int(sum(float(t.get("actual_vlm_calls", 0)) for t in traces))
        total_cache_hits = int(sum(float(t.get("cache_hits", 0)) for t in traces))
        measured = [t.get("gpu_time_s") for t in traces]
        gpu_time_s = round(sum(measured), 6) if None not in measured else None
        exec_mode = str(traces[0].get("execution_mode", "live_gpu"))

    latencies = [float(t.get("elapsed_s", 0.0)) for t in traces if "elapsed_s" in t]
    exp_used = sum(1 for t in traces if int(t.get("expansion_count", 0)) > 0)
    stopped_k50 = sum(1 for t in traces if int(t.get("k_used", 0)) == 50)
    m3_k50 = sum(1 for t in traces if t.get("anchor_source") == "k50" and t.get("m3_info") is not None)
    vram_vals = [float(t["peak_vram_mb"]) for t in traces if t.get("peak_vram_mb") is not None]
    out: dict[str, Any] = {
        "execution_mode": exec_mode,
        "n": n,
        "total_logical_verifs": total_logical,
        "mean_logical_verifs": round(total_logical / n, 4),
        "total_actual_vlm_calls": total_actual,
        "mean_actual_vlm_calls": round(total_actual / n, 4),
        "total_cache_hits": total_cache_hits,
        "mean_cache_hits": round(total_cache_hits / n, 4),
        "stopped_k50": stopped_k50,
        "expanded_queries": exp_used,
        "m3_chose_k50": m3_k50,
        "gpu_time_s": gpu_time_s,
        "query_elapsed_sum_s": round(sum(latencies), 4),
        "wall_s": round(float(extra_wall_s), 3),
    }
    if latencies and not is_replay:
        out["latency_p50_s"] = round(float(np.percentile(latencies, 50)), 4)
        out["latency_p95_s"] = round(float(np.percentile(latencies, 95)), 4)
    if vram_vals and not is_replay:
        out["peak_vram_mb"] = round(max(vram_vals), 2)
    return out


def run_replay(
    v61_cache_dir: Path | str,
    data_dir: Path | str | None,
    out_root: Path | str,
    *,
    config_path: Path | str | None = None,
    run_id: str = "replay_v7",
    bootstrap: int | None = None,
    strict_cache: bool = True,
    verify_v61_anchor: bool = True,
) -> dict[str, Any]:
    """Run CPU-only V7 replay over a read-only V6.1 cache (`cache_v61`)."""
    from zscir.circo import parse_val

    base_cfg, config_hash, prompt_hash = resolve_config(config_path, policy_name="v61_k80")
    n_boot = int(bootstrap if bootstrap is not None else base_cfg.get("bootstrap", 10000))
    seed = int(base_cfg.get("seed", 17))

    cache = load_v61_cache(v61_cache_dir, strict=strict_cache)
    annotation = Path(data_dir) / "annotations" / "val.json" if data_dir else None
    if annotation is not None and not annotation.is_file():
        raise FileNotFoundError(annotation)
    rows = read(annotation) if annotation is not None else cache.get("val_rows")
    if rows is None:
        raise FileNotFoundError("Supply --data-dir with annotations/val.json or a ZIP containing circo/annotations/val.json")
    queries, labels = parse_val(rows)
    if strict_cache:
        if set(labels) != set(cache["pools"]) or set(labels) != set(cache["stage3_map"]):
            raise ValueError("CIRCO Val, Stage 2 and Stage 3 query IDs differ")
        for qid, pool in cache["pools"].items():
            if set(pool[:80]) != set(cache["stage3_map"][qid]["logits"]):
                raise ValueError(f"Stage 3 must cover exactly the top 80 for query {qid}")
    qids = sorted(q["id"] for q in queries if q["id"] in cache["pools"])
    q_by_id = {q["id"]: q for q in queries}

    run_dir = build_run_dir(out_root, "circo", "val", "replay_matrix", run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    save_resolved_config(base_cfg, run_dir / "config.yaml")

    # Anti-leakage & margin=0 parity self-checks before running the policy matrix.
    k_init = int(base_cfg["k_init"])
    w_r = float(base_cfg["w_r"])
    z_clip = float(base_cfg["z_clip"])
    for qid in qids:
        pool_ids = cache["pools"][qid]
        sr_map = cache["sr_maps"][qid]
        full_s3 = cache["stage3_map"][qid]["logits"]
        dec_full = decide_stage3_cutoff(pool_ids, sr_map, full_s3, apply_policy_preset(base_cfg, "m1"))
        truncated_s3 = {cid: full_s3[cid] for cid in pool_ids[:k_init] if cid in full_s3}
        dec_trunc = decide_stage3_cutoff(pool_ids, sr_map, truncated_s3, apply_policy_preset(base_cfg, "m1"))
        if dec_full != dec_trunc:
            raise AssertionError(f"Anti-leakage check failed at query {qid}: K50 decision depended on ranks 51..80")

        # Margin=0 parity vs V6.1 `rank_tier1`
        l2_rec = cache["lever2_k80_map"][qid]
        ext_logits = l2_rec.get("logits") or {}
        combined = dict(full_s3)
        for cid, v in ext_logits.items():
            combined.setdefault(cid, v)
        extra_ids = [c for c in ext_logits if c not in set(pool_ids[: int(base_cfg["k_max"])])]
        rk_v61, _ = v61_rank_tier1(
            pool_ids, sr_map, combined, cutoff_k=int(base_cfg["k_max"]), w_r=w_r, z_clip=z_clip, extra_ids=extra_ids
        )
        rk_v7, _ = rank_base_tier1(
            pool_ids,
            sr_map,
            combined,
            cutoff_k=int(base_cfg["k_max"]),
            w_r=w_r,
            z_clip=z_clip,
            extra_ids=extra_ids,
            expansion_margin=0.0,
        )
        if rk_v61[:50] != rk_v7[:50]:
            raise AssertionError(f"Margin=0 parity mismatch vs V6.1 at query {qid}")

    # Policy matrix replay.
    rankings_by_method: dict[str, dict[str, list[str]]] = {}
    budgets_by_method: dict[str, dict[str, Any]] = {}
    traces_by_method: dict[str, list[dict[str, Any]]] = {}

    for pname in POLICY_NAMES:
        p_cfg = apply_policy_preset(base_cfg, pname)
        p_ranks: dict[str, list[str]] = {}
        p_traces: list[dict[str, Any]] = []
        for qid in qids:
            tr = replay_query_policy(
                qid,
                cache["pools"][qid],
                cache["sr_maps"][qid],
                cache["stage3_map"][qid]["logits"],
                cache["lever2_k50_map"].get(qid),
                cache["lever2_k80_map"].get(qid),
                p_cfg,
                reference_id=q_by_id[qid]["reference"],
            )
            p_ranks[qid] = tr["rank_after"]
            p_traces.append(tr)
        rankings_by_method[pname] = p_ranks
        traces_by_method[pname] = p_traces
        budgets_by_method[pname] = _summarize_budget(p_traces, is_replay=True)

    scored = score_labeled_predictions(
        "circo",
        [q_by_id[q] for q in qids],
        {q: labels[q] for q in qids},
        rankings_by_method,
        control_method="v61_k80",
        seed=seed,
        bootstrap=n_boot,
        budgets_by_method=budgets_by_method,
    )

    # K-sweep over base Stage 3 rankings (no expansion).
    k_sweep_rows: list[dict[str, Any]] = []
    for k_val in [int(k) for k in base_cfg.get("k_sweep", (5, 10, 15, 20, 25, 30, 32, 40, 50, 60, 70, 80))]:
        k_ranks: dict[str, list[str]] = {}
        for qid in qids:
            pool_ids = cache["pools"][qid]
            vis = {c: float(cache["stage3_map"][qid]["logits"][c]) for c in pool_ids[:k_val] if c in cache["stage3_map"][qid]["logits"]}
            rk, _ = rank_base_tier1(pool_ids, cache["sr_maps"][qid], vis, cutoff_k=k_val, w_r=w_r, z_clip=z_clip)
            k_ranks[qid] = rk
        ks = score_labeled_predictions(
            "circo",
            [q_by_id[q] for q in qids],
            {q: labels[q] for q in qids},
            {f"base_K{k_val}": k_ranks},
            control_method=f"base_K{k_val}",
            seed=seed,
            bootstrap=1,
        )
        row = dict(ks["metrics_rows"][0])
        row["K"] = k_val
        k_sweep_rows.append(row)

    # Check V6.1 rounded anchor targets when strict_cache=True.
    v61_row = next(r for r in scored["metrics_rows"] if r["method"] == "v61_k80")
    anchor_diffs = {
        mk: round(abs(round(v61_row[mk], 3) - target), 4)
        for mk, target in EXPECTED_V61_CIRCO_ROUND3.items()
    }
    anchor_ok = all(d == 0.0 for d in anchor_diffs.values())
    if verify_v61_anchor and strict_cache and not anchor_ok:
        raise ValueError(
            f"V6.1 K80 replay did not match expected metrics {EXPECTED_V61_CIRCO_ROUND3}: "
            f"got {{{', '.join(f'{k}: {v61_row[k]:.3f}' for k in EXPECTED_V61_CIRCO_ROUND3)}}}"
        )

    # Write replay deliverables.
    write_evaluation_bundle(
        run_dir,
        metrics_rows=scored["metrics_rows"],
        budget_rows=scored["budget_rows"],
        paired_ci_rows=scored["paired_ci_rows"],
        failure_rows=[],
    )
    table(run_dir / "k_sweep.csv", k_sweep_rows)
    with atomic(run_dir / "per_query.jsonl") as f:
        for pname in ("v61_k80", "m2_margin", "m1_m2"):
            for tr in traces_by_method[pname]:
                row = {"policy": pname, **{k: v for k, v in tr.items() if k not in ("rank_before", "rank_after")}}
                row["top5_before"] = tr["rank_before"][:5]
                row["top5_after"] = tr["rank_after"][:5]
                f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")

    manifest = build_manifest(
        "circo",
        "val",
        "replay_matrix",
        run_id,
        [q_by_id[q] for q in qids],
        base_cfg,
        config_hash,
        prompt_hash,
        status="complete",
        done_count=len(qids),
        extra={"v61_anchor_ok": anchor_ok, "v61_anchor_diffs": anchor_diffs, "cache_dir": str(v61_cache_dir)},
    )
    write_manifest(run_dir, manifest)

    zip_dir = Path(out_root) / str(base_cfg.get("checkpoints_zip_dirname", "checkpoints_zip"))
    zip_path = CheckpointZipper(zip_dir).pack_checkpoint_zip(run_dir, "circo_val_replay_bundle.zip")

    return {
        "run_dir": str(run_dir),
        "zip_path": str(zip_path),
        "v61_anchor_ok": anchor_ok,
        "v61_anchor_diffs": anchor_diffs,
        "metrics_rows": scored["metrics_rows"],
        "budget_rows": scored["budget_rows"],
        "paired_ci_rows": scored["paired_ci_rows"],
        "k_sweep_rows": k_sweep_rows,
    }


def _select_queries_for_filters(
    queries: list[dict[str, Any]],
    *,
    categories: list[str] | None = None,
    tasks: list[str] | None = None,
    max_queries: int | None = None,
) -> list[dict[str, Any]]:
    allowed = None
    if categories:
        allowed = {c.strip() for c in categories if c.strip()}
    elif tasks:
        allowed = {t.strip() for t in tasks if t.strip()}
    out = [q for q in queries if (allowed is None or q.get("group") in allowed)]
    if max_queries is not None and max_queries > 0:
        out = out[:max_queries]
    return out


def _run_stage1_worker(
    ds: Any,
    queries: list[dict[str, Any]],
    vlm: Any,
    out_path: Path,
    cfg: dict[str, Any],
    *,
    done_ids: set[str],
    deadline: float | None = None,
) -> bool:
    """Return True if all pending queries completed, False if stopped due to soft time budget."""
    pending = [q for q in queries if str(q["id"]) not in done_ids]
    t0 = perf_counter()
    for idx, q in enumerate(pending, start=1):
        if deadline is not None and monotonic() >= deadline:
            print(f"[vare_v7:stage1] Soft time budget reached after {idx - 1}/{len(pending)} pending.", flush=True)
            return False
        ref_img = ds.gallery[q["reference"]].open()
        prompt = format_initial_prompt(cfg, q)
        raw = vlm.generate_json(
            prompt,
            [ref_img],
            max_new_tokens=int(cfg.get("max_new_tokens", 96)),
            max_pixels=int(cfg.get("init_max_pixels", 401408)),
        )
        parsed = parse_cer_initial(raw, q["instruction"])
        append_jsonl_atomic_line(out_path, {"id": str(q["id"]), **parsed})
        if idx % 10 == 0 or idx == len(pending):
            print(f"[vare_v7:stage1] {idx}/{len(pending)} ({(perf_counter() - t0) / idx:.2f}s/q)", flush=True)
    return True


def _run_stage3_policy_worker(
    ds: Any,
    queries: list[dict[str, Any]],
    vectors: np.ndarray,
    gallery_ids: list[str],
    hubness: np.ndarray | None,
    stage1_map: dict[str, dict[str, Any]],
    pools: dict[str, list[str]],
    sr_maps: dict[str, dict[str, float]],
    vlm: Any,
    cfg: dict[str, Any],
    *,
    s3_out: Path,
    l2_out: Path,
    pq_out: Path,
    existing_s3: dict[str, dict[str, Any]],
    existing_l2: dict[str, dict[str, Any]],
    existing_pq: dict[str, dict[str, Any]],
    l2_k50_out: Path | None = None,
    existing_l2_k50: dict[str, dict[str, Any]] | None = None,
    encode_texts=None,
    deadline: float | None = None,
    checkpoint_callback=None,
    zip_every_queries: int = 25,
    zip_every_minutes: float = 25.0,
) -> tuple[bool, list[dict[str, Any]]]:
    """Run segmented Stage 3 (K50 -> optional K80) + Policy + Lever 2 per query with atomic checkpoints."""
    verifier = SegmentedVerifier(vlm, cfg)
    lookup = {iid: idx for idx, iid in enumerate(gallery_ids)}
    k_init = int(cfg.get("k_init", 50))
    w_r = float(cfg.get("w_r", 0.10))
    z_clip = float(cfg.get("z_clip", 5.0))
    z_r_clip = float(cfg.get("z_r_clip", 3.0))
    margin = float(cfg.get("m2_expansion_margin", 0.0))

    pending = [
        q for q in queries if str(q["id"]) not in existing_pq and str(q["id"]) in pools and str(q["id"]) in stage1_map
    ]
    failures: list[dict[str, Any]] = []
    last_zip_t = monotonic()
    done_since_zip = 0

    for idx, q in enumerate(pending, start=1):
        if deadline is not None and monotonic() >= deadline:
            print(f"[vare_v7:stage3_policy] Soft time budget reached before query {q['id']}.", flush=True)
            return False, failures

        qid = str(q["id"])
        pool_ids = pools[qid]
        sr_map = sr_maps[qid]
        hyp = stage1_map[qid]
        prev_logits = dict((existing_s3.get(qid) or {}).get("logits") or {})
        t_q = perf_counter()
        gpu_before = getattr(vlm, "verify_gpu_seconds", None)
        actual_calls = 0
        cache_hits = 0
        batches = 0
        peak_vram: float | None = None

        try:
            # Segment 1: verify Top-K_init (or entire pool if small pool).
            seg1_cands = pool_ids[: min(k_init, len(pool_ids))]
            logits_after_seg1, tel1 = verifier.score_candidates(ds, q, hyp, seg1_cands, existing_logits=prev_logits)
            actual_calls += tel1["actual_vlm_calls"]
            cache_hits += tel1["cache_hits"]
            batches += tel1["batches"]
            peak_vram = tel1["peak_vram_mb"]
            # Persist segment 1 logits immediately for instant resume even before K80 finishes.
            append_jsonl_atomic_line(s3_out, {"id": qid, "prompt_mode": cfg.get("verify_prompt_mode", "ref_cand"), "logits": logits_after_seg1})

            # Anti-leakage decision using strictly K_init logits (ranks 51..80 not yet scored or seen!).
            seg1_only = {cid: logits_after_seg1[cid] for cid in seg1_cands if cid in logits_after_seg1}
            s3_dec = decide_stage3_cutoff(pool_ids, sr_map, seg1_only, cfg)
            k_chosen = int(s3_dec["k_chosen"])

            logits_base = logits_after_seg1
            if k_chosen > len(seg1_cands):
                # Segment 2: score ONLY the extra candidates (e.g. ranks 51..80 -> strictly 30 new calls).
                seg2_cands = pool_ids[len(seg1_cands) : k_chosen]
                logits_base, tel2 = verifier.score_candidates(ds, q, hyp, seg2_cands, existing_logits=logits_after_seg1)
                actual_calls += tel2["actual_vlm_calls"]
                cache_hits += tel2["cache_hits"]
                batches += tel2["batches"]
                if tel2["peak_vram_mb"] is not None:
                    peak_vram = max(peak_vram or 0.0, tel2["peak_vram_mb"])
                append_jsonl_atomic_line(s3_out, {"id": qid, "prompt_mode": cfg.get("verify_prompt_mode", "ref_cand"), "logits": logits_base})

            visible_base = {cid: float(logits_base[cid]) for cid in pool_ids[:k_chosen] if cid in logits_base}
            exp_dec = decide_lever2_expansion(pool_ids, sr_map, visible_base, k_chosen=k_chosen, cfg=cfg)
            rank_before = list(exp_dec["rank_base"])

            anchor_source = "none"
            m3_info = None
            m3_extra_gen_s = 0.0
            expansion_count = 0
            new_unique_ids: list[str] = []

            if exp_dec["run_expansion"]:
                prev_l2 = existing_l2.get(qid)
                if prev_l2 and prev_l2.get("anchor_source") in ("k50", "k80") and prev_l2.get("logits") is not None:
                    l2_rec = prev_l2
                else:
                    l2_rec, tel_l2 = run_lever2_expansion(
                        ds,
                        q,
                        vectors,
                        lookup,
                        hubness,
                        hyp,
                        pool_ids,
                        sr_map,
                        visible_base,
                        k_chosen=k_chosen,
                        verifier=verifier,
                        cfg=cfg,
                        encode_texts=encode_texts,
                        existing_extra_logits=(prev_l2 or {}).get("logits"),
                    )
                    actual_calls += tel_l2["actual_vlm_calls"]
                    cache_hits += tel_l2["cache_hits"]
                    batches += tel_l2["batches"]
                    m3_extra_gen_s = tel_l2["m3_extra_gen_s"]
                    append_jsonl_atomic_line(l2_out, l2_rec)

                # When collecting for POLICY='all', also materialize Lever 2 K50 reusing all scored logits.
                if (
                    bool(cfg.get("collect_all_policies", False))
                    and l2_k50_out is not None
                    and len(pool_ids) > k_init
                ):
                    prev_l2_k50 = (existing_l2_k50 or {}).get(qid)
                    if not (prev_l2_k50 and prev_l2_k50.get("logits") is not None):
                        reused_pool = {**logits_base, **{str(k): float(v) for k, v in (l2_rec.get("logits") or {}).items()}}
                        visible_k50 = {cid: float(logits_base[cid]) for cid in pool_ids[:k_init] if cid in logits_base}
                        l2_k50_rec, tel_k50 = run_lever2_expansion(
                            ds,
                            q,
                            vectors,
                            lookup,
                            hubness,
                            hyp,
                            pool_ids,
                            sr_map,
                            visible_k50,
                            k_chosen=k_init,
                            verifier=verifier,
                            cfg=cfg,
                            encode_texts=encode_texts,
                            existing_extra_logits=reused_pool,
                        )
                        actual_calls += tel_k50["actual_vlm_calls"]
                        cache_hits += tel_k50["cache_hits"]
                        batches += tel_k50["batches"]
                        append_jsonl_atomic_line(l2_k50_out, l2_k50_rec)

                anchor_source = str(l2_rec.get("anchor_source", "k80"))
                m3_info = l2_rec.get("m3_info")
                ext_logits = {str(k): float(v) for k, v in (l2_rec.get("logits") or {}).items()}
                expansion_count = len(ext_logits)
                combined_logits = dict(visible_base)
                base_set = set(pool_ids[:k_chosen])
                for cid, val in ext_logits.items():
                    if cid == q["reference"] or cid in base_set:
                        continue
                    if cid not in combined_logits:
                        combined_logits[cid] = val
                        new_unique_ids.append(cid)

                rank_after, _ = rank_base_tier1(
                    pool_ids,
                    sr_map,
                    combined_logits,
                    cutoff_k=k_chosen,
                    w_r=w_r,
                    z_clip=z_clip,
                    z_r_clip=z_r_clip,
                    extra_ids=new_unique_ids,
                    expansion_margin=margin,
                )
            else:
                rank_after = list(rank_before)

            logical_verifications = len(visible_base) + expansion_count
            keep_n = max(50, k_chosen + len(new_unique_ids))
            pq_rec = {
                "id": qid,
                "reference_id": str(q["reference"]),
                "group": str(q.get("group", ds.name)),
                "execution_mode": "live_gpu",
                "k_used": k_chosen,
                "k_base_scored": len(visible_base),
                "strong": int(exp_dec["strong"]),
                "overlap": int(exp_dec["overlap"]),
                "branch_reason": str(s3_dec["branch_reason"]),
                "stop_reason": str(exp_dec["stop_reason"]),
                "anchor_source": anchor_source,
                "m3_info": m3_info,
                "m3_extra_gen_s": m3_extra_gen_s,
                "expansion_count": expansion_count,
                "new_ids_count": len(new_unique_ids),
                "logical_verifications": logical_verifications,
                "actual_vlm_calls": actual_calls,
                "cache_hits": cache_hits,
                "batches": batches,
                "elapsed_s": round(perf_counter() - t_q, 4),
                "gpu_time_s": (vlm.verify_gpu_seconds - gpu_before) if gpu_before is not None else None,
                "peak_vram_mb": peak_vram,
                "status": "ok",
                "rank_before": rank_before[:50],
                "rank_after": rank_after[:keep_n],
            }
            # Store full ranking tail for CIRR subset filtering if needed.
            if ds.name == "cirr":
                pq_rec["full_ranking_tail"] = [c for c in rank_after[keep_n:]]
            append_jsonl_atomic_line(pq_out, pq_rec)
            done_since_zip += 1

            if idx % 10 == 0 or idx == len(pending):
                print(
                    f"[vare_v7:stage3_policy] {idx}/{len(pending)} qid={qid} K={k_chosen} "
                    f"calls={actual_calls} exp={expansion_count} ({pq_rec['elapsed_s']:.2f}s)",
                    flush=True,
                )

            if checkpoint_callback is not None and (
                done_since_zip >= max(1, int(zip_every_queries))
                or (monotonic() - last_zip_t) >= float(zip_every_minutes) * 60.0
            ):
                checkpoint_callback()
                done_since_zip = 0
                last_zip_t = monotonic()
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            failures.append({"query_id": qid, "stage": "stage3_policy", "error": err_msg})
            print(f"[vare_v7:error] query {qid} failed: {err_msg}", flush=True)
            raise

    return True, failures


def _monitor_workers(procs, stage_name, shard_dir, cfg, checkpoint):
    """One writer for all ranks. Count newly flushed lines, never consume live shards."""
    prefix = "per_query" if stage_name == "stage3_policy" else stage_name
    offsets = {}
    remaining = dict(procs)
    last = monotonic()
    completed = 0
    interval = float(cfg.get("zip_every_minutes", 25)) * 60
    limit = int(cfg.get("zip_every_queries", 25))
    while remaining:
        for rank, proc in list(remaining.items()):
            if proc.poll() is not None:
                del remaining[rank]
        if not remaining:
            break
        if checkpoint is not None:
            for path in shard_dir.glob(f"{prefix}_rank*.jsonl"):
                with path.open("rb") as stream:
                    stream.seek(offsets.get(path, 0))
                    completed += stream.read().count(b"\n")
                    offsets[path] = stream.tell()
            if (limit > 0 and completed >= limit) or (interval > 0 and monotonic() - last >= interval):
                checkpoint()
                last = monotonic()
                completed = 0
        sleep(1.0)


def _dispatch_workers(
    stage_name: str,
    pending_qids: list[str],
    run_dir: Path,
    data_dir: Path,
    cfg: dict[str, Any],
    dataset: str,
    mode: str,
    gpus: list[int],
    *,
    is_circo_test: bool = False,
    deadline_epoch_s: float | None = None,
    checkpoint_zip_name: str | None = None,
    zip_dir: Path | None = None,
) -> tuple[bool, list[dict[str, Any]]]:
    shard_dir = run_dir / ".shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = shard_dir / f"{stage_name}_cfg.json"
    save(cfg_file, cfg)

    slices = [(gpu, pending_qids[r :: len(gpus)]) for r, gpu in enumerate(gpus) if pending_qids[r :: len(gpus)]]
    procs = []
    qfile_list: list[Path] = []
    all_ok = True
    failures: list[dict[str, Any]] = []

    try:
        for rank, (gpu, chunk) in enumerate(slices):
            qf = shard_dir / f"{stage_name}_qids_{rank}.json"
            save(qf, chunk)
            qfile_list.append(qf)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            cmd = [
                sys.executable,
                "-m",
                "zscir.vare_v7.runner",
                "_worker",
                "--worker-stage",
                stage_name,
                "--dataset",
                dataset,
                "--mode",
                mode,
                "--data-dir",
                str(data_dir),
                "--run-dir",
                str(run_dir),
                "--cfg-file",
                str(cfg_file),
                "--qids-file",
                str(qf),
                "--rank",
                str(rank),
            ]
            if is_circo_test:
                cmd.append("--circo-test")
            if deadline_epoch_s is not None:
                cmd.extend(["--max-run-minutes", str(max(0.0, deadline_epoch_s))])
            if zip_dir is not None:
                cmd.extend(["--zip-dir", str(zip_dir)])
            print(f"[vare_v7:{stage_name}] Worker {rank} -> GPU {gpu} ({len(chunk)} queries)", flush=True)
            procs.append((rank, subprocess.Popen(cmd, env=env)))

        snapshot = None
        if zip_dir is not None and checkpoint_zip_name is not None:
            zipper = CheckpointZipper(zip_dir)
            def snapshot():
                zipper.pack_checkpoint_zip(run_dir, checkpoint_zip_name)

        _monitor_workers(procs, stage_name, shard_dir, cfg, snapshot)
        for rank, proc in procs:
            code = proc.wait()
            if code == 3:
                # Reserved clean exit code for PARTIAL_TIME_BUDGET.
                all_ok = False
            elif code != 0:
                failures.append({"query_id": f"worker_rank_{rank}", "stage": stage_name, "error": f"exit_code={code}"})
                raise RuntimeError(f"[vare_v7:{stage_name}] Worker {rank} exited with code {code}")
    finally:
        # Stop writers before merging, also on cancellation or a failed ZIP write.
        for _, proc in procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        # Always merge completed shard records even on crash or time-budget stop.
        if stage_name == "stage1_hypotheses":
            merge_stage_shards(run_dir / "stage1_hypotheses.jsonl", shard_dir, "stage1_hypotheses")
        elif stage_name == "stage3_policy":
            merge_stage_shards(run_dir / "stage3_global_logits.jsonl", shard_dir, "stage3_global_logits")
            merge_stage_shards(run_dir / "lever2_expansion_logits.jsonl", shard_dir, "lever2_expansion_logits")
            merge_stage_shards(run_dir / "lever2_expansion_logits_k50.jsonl", shard_dir, "lever2_expansion_logits_k50")
            merge_stage_shards(run_dir / "per_query.jsonl", shard_dir, "per_query")
        for p in [*qfile_list, cfg_file]:
            p.unlink(missing_ok=True)
        if zip_dir is not None and checkpoint_zip_name is not None:
            CheckpointZipper(zip_dir).pack_checkpoint_zip(run_dir, checkpoint_zip_name)

    return all_ok, failures


def run_live_pipeline(
    dataset: str,
    mode: str,
    data_dir: Path | str,
    out_root: Path | str,
    *,
    policy: str = "v61_k80",
    run_id: str = "default",
    config_path: Path | str | None = None,
    prev_checkpoint_zip: Path | str | None = None,
    prev_index_dirs: list[Path] | None = None,
    stages: list[str] | None = None,
    max_run_minutes: float | None = None,
    zip_every_minutes: float | None = None,
    zip_every_queries: int | None = None,
    categories: list[str] | None = None,
    tasks: list[str] | None = None,
    max_queries: int | None = None,
    gpus: list[int] | None = None,
    overrides: dict[str, Any] | None = None,
    is_circo_test: bool = False,
    # Optional dependency injection for fast CPU end-to-end tests:
    ds_override: Any = None,
    vlm_override: Any = None,
    encode_texts_override: Any = None,
    gallery_override: tuple[list[str], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run V7 live pipeline with manifest validation, soft time-budget stop, and rolling checkpoint ZIPs."""
    from zscir import data, parallel

    cfg, config_hash, prompt_hash = resolve_config(config_path, policy_name=policy, overrides=overrides)
    if max_run_minutes is not None:
        cfg["soft_limit_minutes"] = float(max_run_minutes)
    if zip_every_minutes is not None:
        cfg["zip_every_minutes"] = float(zip_every_minutes)
    if zip_every_queries is not None:
        cfg["zip_every_queries"] = int(zip_every_queries)

    if mode == "test1" and dataset != "cirr":
        raise ValueError("mode='test1' is only supported for dataset='cirr'")
    if policy == "all" and (is_circo_test or (dataset == "cirr" and mode == "test1")):
        raise ValueError("policy='all' is only supported on labeled splits; choose a single locked policy for hidden Test splits.")
    if ds_override is not None:
        ds = ds_override
    elif is_circo_test:
        ds = load_circo_test_split(
            data_dir,
            mode=mode,
            smoke_limit=int(cfg.get("smoke_test_queries", 10)),
            seed=int(cfg.get("seed", 17)),
            strict=(mode == "full"),
            reuse_full_gallery=True,
        )
    else:
        ds = data.load_dataset(dataset, Path(data_dir), mode, int(cfg.get("seed", 17)))

    queries = _select_queries_for_filters(ds.queries, categories=categories, tasks=tasks, max_queries=max_queries)
    if not queries:
        raise ValueError("No queries selected after applying category/task filters")

    split_name = str(ds.split)
    run_dir = build_run_dir(out_root, dataset, split_name, policy, run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    zip_dir = Path(out_root) / str(cfg.get("checkpoints_zip_dirname", "checkpoints_zip"))
    zipper = CheckpointZipper(zip_dir)
    ckpt_zip_name = f"{dataset}_{split_name}_{policy}_checkpoint_latest.zip"

    expected_manifest = build_manifest(
        dataset, split_name, policy, run_id, queries, cfg, config_hash, prompt_hash, status="running"
    )

    # Restore from previous checkpoint ZIP if supplied, enforcing strict manifest match.
    if prev_checkpoint_zip is not None:
        restore_from_checkpoint_zip(prev_checkpoint_zip, run_dir, expected_manifest=expected_manifest, queries=queries)
        print(f"[vare_v7:resume] Restored & validated checkpoint ZIP: {prev_checkpoint_zip}", flush=True)
    elif (run_dir / "manifest.json").is_file():
        validate_manifest(run_dir, expected_manifest, queries=queries)

    save_resolved_config(cfg, run_dir / "config.yaml")
    write_manifest(run_dir, expected_manifest)

    eff_stages = list(stages or ["index", "stage1", "stage2", "stage3_policy"])
    soft_limit_s = float(cfg.get("soft_limit_minutes", 640.0)) * 60.0
    deadline = monotonic() + soft_limit_s if soft_limit_s > 0 else None
    t_start = perf_counter()
    failures: list[dict[str, Any]] = []
    status = "running"

    def _pack_now() -> Path:
        pq_now = load_jsonl_by_id(run_dir / "per_query.jsonl")
        expected_manifest["done_count"] = len(pq_now)
        expected_manifest["status"] = status
        write_manifest(run_dir, expected_manifest)
        return zipper.pack_checkpoint_zip(run_dir, ckpt_zip_name)

    try:
        index_dir = run_dir / "index"
        gallery_ids: list[str] | None = None
        vectors: np.ndarray | None = None
        hubness: np.ndarray | None = None

        if gallery_override is not None:
            gallery_ids, vectors = gallery_override
            index_dir.mkdir(parents=True, exist_ok=True)
        elif any(s in eff_stages for s in ("index", "stage2", "stage3_policy")):
            use_gpus = gpus if gpus is not None else parallel.gpu_indices()
            gallery_ids, vectors, hubness = resolve_or_build_v7_index(
                ds,
                data_dir,
                index_dir,
                cfg,
                prev_index_dirs=prev_index_dirs,
                gpus=use_gpus,
                zip_dir=zip_dir,
            )

        qids = [str(q["id"]) for q in queries]
        use_gpus = gpus if gpus is not None else parallel.gpu_indices()
        in_process = vlm_override is not None

        if "stage1" in eff_stages:
            s1_path = run_dir / "stage1_hypotheses.jsonl"
            s1_map = merge_stage_shards(s1_path, run_dir / ".shards", "stage1_hypotheses")
            pending_s1 = [qid for qid in qids if qid not in s1_map]
            if pending_s1:
                if in_process:
                    ok_s1 = _run_stage1_worker(
                        ds,
                        queries,
                        vlm_override,
                        s1_path,
                        cfg,
                        done_ids=set(s1_map),
                        deadline=deadline,
                    )
                else:
                    rem_min = max(0.0, (deadline - monotonic()) / 60.0) if deadline is not None else None
                    ok_s1, f_s1 = _dispatch_workers(
                        "stage1_hypotheses",
                        pending_s1,
                        run_dir,
                        Path(data_dir),
                        cfg,
                        dataset,
                        mode,
                        use_gpus,
                        is_circo_test=is_circo_test,
                        deadline_epoch_s=rem_min,
                        checkpoint_zip_name=ckpt_zip_name,
                        zip_dir=zip_dir,
                    )
                    failures.extend(f_s1)
                if not ok_s1:
                    status = "PARTIAL_TIME_BUDGET"
                    _pack_now()
                    return {
                        "status": status,
                        "run_dir": str(run_dir),
                        "checkpoint_zip": str(zip_dir / ckpt_zip_name),
                        "done_count": len(load_jsonl_by_id(run_dir / "per_query.jsonl")),
                        "total_count": len(queries),
                    }

        if "stage2" in eff_stages:
            assert gallery_ids is not None and vectors is not None
            s2_path = run_dir / "stage2_pools.npz"
            need_s2 = True
            if s2_path.is_file():
                try:
                    existing_pools, _ = load_stage2_pools_npz(s2_path)
                    if set(qids).issubset(existing_pools.keys()):
                        need_s2 = False
                        print(f"[vare_v7:stage2] Reusing cached pools ({len(existing_pools)} queries).", flush=True)
                except Exception:
                    need_s2 = True
            if need_s2:
                s1_map = load_jsonl_by_id(run_dir / "stage1_hypotheses.jsonl")
                run_stage2_v7(
                    ds,
                    queries,
                    gallery_ids,
                    vectors,
                    hubness,
                    s1_map,
                    s2_path,
                    cfg,
                    encode_texts=encode_texts_override,
                )
                _pack_now()

        if "stage3_policy" in eff_stages:
            assert gallery_ids is not None and vectors is not None
            s1_map = load_jsonl_by_id(run_dir / "stage1_hypotheses.jsonl")
            pools, sr_maps = load_stage2_pools_npz(run_dir / "stage2_pools.npz")
            existing_s3 = merge_stage_shards(run_dir / "stage3_global_logits.jsonl", run_dir / ".shards", "stage3_global_logits")
            existing_l2 = merge_stage_shards(run_dir / "lever2_expansion_logits.jsonl", run_dir / ".shards", "lever2_expansion_logits")
            existing_l2_k50 = merge_stage_shards(run_dir / "lever2_expansion_logits_k50.jsonl", run_dir / ".shards", "lever2_expansion_logits_k50")
            existing_pq = merge_stage_shards(run_dir / "per_query.jsonl", run_dir / ".shards", "per_query")
            pending_pq = [qid for qid in qids if qid not in existing_pq and qid in pools and qid in s1_map]

            if pending_pq:
                if in_process:
                    ok_s3, f_s3 = _run_stage3_policy_worker(
                        ds,
                        queries,
                        vectors,
                        gallery_ids,
                        hubness,
                        s1_map,
                        pools,
                        sr_maps,
                        vlm_override,
                        cfg,
                        s3_out=run_dir / "stage3_global_logits.jsonl",
                        l2_out=run_dir / "lever2_expansion_logits.jsonl",
                        pq_out=run_dir / "per_query.jsonl",
                        existing_s3=existing_s3,
                        existing_l2=existing_l2,
                        existing_pq=existing_pq,
                        l2_k50_out=run_dir / "lever2_expansion_logits_k50.jsonl",
                        existing_l2_k50=existing_l2_k50,
                        encode_texts=encode_texts_override,
                        deadline=deadline,
                        checkpoint_callback=_pack_now,
                        zip_every_queries=int(cfg.get("zip_every_queries", 25)),
                        zip_every_minutes=float(cfg.get("zip_every_minutes", 25.0)),
                    )
                else:
                    rem_min = max(0.0, (deadline - monotonic()) / 60.0) if deadline is not None else None
                    ok_s3, f_s3 = _dispatch_workers(
                        "stage3_policy",
                        pending_pq,
                        run_dir,
                        Path(data_dir),
                        cfg,
                        dataset,
                        mode,
                        use_gpus,
                        is_circo_test=is_circo_test,
                        deadline_epoch_s=rem_min,
                        checkpoint_zip_name=ckpt_zip_name,
                        zip_dir=zip_dir,
                    )
                failures.extend(f_s3)
                if not ok_s3:
                    status = "PARTIAL_TIME_BUDGET"
                    _pack_now()
                    return {
                        "status": status,
                        "run_dir": str(run_dir),
                        "checkpoint_zip": str(zip_dir / ckpt_zip_name),
                        "done_count": len(load_jsonl_by_id(run_dir / "per_query.jsonl")),
                        "total_count": len(queries),
                    }

        pq_final = load_jsonl_by_id(run_dir / "per_query.jsonl")
        done_count = sum(1 for qid in qids if qid in pq_final)
        status = "complete" if done_count == len(queries) else "partial"
        if failures:
            write_evaluation_bundle(run_dir, failure_rows=failures)
        expected_manifest["wall_s"] = round(perf_counter() - t_start, 3)
        ckpt_path = _pack_now()
        return {
            "status": status,
            "run_dir": str(run_dir),
            "checkpoint_zip": str(ckpt_path),
            "done_count": done_count,
            "total_count": len(queries),
            "failures": failures,
        }
    except BaseException as exc:
        status = "failed"
        failures.append(
            {
                "query_id": "pipeline",
                "stage": "live",
                "error": f"{type(exc).__name__}: {exc} | {traceback.format_exc(limit=3).strip()}",
            }
        )
        try:
            merge_stage_shards(run_dir / "stage1_hypotheses.jsonl", run_dir / ".shards", "stage1_hypotheses")
            merge_stage_shards(run_dir / "stage3_global_logits.jsonl", run_dir / ".shards", "stage3_global_logits")
            merge_stage_shards(run_dir / "lever2_expansion_logits.jsonl", run_dir / ".shards", "lever2_expansion_logits")
            merge_stage_shards(run_dir / "lever2_expansion_logits_k50.jsonl", run_dir / ".shards", "lever2_expansion_logits_k50")
            merge_stage_shards(run_dir / "per_query.jsonl", run_dir / ".shards", "per_query")
            write_evaluation_bundle(run_dir, failure_rows=failures)
            _pack_now()
        except Exception:
            pass
        raise


def _reconstruct_rankings(
    pq_map: dict[str, dict[str, Any]],
    pools: dict[str, list[str]],
    *,
    full_orders: dict[str, list[str]] | None = None,
    dataset_name: str,
    gallery_ids: list[str] | None = None,
) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for qid, rec in pq_map.items():
        ref_id = rec.get("reference_id")
        top: list[str] = []
        seen: set[str] = set()

        def _append_seq(seq) -> None:
            for cid in seq:
                s = str(cid)
                if s == ref_id or s in seen:
                    continue
                seen.add(s)
                top.append(s)

        _append_seq(rec.get("rank_after") or [])
        _append_seq(rec.get("full_ranking_tail") or [])
        _append_seq(pools.get(qid, []))
        if full_orders is not None:
            _append_seq(full_orders.get(qid, []))
        # Ensure CIRCO test export always has at least 50 unique valid COCO IDs even on compact pools.
        if dataset_name == "circo" and gallery_ids is not None and len(top) < 50:
            for cid in gallery_ids:
                s = str(cid)
                if s != ref_id and s not in seen:
                    seen.add(s)
                    top.append(s)
                    if len(top) >= 50:
                        break
        out[qid] = top
    return out


def run_autotest(
    dataset: str,
    mode: str,
    data_dir: Path | str,
    out_root: Path | str,
    *,
    policy: str = "v61_k80",
    run_id: str = "default",
    config_path: Path | str | None = None,
    prev_index_dirs: list[Path] | None = None,
    prev_test_checkpoint_zip: Path | str | None = None,
    max_run_minutes: float | None = None,
    gpus: list[int] | None = None,
    overrides: dict[str, Any] | None = None,
    run_test: bool = False,
    test_policy: str = "m2_margin",
    strict_export: bool | None = None,
    # Optional dependency injection for fast CPU end-to-end tests:
    ds_override: Any = None,
    test_ds_override: Any = None,
    vlm_override: Any = None,
    encode_texts_override: Any = None,
    gallery_override: tuple[list[str], np.ndarray] | None = None,
) -> dict[str, Any]:
    """Final-cell evaluator & optional test runner for `smoke`, `full`, and `cirr test1`.

    - Never fabricates metrics if the main run stopped early (`PARTIAL_TIME_BUDGET`).
    - Uses `full_<qid>` from `stage2_pools.npz` so CIRR `subset@1/2/3` and `test1` keep full rankings.
    - Only runs hidden Test (`CIRCO test.json` / `CIRR test1` after Val) when `run_test=True`.
    - When `dataset='cirr'` and `mode='test1'`, exports `cirr_test1_recall.json` + `cirr_test1_recall_subset.json`.
    - Packs and verifies `<dataset>_<mode>_<policy>_final_bundle.zip` in `checkpoints_zip/`.
    """
    from zscir import data

    if mode == "test1" and dataset != "cirr":
        raise ValueError("mode='test1' is only supported for dataset='cirr'")
    if policy == "all" and dataset == "cirr" and mode == "test1":
        raise ValueError("policy='all' is not supported for unlabeled CIRR test1; choose a single locked policy.")
    if test_policy not in POLICY_NAMES:
        raise ValueError(f"test_policy must be one of {POLICY_NAMES}, got {test_policy!r}")
    eff_test_policy = test_policy if policy == "all" else policy

    cfg, _config_hash, _prompt_hash = resolve_config(config_path, policy_name=policy, overrides=overrides)
    if ds_override is not None:
        ds = ds_override
    else:
        ds = data.load_dataset(dataset, Path(data_dir), mode, int(cfg.get("seed", 17)))

    main_run_dir = build_run_dir(out_root, dataset, ds.split, policy, run_id)
    zip_dir = Path(out_root) / str(cfg.get("checkpoints_zip_dirname", "checkpoints_zip"))
    zipper = CheckpointZipper(zip_dir)

    m_path = main_run_dir / "manifest.json"
    if not m_path.is_file():
        raise FileNotFoundError(f"Main run manifest not found: {m_path}")
    main_manifest = read(m_path)
    if main_manifest.get("status") != "complete":
        ckpt_name = f"{dataset}_{ds.split}_{policy}_checkpoint_latest.zip"
        zip_path = zipper.pack_checkpoint_zip(main_run_dir, ckpt_name)
        return {
            "status": main_manifest.get("status", "partial"),
            "main_run_dir": str(main_run_dir),
            "checkpoint_zip": str(zip_path),
            "done_count": main_manifest.get("done_count", 0),
            "total_count": main_manifest.get("query_count", len(ds.queries)),
            "message": "Main run incomplete (e.g. Kaggle 12h soft-stop). Resume from checkpoint ZIP before autotest.",
        }

    s2_npz_path = main_run_dir / "stage2_pools.npz"
    pq_map = load_jsonl_by_id(main_run_dir / "per_query.jsonl")
    pools, sr_maps = load_stage2_pools_npz(s2_npz_path)
    full_orders = load_stage2_full_orders_npz(s2_npz_path)
    main_rankings = _reconstruct_rankings(pq_map, pools, full_orders=full_orders, dataset_name=dataset)
    main_traces = [pq_map[q["id"]] for q in ds.queries if q["id"] in pq_map]
    main_budget = {
        policy: _summarize_budget(main_traces, extra_wall_s=float(main_manifest.get("wall_s", 0.0)), is_replay=False)
    }

    eval_result: dict[str, Any] | None = None
    extra_dirs: list[tuple[str, Path]] = []
    circo_test_summary: dict[str, Any] | None = None
    cirr_test1_summary: dict[str, Any] | None = None
    eff_strict = (mode in ("full", "test1")) if strict_export is None else bool(strict_export)

    if hasattr(ds, "labels") and ds.labels:
        if policy == "all":
            s3_map = load_jsonl_by_id(main_run_dir / "stage3_global_logits.jsonl")
            l2_k50_map = load_jsonl_by_id(main_run_dir / "lever2_expansion_logits_k50.jsonl")
            l2_k80_map = load_jsonl_by_id(main_run_dir / "lever2_expansion_logits.jsonl")
            rankings_by_method: dict[str, dict[str, list[str]]] = {}
            budgets_by_method: dict[str, dict[str, Any]] = {}
            for pname in POLICY_NAMES:
                p_cfg = apply_policy_preset(cfg, pname)
                p_ranks: dict[str, list[str]] = {}
                p_traces: list[dict[str, Any]] = []
                for q in ds.queries:
                    qid = str(q["id"])
                    tr = replay_query_policy(
                        qid,
                        pools[qid],
                        sr_maps[qid],
                        (s3_map.get(qid) or {}).get("logits") or {},
                        l2_k50_map.get(qid),
                        l2_k80_map.get(qid),
                        p_cfg,
                        reference_id=q["reference"],
                    )
                    full_after = list(tr["rank_after"])
                    seen_after = set(full_after)
                    for cid in full_orders.get(qid, []):
                        if cid != q["reference"] and cid not in seen_after:
                            full_after.append(cid)
                            seen_after.add(cid)
                    p_ranks[qid] = full_after
                    p_traces.append(tr)
                rankings_by_method[pname] = p_ranks
                budgets_by_method[pname] = _summarize_budget(p_traces, is_replay=True)

            eval_result = score_labeled_predictions(
                dataset,
                ds.queries,
                ds.labels,
                rankings_by_method,
                control_method="v61_k80",
                seed=int(cfg.get("seed", 17)),
                bootstrap=int(cfg.get("bootstrap", 10000)),
                budgets_by_method=budgets_by_method,
            )
            combined_budget = [
                {"dataset": dataset, "method": "all_live_gpu_pass", **main_budget[policy]},
                *eval_result["budget_rows"],
            ]
            write_evaluation_bundle(
                main_run_dir,
                metrics_rows=eval_result["metrics_rows"],
                budget_rows=combined_budget,
                paired_ci_rows=eval_result["paired_ci_rows"],
                failure_rows=[],
            )
            export_locked_predictions(
                dataset, ds.split, rankings_by_method[eff_test_policy], main_run_dir / "predictions"
            )
        else:
            eval_result = score_labeled_predictions(
                dataset,
                ds.queries,
                ds.labels,
                {policy: main_rankings},
                control_method=policy,
                seed=int(cfg.get("seed", 17)),
                bootstrap=int(cfg.get("bootstrap", 10000)),
                budgets_by_method=main_budget,
            )
            write_evaluation_bundle(
                main_run_dir,
                metrics_rows=eval_result["metrics_rows"],
                budget_rows=eval_result["budget_rows"],
                paired_ci_rows=eval_result["paired_ci_rows"],
                failure_rows=[],
            )
            export_locked_predictions(dataset, ds.split, main_rankings, main_run_dir / "predictions")
    elif dataset == "cirr" and ds.split == "test1":
        from zscir.cirr import export_cirr_test1

        recall_p, subset_p = export_cirr_test1(
            ds, main_rankings, main_run_dir / "predictions", strict=eff_strict
        )
        write_evaluation_bundle(
            main_run_dir,
            budget_rows=[{"dataset": "cirr_test1", "method": policy, **main_budget[policy]}],
            failure_rows=[],
        )
        cirr_test1_summary = {
            "status": "complete",
            "run_dir": str(main_run_dir),
            "query_count": len(ds.queries),
            "exported": {"recall": str(recall_p), "recall_subset": str(subset_p)},
        }

    # Only run hidden Test splits when explicitly requested (`run_test=True` / `--run-test`).
    if dataset == "circo" and run_test:
        reuse_indexes = list(prev_index_dirs or [])
        val_idx_dir = main_run_dir / "index"
        if (val_idx_dir / "embeddings.npy").is_file() and (val_idx_dir / "gallery_ids.json").is_file():
            reuse_indexes.insert(0, val_idx_dir)

        if test_ds_override is not None:
            test_ds = test_ds_override
        else:
            test_ds = load_circo_test_split(
                data_dir,
                mode=mode,
                smoke_limit=int(cfg.get("smoke_test_queries", 10)),
                seed=int(cfg.get("seed", 17)),
                strict=(mode == "full"),
                reuse_full_gallery=True,
            )

        test_live = run_live_pipeline(
            "circo",
            mode,
            data_dir,
            out_root,
            policy=eff_test_policy,
            run_id=run_id,
            config_path=config_path,
            prev_checkpoint_zip=prev_test_checkpoint_zip,
            prev_index_dirs=reuse_indexes,
            max_run_minutes=max_run_minutes,
            gpus=gpus,
            overrides=overrides,
            is_circo_test=True,
            ds_override=test_ds,
            vlm_override=vlm_override,
            encode_texts_override=encode_texts_override,
            gallery_override=gallery_override,
        )
        test_run_dir = Path(test_live["run_dir"])
        if test_live["status"] != "complete":
            return {
                "status": test_live["status"],
                "main_run_dir": str(main_run_dir),
                "circo_test": test_live,
                "message": "Val completed & scored; CIRCO test stopped early for resume via checkpoint ZIP.",
            }

        test_s2_path = test_run_dir / "stage2_pools.npz"
        test_pq = load_jsonl_by_id(test_run_dir / "per_query.jsonl")
        test_pools, _ = load_stage2_pools_npz(test_s2_path)
        test_full = load_stage2_full_orders_npz(test_s2_path)
        test_rankings = _reconstruct_rankings(
            test_pq,
            test_pools,
            full_orders=test_full,
            dataset_name="circo",
            gallery_ids=sorted(test_ds.gallery.keys()),
        )
        exported = export_circo_test(
            test_ds,
            test_rankings,
            test_run_dir / "predictions",
            strict=(mode == "full") if strict_export is None else bool(strict_export),
            make_zip=True,
        )
        test_budget = _summarize_budget(
            [test_pq[q["id"]] for q in test_ds.queries if q["id"] in test_pq],
            is_replay=False,
        )
        write_evaluation_bundle(
            test_run_dir,
            budget_rows=[{"dataset": "circo_test", "method": eff_test_policy, **test_budget}],
            failure_rows=[],
        )
        extra_dirs.append(("circo_test", test_run_dir))
        circo_test_summary = {
            "status": "complete",
            "run_dir": str(test_run_dir),
            "policy": eff_test_policy,
            "query_count": len(test_ds.queries),
            "exported": {k: str(v) for k, v in exported.items()},
            "checkpoint_zip": test_live["checkpoint_zip"],
        }
    elif dataset == "cirr" and ds.split == "val" and run_test:
        from zscir.cirr import export_cirr_test1

        test_live = run_live_pipeline(
            "cirr",
            "test1",
            data_dir,
            out_root,
            policy=eff_test_policy,
            run_id=run_id,
            config_path=config_path,
            prev_checkpoint_zip=prev_test_checkpoint_zip,
            prev_index_dirs=prev_index_dirs,
            max_run_minutes=max_run_minutes,
            gpus=gpus,
            overrides=overrides,
            ds_override=test_ds_override,
            vlm_override=vlm_override,
            encode_texts_override=encode_texts_override,
            gallery_override=gallery_override,
        )
        test_run_dir = Path(test_live["run_dir"])
        if test_live["status"] != "complete":
            return {
                "status": test_live["status"],
                "main_run_dir": str(main_run_dir),
                "cirr_test1": test_live,
                "message": "CIRR Val completed & scored; test1 stopped early for resume via checkpoint ZIP.",
            }
        test_ds = test_ds_override if test_ds_override is not None else data.load_dataset("cirr", Path(data_dir), "test1", int(cfg.get("seed", 17)))
        test_s2_path = test_run_dir / "stage2_pools.npz"
        test_pq = load_jsonl_by_id(test_run_dir / "per_query.jsonl")
        test_pools, _ = load_stage2_pools_npz(test_s2_path)
        test_full = load_stage2_full_orders_npz(test_s2_path)
        test_rankings = _reconstruct_rankings(
            test_pq,
            test_pools,
            full_orders=test_full,
            dataset_name="cirr",
        )
        recall_p, subset_p = export_cirr_test1(
            test_ds, test_rankings, test_run_dir / "predictions", strict=eff_strict
        )
        test_budget = _summarize_budget(
            [test_pq[q["id"]] for q in test_ds.queries if q["id"] in test_pq],
            is_replay=False,
        )
        write_evaluation_bundle(
            test_run_dir,
            budget_rows=[{"dataset": "cirr_test1", "method": eff_test_policy, **test_budget}],
            failure_rows=[],
        )
        extra_dirs.append(("cirr_test1", test_run_dir))
        cirr_test1_summary = {
            "status": "complete",
            "run_dir": str(test_run_dir),
            "policy": eff_test_policy,
            "query_count": len(test_ds.queries),
            "exported": {"recall": str(recall_p), "recall_subset": str(subset_p)},
            "checkpoint_zip": test_live["checkpoint_zip"],
        }

    final_zip_name = f"{dataset}_{ds.split}_{policy}_final_bundle.zip" if ds.split == "test1" else f"{dataset}_{mode}_{policy}_final_bundle.zip"
    final_zip = zipper.pack_checkpoint_zip(main_run_dir, final_zip_name, extra_dirs=extra_dirs)
    return {
        "status": "complete",
        "dataset": dataset,
        "mode": mode,
        "policy": policy,
        "main_run_dir": str(main_run_dir),
        "final_bundle_zip": str(final_zip),
        "metrics_rows": eval_result["metrics_rows"] if eval_result else [],
        "circo_test": circo_test_summary,
        "cirr_test1": cirr_test1_summary,
    }


def _worker_main(args: argparse.Namespace) -> None:
    from cer.run import _make_clip_text_encoder
    from cer.vlm import QwenCERAdapter
    from zscir import data

    cfg = read(args.cfg_file)
    if args.mode == "test1" and args.dataset != "cirr":
        raise ValueError("mode='test1' is only supported for dataset='cirr'")
    if args.circo_test:
        ds = load_circo_test_split(
            args.data_dir,
            mode=args.mode,
            smoke_limit=int(cfg.get("smoke_test_queries", 10)),
            seed=int(cfg.get("seed", 17)),
            strict=(args.mode == "full"),
            reuse_full_gallery=True,
        )
    else:
        ds = data.load_dataset(args.dataset, Path(args.data_dir), args.mode, int(cfg.get("seed", 17)))

    q_by_id = {str(q["id"]): q for q in ds.queries}
    qids = [str(x) for x in read(args.qids_file)]
    queries = [q_by_id[qid] for qid in qids if qid in q_by_id]
    run_dir = Path(args.run_dir)
    shard_dir = run_dir / ".shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    deadline = (monotonic() + float(args.max_run_minutes) * 60.0) if args.max_run_minutes is not None else None
    vlm = QwenCERAdapter(cfg, device_index=0)

    if args.worker_stage == "stage1_hypotheses":
        canon_map = load_jsonl_by_id(run_dir / "stage1_hypotheses.jsonl")
        shard_out = shard_dir / f"stage1_hypotheses_rank{args.rank}.jsonl"
        done_ids = set(canon_map) | set(load_jsonl_by_id(shard_out))
        ok = _run_stage1_worker(ds, queries, vlm, shard_out, cfg, done_ids=done_ids, deadline=deadline)
        if not ok:
            sys.exit(3)
    elif args.worker_stage == "stage3_policy":
        vlm.verify_gpu_seconds = 0.0
        gallery_ids = read(run_dir / "index" / "gallery_ids.json")
        vectors = np.load(run_dir / "index" / "embeddings.npy", allow_pickle=False)
        hub_p = run_dir / "index" / "hubness.npy"
        hubness = np.load(hub_p, allow_pickle=False) if hub_p.is_file() else None
        s1_map = load_jsonl_by_id(run_dir / "stage1_hypotheses.jsonl")
        pools, sr_maps = load_stage2_pools_npz(run_dir / "stage2_pools.npz")
        existing_s3 = load_jsonl_by_id(run_dir / "stage3_global_logits.jsonl")
        existing_l2 = load_jsonl_by_id(run_dir / "lever2_expansion_logits.jsonl")
        existing_l2_k50 = load_jsonl_by_id(run_dir / "lever2_expansion_logits_k50.jsonl")
        existing_pq = load_jsonl_by_id(run_dir / "per_query.jsonl")
        s3_shard = shard_dir / f"stage3_global_logits_rank{args.rank}.jsonl"
        l2_shard = shard_dir / f"lever2_expansion_logits_rank{args.rank}.jsonl"
        l2_k50_shard = shard_dir / f"lever2_expansion_logits_k50_rank{args.rank}.jsonl"
        pq_shard = shard_dir / f"per_query_rank{args.rank}.jsonl"
        existing_s3.update(load_jsonl_by_id(s3_shard))
        existing_l2.update(load_jsonl_by_id(l2_shard))
        existing_l2_k50.update(load_jsonl_by_id(l2_k50_shard))
        existing_pq.update(load_jsonl_by_id(pq_shard))
        encode_texts = _make_clip_text_encoder(cfg, device="cpu")
        ok, _failures = _run_stage3_policy_worker(
            ds,
            queries,
            vectors,
            gallery_ids,
            hubness,
            s1_map,
            pools,
            sr_maps,
            vlm,
            cfg,
            s3_out=s3_shard,
            l2_out=l2_shard,
            pq_out=pq_shard,
            existing_s3=existing_s3,
            existing_l2=existing_l2,
            existing_pq=existing_pq,
            l2_k50_out=l2_k50_shard,
            existing_l2_k50=existing_l2_k50,
            encode_texts=encode_texts,
            deadline=deadline,
            zip_every_queries=int(cfg.get("zip_every_queries", 25)),
            zip_every_minutes=float(cfg.get("zip_every_minutes", 25.0)),
        )
        if not ok:
            sys.exit(3)
    else:
        raise ValueError(f"Unknown worker stage: {args.worker_stage!r}")


def _build_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if getattr(args, "genecis_prompt_mode", None):
        overrides["genecis_prompt_mode"] = args.genecis_prompt_mode
    if getattr(args, "fashioniq_structured_prompt", False):
        overrides["fashioniq_structured_prompt"] = True
    if getattr(args, "fashioniq_multi_caption_r1", False):
        overrides["fashioniq_multi_caption_r1"] = True
    if getattr(args, "m2_margin", None) is not None:
        overrides["m2_expansion_margin"] = float(args.m2_margin)
    if getattr(args, "verify_batch_size", None) is not None:
        overrides["verify_batch_size"] = int(args.verify_batch_size)
    return overrides


def main() -> None:
    parser = argparse.ArgumentParser(description="VARE-CIR V7 unified runner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_rep = sub.add_parser("replay", help="CPU-only replay over read-only cache_v61")
    p_rep.add_argument("--v61-cache-dir", required=True)
    p_rep.add_argument("--data-dir", help="CIRCO root, optional when Val is bundled with the cache")
    p_rep.add_argument("--out-root", required=True)
    p_rep.add_argument("--config")
    p_rep.add_argument("--run-id", default="replay_v7")
    p_rep.add_argument("--bootstrap", type=int)
    p_rep.add_argument("--no-strict", action="store_true")

    def _add_common_live(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dataset", default="circo", choices=("circo", "cirr", "fashioniq", "genecis"))
        p.add_argument("--mode", default="smoke", choices=("smoke", "full", "test1"))
        p.add_argument("--policy", default="v61_k80", choices=CLI_POLICY_CHOICES)
        p.add_argument("--data-dir", required=True)
        p.add_argument("--out-root", required=True)
        p.add_argument("--run-id", default="default")
        p.add_argument("--config")
        p.add_argument("--prev-index", action="append", default=[])
        p.add_argument("--max-run-minutes", type=float)
        p.add_argument("--gpus", default="")
        p.add_argument("--genecis-prompt-mode", choices=("generic", "task_aware"))
        p.add_argument("--fashioniq-structured-prompt", action="store_true")
        p.add_argument("--fashioniq-multi-caption-r1", action="store_true")
        p.add_argument("--m2-margin", type=float)
        p.add_argument("--verify-batch-size", type=int)

    p_live = sub.add_parser("live", help="Run live V7 pipeline with rolling checkpoint ZIPs")
    _add_common_live(p_live)
    p_live.add_argument("--stages", default="index,stage1,stage2,stage3_policy")
    p_live.add_argument("--prev-checkpoint-zip")
    p_live.add_argument("--zip-every-minutes", type=float)
    p_live.add_argument("--zip-every-queries", type=int)
    p_live.add_argument("--categories", default="")
    p_live.add_argument("--tasks", default="")
    p_live.add_argument("--max-queries", type=int)

    p_auto = sub.add_parser("autotest", help="Final-cell auto-test, evaluation, export, and final bundle ZIP")
    _add_common_live(p_auto)
    p_auto.add_argument("--prev-test-checkpoint-zip")
    p_auto.add_argument("--run-test", action="store_true", help="Also run hidden Test split (CIRCO test.json / CIRR test1) after Val")
    p_auto.add_argument("--test-policy", default="m2_margin", choices=POLICY_NAMES, help="Locked single policy used for hidden Test when --policy=all")

    p_w = sub.add_parser("_worker", help=argparse.SUPPRESS)
    p_w.add_argument("--worker-stage", required=True)
    p_w.add_argument("--dataset", required=True)
    p_w.add_argument("--mode", required=True)
    p_w.add_argument("--data-dir", required=True)
    p_w.add_argument("--run-dir", required=True)
    p_w.add_argument("--cfg-file", required=True)
    p_w.add_argument("--qids-file", required=True)
    p_w.add_argument("--rank", type=int, default=0)
    p_w.add_argument("--circo-test", action="store_true")
    p_w.add_argument("--max-run-minutes", type=float)
    p_w.add_argument("--zip-dir")

    args = parser.parse_args()
    if args.command == "_worker":
        _worker_main(args)
        return
    if args.command == "replay":
        res = run_replay(
            args.v61_cache_dir,
            args.data_dir,
            args.out_root,
            config_path=args.config,
            run_id=args.run_id,
            bootstrap=args.bootstrap,
            strict_cache=(not args.no_strict),
        )
        print(json.dumps({"run_dir": res["run_dir"], "zip_path": res["zip_path"], "v61_anchor_ok": res["v61_anchor_ok"]}, indent=2))
        return

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else None
    prev_idx = [Path(p) for p in args.prev_index if p]
    overrides = _build_overrides(args)

    if args.command == "live":
        res = run_live_pipeline(
            args.dataset,
            args.mode,
            args.data_dir,
            args.out_root,
            policy=args.policy,
            run_id=args.run_id,
            config_path=args.config,
            prev_checkpoint_zip=args.prev_checkpoint_zip,
            prev_index_dirs=prev_idx,
            stages=[s.strip() for s in args.stages.split(",") if s.strip()],
            max_run_minutes=args.max_run_minutes,
            zip_every_minutes=args.zip_every_minutes,
            zip_every_queries=args.zip_every_queries,
            categories=[c for c in args.categories.split(",") if c.strip()] or None,
            tasks=[t for t in args.tasks.split(",") if t.strip()] or None,
            max_queries=args.max_queries,
            gpus=gpus,
            overrides=overrides,
        )
        print(json.dumps(res, indent=2), flush=True)
        return

    if args.command == "autotest":
        res = run_autotest(
            args.dataset,
            args.mode,
            args.data_dir,
            args.out_root,
            policy=args.policy,
            run_id=args.run_id,
            config_path=args.config,
            prev_index_dirs=prev_idx,
            prev_test_checkpoint_zip=args.prev_test_checkpoint_zip,
            max_run_minutes=args.max_run_minutes,
            gpus=gpus,
            overrides=overrides,
            run_test=bool(args.run_test),
            test_policy=args.test_policy,
        )
        print(json.dumps(res, indent=2), flush=True)


if __name__ == "__main__":
    main()
