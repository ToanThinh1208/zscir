"""Multi-GPU T4x2 orchestrator and checkpoint-resume CLI for CER-CIR (ZSCIR v6).

All stages write compact JSONL/NPZ caches with instant resume so every ablation can
later be re-evaluated on CPU in <2 seconds without spending GPU time.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from zscir.common import atomic, lines, read, save

from .config import PROMPTS, make_config
from .index import _load_openclip, compute_i2i_hubness, fast_validate_queries, resolve_or_build_index
from .retrieval import (
    expand_contrastive_rocchio,
    expand_real_i2i,
    expand_reflection_t2i,
    retrieve_role_multivector,
)
from .schema import parse_cer_initial, parse_reflect
from .scoring import evaluate_cache, format_report, load_stage2_pools, rank_tier1, rank_tier2_cf
from .vlm import QwenCERAdapter


def _load_jsonl_map(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    out: dict[str, dict] = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                out[str(rec["id"])] = rec
            except (ValueError, KeyError):
                continue
    return out


def _append_jsonl_record(path: Path, rec: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        f.flush()


def _merge_record(stage_name: str, existing: dict | None, incoming: dict) -> dict:
    if existing is None or stage_name != "stage3_global_logits":
        return incoming
    merged = dict(existing)
    merged.update({k: v for k, v in incoming.items() if k != "logits"})
    logits = dict(existing.get("logits") or {})
    logits.update(incoming.get("logits") or {})
    merged["logits"] = logits
    return merged


def _merge_stage_shards(canonical: Path, shard_dir: Path, stage_name: str) -> dict[str, dict]:
    merged = _load_jsonl_map(canonical)
    shard_files = sorted(shard_dir.glob(f"{stage_name}_rank*.jsonl"))
    for sf in shard_files:
        for qid, rec in _load_jsonl_map(sf).items():
            merged[qid] = _merge_record(stage_name, merged.get(qid), rec)
    if merged:
        with atomic(canonical) as f:
            for qid in sorted(merged):
                f.write(json.dumps(merged[qid], ensure_ascii=False, separators=(",", ":")) + "\n")
    for sf in shard_files:
        sf.unlink(missing_ok=True)
    return merged


def _make_clip_text_encoder(cfg: dict, device: str | None = None):
    import torch

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model, _, tokenizer = _load_openclip(cfg, device)
    batch_size = int(cfg.get("clip_text_batch", 64))

    def encode_texts(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), dtype=np.float32)
        rows = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                toks = tokenizer(texts[start : start + batch_size]).to(device)
                if device.startswith("cuda"):
                    with torch.autocast(device_type="cuda", dtype=torch.float16):
                        feats = model.encode_text(toks)
                else:
                    feats = model.encode_text(toks)
                feats = feats.float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                rows.append(feats.cpu().numpy())
        return np.concatenate(rows, axis=0).astype(np.float32)

    return encode_texts


def _format_global_prompt(cfg: dict, q: dict, hyp: dict, prompt_mode: str | None = None) -> tuple[bool, str]:
    mode = prompt_mode or cfg.get("verify_prompt_mode", "ref_cand")
    if mode == "cand_qcore":
        return False, PROMPTS["verify_global_cand_qcore"].format(q_core=hyp["q_core"])
    return True, PROMPTS["verify_global_ref_cand"].format(instruction=q["instruction"])


def _run_stage1_worker(ds, queries: list[dict], vlm: QwenCERAdapter, out_path: Path, cfg: dict) -> None:
    done_ids = set(_load_jsonl_map(out_path))
    pending = [q for q in queries if q["id"] not in done_ids]
    t0 = perf_counter()
    for idx, q in enumerate(pending, start=1):
        ref_img = ds.gallery[q["reference"]].open()
        prompt = f"Requested visual edit: {json.dumps(q['instruction'], ensure_ascii=False)}\n{PROMPTS['cer_initial']}"
        raw = vlm.generate_json(
            prompt,
            [ref_img],
            max_new_tokens=int(cfg.get("max_new_tokens", 96)),
            max_pixels=int(cfg.get("init_max_pixels", 401408)),
        )
        parsed = parse_cer_initial(raw, q["instruction"])
        rec = {"id": q["id"], **parsed}
        _append_jsonl_record(out_path, rec)
        if idx % 10 == 0 or idx == len(pending):
            print(f"[cer:stage1] {idx}/{len(pending)} ({(perf_counter() - t0) / idx:.2f}s/q)", flush=True)


def run_stage2_retrieval(
    ds,
    queries: list[dict],
    gallery_ids: list[str],
    vectors: np.ndarray,
    hubness: np.ndarray | None,
    stage1_map: dict[str, dict],
    out_npz: Path,
    cfg: dict,
    *,
    encode_texts=None,
) -> tuple[dict[str, list[str]], dict[str, dict[str, float]]]:
    """Run Lever 1 (Role-Aware Multi-Vector Retrieval + Hubness) and save compact NPZ."""
    if encode_texts is None:
        encode_texts = _make_clip_text_encoder(cfg)
    lookup = {iid: idx for idx, iid in enumerate(gallery_ids)}
    t0 = perf_counter()
    save_dict: dict[str, np.ndarray] = {}
    pools: dict[str, list[str]] = {}
    sr_maps: dict[str, dict[str, float]] = {}
    valid_qids: list[str] = []

    for idx, q in enumerate(queries, start=1):
        qid = q["id"]
        if qid not in stage1_map:
            continue
        hyp = stage1_map[qid]
        q_pool = ds.pool(q)
        res = retrieve_role_multivector(
            q_pool,
            vectors,
            lookup,
            q["reference"],
            hyp,
            encode_texts,
            cfg,
            hubness=hubness,
            instruction=q["instruction"],
        )
        valid_qids.append(qid)
        pools[qid] = res["pool_ids"]
        sr_maps[qid] = res["s_r"]
        save_dict[f"ids_{qid}"] = np.asarray(res["pool_ids"])
        save_dict[f"sr_{qid}"] = np.asarray([res["s_r"][c] for c in res["pool_ids"]], dtype=np.float32)
        if idx % 50 == 0 or idx == len(queries):
            print(f"[cer:stage2] {idx}/{len(queries)} ({perf_counter() - t0:.1f}s)", flush=True)

    save_dict["qids"] = np.asarray(valid_qids)
    with atomic(out_npz, binary=True) as f:
        np.savez_compressed(f, **save_dict)
    print(f"[cer:stage2] Saved {len(valid_qids)} pools -> {out_npz} ({perf_counter() - t0:.1f}s)", flush=True)
    return pools, sr_maps


def _run_stage3_worker(
    ds,
    queries: list[dict],
    stage1_map: dict[str, dict],
    pools: dict[str, list[str]],
    vlm: QwenCERAdapter,
    out_path: Path,
    cfg: dict,
    *,
    prompt_mode: str | None = None,
    canonical_map: dict[str, dict] | None = None,
) -> None:
    """Score Stage 3 Global Log-Odds with per-`(qid, cid)` incremental resume."""
    k1 = int(cfg.get("k1", 50))
    max_pixels = int(cfg.get("verify_max_pixels", 150528))
    bs = int(cfg.get("verify_batch_size", 4))
    mode_used = prompt_mode or cfg.get("verify_prompt_mode", "ref_cand")

    prev_map: dict[str, dict] = {}
    if canonical_map:
        for qid, rec in canonical_map.items():
            prev_map[qid] = _merge_record("stage3_global_logits", prev_map.get(qid), rec)
    for qid, rec in _load_jsonl_map(out_path).items():
        prev_map[qid] = _merge_record("stage3_global_logits", prev_map.get(qid), rec)

    pending: list[tuple[dict, list[str], dict[str, float]]] = []
    for q in queries:
        qid = q["id"]
        if qid not in pools or qid not in stage1_map:
            continue
        cands = pools[qid][:k1]
        prev_logits = dict((prev_map.get(qid) or {}).get("logits") or {})
        missing = [cid for cid in cands if cid not in prev_logits]
        if missing:
            pending.append((q, missing, prev_logits))

    t0 = perf_counter()
    pairs_done = 0

    for idx, (q, missing_cands, prev_logits) in enumerate(pending, start=1):
        qid = q["id"]
        hyp = stage1_map[qid]
        use_ref, prompt = _format_global_prompt(cfg, q, hyp, prompt_mode=mode_used)
        ref_img = ds.gallery[q["reference"]].open() if use_ref else None
        items = []
        for cid in missing_cands:
            c_img = ds.gallery[cid].open()
            items.append(([ref_img, c_img] if use_ref else [c_img], prompt))
        scores = vlm.score_yesno_batch(items, max_pixels=max_pixels, batch_size=bs)
        merged_logits = dict(prev_logits)
        for cid, s in zip(missing_cands, scores):
            merged_logits[cid] = float(s)
        rec = {
            "id": qid,
            "prompt_mode": mode_used,
            "logits": merged_logits,
        }
        _append_jsonl_record(out_path, rec)
        pairs_done += len(missing_cands)
        if idx % 10 == 0 or idx == len(pending):
            dt = perf_counter() - t0
            print(
                f"[cer:stage3] {idx}/{len(pending)} ({dt / max(1, pairs_done) * 1000:.0f} ms/pair, {dt:.1f}s)",
                flush=True,
            )


def _select_hard_negatives(
    pool_ids: list[str],
    l_glob: dict[str, float],
    *,
    top_m: int = 20,
    max_k: int = 10,
    neg_tau: float = -1.0,
) -> list[str]:
    """Select top Stage 2 candidates strongly rejected by the Stage 3 VLM."""
    top_slice = [cid for cid in pool_ids[:top_m] if cid in l_glob]
    strong = sorted((cid for cid in top_slice if float(l_glob[cid]) <= neg_tau), key=lambda c: float(l_glob[c]))
    picked = strong[:max_k]
    if len(picked) < min(3, max_k):
        picked_set = set(picked)
        backfill = sorted(
            (cid for cid in top_slice if cid not in picked_set and float(l_glob[cid]) < 0.0),
            key=lambda c: float(l_glob[c]),
        )
        picked.extend(backfill[: min(3, max_k) - len(picked)])
    return picked


def _run_lever2_worker(
    ds,
    queries: list[dict],
    gallery_ids: list[str],
    vectors: np.ndarray,
    hubness: np.ndarray | None,
    stage1_map: dict[str, dict],
    pools: dict[str, list[str]],
    sr_maps: dict[str, dict[str, float]],
    stage3_map: dict[str, dict],
    vlm: QwenCERAdapter,
    out_path: Path,
    cfg: dict,
    *,
    encode_texts=None,
) -> None:
    """Lever 2 v2 (Main Model): 3-regime adaptive Real-I2I + Contrastive Rocchio + 2-Hop Rescue."""
    done_ids = set(_load_jsonl_map(out_path))
    pending = [
        q
        for q in queries
        if q["id"] not in done_ids and q["id"] in stage3_map and q["id"] in pools and q["id"] in stage1_map
    ]
    if not pending:
        return
    lookup = {iid: idx for idx, iid in enumerate(gallery_ids)}
    k1 = int(cfg.get("k1", 50))
    w_r = float(cfg.get("w_r", 0.10))
    z_clip = float(cfg.get("z_clip", 5.0))
    tau_anchor = float(cfg.get("tau_anchor", 1.5))
    tau_reflect = float(cfg.get("tau_reflect", 0.0))
    max_anchors = int(cfg.get("max_anchors", 3))
    real_i2i_k = int(cfg.get("real_i2i_k", 20))
    real_i2i_agg = str(cfg.get("real_i2i_aggregate", "per_anchor_max"))
    beta_high = float(cfg.get("beta_anchor_high", 0.15))
    beta_mid = float(cfg.get("beta_anchor_mid", 0.25))
    hybrid_i2i_k = int(cfg.get("hybrid_i2i_k", 10))
    hybrid_rocchio_k = int(cfg.get("hybrid_rocchio_k", 10))
    low_expand_k = int(cfg.get("low_expand_k", 20))
    low_mode = str(cfg.get("lever2_low_mode", "rocchio"))
    rocchio_init_alpha = float(cfg.get("rocchio_init_alpha", 0.75))
    r1_slerp_alpha = float(cfg.get("r1_slerp_alpha", 0.80))
    rocchio_pos_w = float(cfg.get("rocchio_pos_weight", 0.35))
    rocchio_neg_w_mid = float(cfg.get("rocchio_neg_weight_mid", 0.25))
    rocchio_neg_w_low = float(cfg.get("rocchio_neg_weight_low", 0.30))
    rocchio_neg_top_m = int(cfg.get("rocchio_neg_top_m", 20))
    rocchio_neg_max_k = int(cfg.get("rocchio_neg_max_k", 10))
    rocchio_neg_tau = float(cfg.get("rocchio_neg_tau", -1.0))
    enable_2hop = bool(cfg.get("enable_2hop_rescue", True))
    two_hop_k = int(cfg.get("two_hop_k", 10))
    reflect_fb_k = int(cfg.get("reflect_feedback_k", 3))
    reflect_new_k = int(cfg.get("reflect_new_k", 15))
    max_pixels = int(cfg.get("verify_max_pixels", 150528))
    bs = int(cfg.get("verify_batch_size", 4))
    hub_gamma = float(cfg.get("hubness_gamma", 0.0))

    def _get_text_encoder():
        nonlocal encode_texts
        if encode_texts is None:
            # Keep CLIP text encoding on CPU so Qwen2.5-VL-7B keeps full T4 VRAM.
            encode_texts = _make_clip_text_encoder(cfg, device="cpu")
        return encode_texts

    t0 = perf_counter()
    for idx, q in enumerate(pending, start=1):
        qid = q["id"]
        hyp = stage1_map[qid]
        l_glob = stage3_map[qid]["logits"]
        t1_rank, _ = rank_tier1(pools[qid], sr_maps[qid], l_glob, cutoff_k=k1, w_r=w_r, z_clip=z_clip)
        already_seen = set(pools[qid][:k1]) | set(l_glob.keys())
        max_l = max(float(v) for v in l_glob.values()) if l_glob else -1e9
        q_pool = ds.pool(q)
        hard_negs = _select_hard_negatives(
            pools[qid], l_glob, top_m=rocchio_neg_top_m, max_k=rocchio_neg_max_k, neg_tau=rocchio_neg_tau
        )

        # Lazily encode q_core and instruction once on CPU for semantic steering / Rocchio.
        need_vecs = (
            (max_l >= tau_anchor and beta_high > 0.0)
            or (max_l < tau_anchor and (low_mode == "rocchio" or max_l >= tau_reflect))
        )
        q_core_vec = None
        instr_vec = None
        if need_vecs:
            enc = _get_text_encoder()
            q_core_text = str(hyp.get("q_core") or q["instruction"])
            instr_text = str(q["instruction"])
            if q_core_text == instr_text:
                v0 = enc([q_core_text])[0]
                q_core_vec = v0
                instr_vec = v0
            else:
                vs = enc([q_core_text, instr_text])
                q_core_vec, instr_vec = vs[0], vs[1]

        mode = "none"
        anchor_ids: list[str] = []
        q_reflect: str | None = None
        new_ids_i2i: list[str] = []
        new_ids_rocchio: list[str] = []
        new_ids_reflect: list[str] = []
        new_ids_2hop: list[str] = []

        if max_l >= tau_anchor:
            # Regime 1: High confidence -> Semantic-Guided Per-Anchor Real-I2I
            mode = "real_i2i"
            candidates = [cid for cid in t1_rank if cid in l_glob and float(l_glob[cid]) >= tau_anchor][:max_anchors]
            if not candidates:
                candidates = t1_rank[:1]
            anchor_ids = candidates
            weights = [max(1e-3, float(l_glob[c]) - tau_anchor + 1.0) for c in candidates]
            new_ids_i2i, _ = expand_real_i2i(
                q_pool,
                vectors,
                lookup,
                q["reference"],
                candidates,
                weights,
                already_seen,
                top_k=real_i2i_k,
                q_core_vec=q_core_vec,
                beta_anchor=beta_high,
                aggregate=real_i2i_agg,
                hubness=hubness,
                hubness_gamma=hub_gamma,
            )
        elif max_l >= tau_reflect:
            # Regime 2: Borderline / near-miss -> Hybrid (Per-Anchor Real-I2I + Contrastive Rocchio)
            mode = "hybrid"
            candidates = [cid for cid in t1_rank if cid in l_glob][: min(2, max_anchors)]
            anchor_ids = candidates
            weights = [max(0.1, float(l_glob[c]) - tau_reflect + 0.5) for c in candidates]
            new_ids_i2i, _ = expand_real_i2i(
                q_pool,
                vectors,
                lookup,
                q["reference"],
                candidates,
                weights,
                already_seen,
                top_k=hybrid_i2i_k,
                q_core_vec=q_core_vec,
                beta_anchor=beta_mid,
                aggregate=real_i2i_agg,
                hubness=hubness,
                hubness_gamma=hub_gamma,
            )
            seen_after_i2i = already_seen | set(new_ids_i2i)
            new_ids_rocchio, _ = expand_contrastive_rocchio(
                q_pool,
                vectors,
                lookup,
                q["reference"],
                q_core_vec,
                instr_vec,
                candidates,
                weights,
                hard_negs,
                seen_after_i2i,
                top_k=hybrid_rocchio_k,
                init_alpha=rocchio_init_alpha,
                r1_alpha=r1_slerp_alpha,
                pos_weight=rocchio_pos_w,
                neg_weight=rocchio_neg_w_mid,
                use_r1_branch=False,
                hubness=hubness,
                hubness_gamma=hub_gamma,
            )
        elif low_mode == "reflect":
            # Optional Regime 3 ablation: VLM 4-image reflection + ref-preserving SLERP retrieval
            mode = "reflect"
            ref_img = ds.gallery[q["reference"]].open()
            fb_ids = t1_rank[:reflect_fb_k]
            fb_imgs = [ds.gallery[c].open() for c in fb_ids]
            r_prompt = PROMPTS["reflect"].format(
                instruction=q["instruction"],
                q_core=hyp["q_core"],
            )
            raw_r = vlm.generate_json(
                r_prompt,
                [ref_img, *fb_imgs],
                max_new_tokens=160,
                max_pixels=int(cfg.get("verify_max_pixels", 150528)),
            )
            parsed_r = parse_reflect(raw_r, hyp["q_core"])
            q_reflect = parsed_r["q_reflect"]
            new_ids_reflect, _ = expand_reflection_t2i(
                q_pool,
                vectors,
                lookup,
                q["reference"],
                parsed_r["q_reflect"],
                parsed_r["edit_phrases"],
                _get_text_encoder(),
                already_seen,
                top_k=reflect_new_k,
                hubness=hubness,
                hubness_gamma=hub_gamma,
            )
        else:
            # Regime 3 default (minimal-load): Negative-Contrastive Rocchio + R1-SLERP rescue branch
            mode = "rocchio_neg"
            new_ids_rocchio, _ = expand_contrastive_rocchio(
                q_pool,
                vectors,
                lookup,
                q["reference"],
                q_core_vec,
                instr_vec,
                [],
                [],
                hard_negs,
                already_seen,
                top_k=low_expand_k,
                init_alpha=rocchio_init_alpha,
                r1_alpha=r1_slerp_alpha,
                pos_weight=0.0,
                neg_weight=rocchio_neg_w_low,
                use_r1_branch=True,
                hubness=hubness,
                hubness_gamma=hub_gamma,
            )

        new_ids = list(dict.fromkeys([*new_ids_i2i, *new_ids_rocchio, *new_ids_reflect]))
        extra_logits: dict[str, float] = {}
        use_ref, prompt = _format_global_prompt(cfg, q, hyp)
        ref_img = ds.gallery[q["reference"]].open() if (use_ref and (new_ids or enable_2hop)) else None

        def _score_ids(cand_list: list[str]) -> dict[str, float]:
            if not cand_list:
                return {}
            items = [
                ([ref_img, ds.gallery[cid].open()] if use_ref else [ds.gallery[cid].open()], prompt)
                for cid in cand_list
            ]
            scores = vlm.score_yesno_batch(items, max_pixels=max_pixels, batch_size=bs)
            return {cid: float(s) for cid, s in zip(cand_list, scores)}

        if new_ids:
            extra_logits.update(_score_ids(new_ids))

        # 2-Hop Rescue (0 VLM generation): expand Real-I2I around newly discovered high-confidence anchors.
        if enable_2hop and mode in ("hybrid", "rocchio_neg", "reflect") and extra_logits:
            rescued = sorted(
                ((cid, score) for cid, score in extra_logits.items() if score >= tau_anchor),
                key=lambda item: -item[1],
            )[:2]
            if rescued:
                hop_anchors = [cid for cid, _ in rescued]
                hop_weights = [max(1e-3, sc - tau_anchor + 1.0) for _, sc in rescued]
                seen_hop = already_seen | set(new_ids)
                new_ids_2hop, _ = expand_real_i2i(
                    q_pool,
                    vectors,
                    lookup,
                    q["reference"],
                    hop_anchors,
                    hop_weights,
                    seen_hop,
                    top_k=two_hop_k,
                    q_core_vec=q_core_vec,
                    beta_anchor=beta_high,
                    aggregate=real_i2i_agg,
                    hubness=hubness,
                    hubness_gamma=hub_gamma,
                )
                if new_ids_2hop:
                    extra_logits.update(_score_ids(new_ids_2hop))
                    new_ids = list(dict.fromkeys([*new_ids, *new_ids_2hop]))

        rec = {
            "id": qid,
            "mode": mode,
            "anchors": anchor_ids,
            "q_reflect": q_reflect,
            "hard_neg_count": len(hard_negs),
            "new_ids_i2i": new_ids_i2i,
            "new_ids_rocchio": new_ids_rocchio,
            "new_ids_reflect": new_ids_reflect,
            "new_ids_2hop": new_ids_2hop,
            "new_ids": new_ids,
            "logits": extra_logits,
        }
        _append_jsonl_record(out_path, rec)
        if idx % 10 == 0 or idx == len(pending):
            print(f"[cer:lever2] {idx}/{len(pending)} ({perf_counter() - t0:.1f}s)", flush=True)


def _run_stage4_worker(
    ds,
    queries: list[dict],
    stage1_map: dict[str, dict],
    pools: dict[str, list[str]],
    sr_maps: dict[str, dict[str, float]],
    stage3_map: dict[str, dict],
    lever2_map: dict[str, dict],
    vlm: QwenCERAdapter,
    out_path: Path,
    cfg: dict,
) -> None:
    done_ids = set(_load_jsonl_map(out_path))
    pending = [
        q
        for q in queries
        if q["id"] not in done_ids and q["id"] in stage3_map and q["id"] in pools and q["id"] in stage1_map
    ]
    k1 = int(cfg.get("k1", 50))
    k2 = int(cfg.get("k2", 12))
    w_r = float(cfg.get("w_r", 0.25))
    cf_max_pixels = int(cfg.get("cf_max_pixels", 301056))
    use_kv = bool(cfg.get("use_kv_cache", True))
    tol = float(cfg.get("kv_verify_tol", 0.05))
    t0 = perf_counter()

    for idx, q in enumerate(pending, start=1):
        qid = q["id"]
        hyp = stage1_map[qid]
        cfs = [c["text"] for c in (hyp.get("counterfactuals") or []) if c.get("text")]
        cf_results: dict[str, dict] = {}
        if cfs:
            combined_logits = dict(stage3_map[qid]["logits"])
            extra_ids: list[str] = []
            if qid in lever2_map:
                ext = lever2_map[qid].get("logits") or {}
                combined_logits.update(ext)
                extra_ids = list(ext.keys())
            t1_rank, _ = rank_tier1(
                pools[qid], sr_maps[qid], combined_logits, cutoff_k=k1, w_r=w_r, extra_ids=extra_ids
            )
            top_cands = t1_rank[:k2]
            ref_img = ds.gallery[q["reference"]].open()
            hyps = [hyp["q_core"], *cfs]
            for cid in top_cands:
                c_img = ds.gallery[cid].open()
                vals = vlm.score_counterfactual_kv(
                    ref_img,
                    c_img,
                    hyps,
                    max_pixels=cf_max_pixels,
                    use_kv_cache=use_kv,
                    tol=tol,
                )
                cf_results[cid] = {
                    "l_pos": float(vals[0]),
                    "l_cfs": [float(v) for v in vals[1:]],
                    "kinds": [c.get("kind", "cf") for c in (hyp.get("counterfactuals") or []) if c.get("text")],
                }
        _append_jsonl_record(out_path, {"id": qid, "cf": cf_results, "kv_ok": vlm._kv_cache_ok})
        if idx % 10 == 0 or idx == len(pending):
            print(f"[cer:stage4] {idx}/{len(pending)} ({perf_counter() - t0:.1f}s)", flush=True)


def _run_stage5_worker(
    ds,
    queries: list[dict],
    stage1_map: dict[str, dict],
    pools: dict[str, list[str]],
    sr_maps: dict[str, dict[str, float]],
    stage3_map: dict[str, dict],
    lever2_map: dict[str, dict],
    stage4_map: dict[str, dict],
    vlm: QwenCERAdapter,
    out_path: Path,
    cfg: dict,
) -> None:
    done_ids = set(_load_jsonl_map(out_path))
    pending = [
        q
        for q in queries
        if q["id"] not in done_ids and q["id"] in stage3_map and q["id"] in pools and q["id"] in stage1_map
    ]
    k1 = int(cfg.get("k1", 50))
    k2 = int(cfg.get("k2", 12))
    k3 = int(cfg.get("critic_top_k", 6))
    w_r = float(cfg.get("w_r", 0.25))
    cell_size = int(cfg.get("critic_cell_size", 336))
    dual_order = bool(cfg.get("critic_dual_order", True))
    t0 = perf_counter()

    for idx, q in enumerate(pending, start=1):
        qid = q["id"]
        hyp = stage1_map[qid]
        combined_logits = dict(stage3_map[qid]["logits"])
        extra_ids: list[str] = []
        if qid in lever2_map:
            ext = lever2_map[qid].get("logits") or {}
            combined_logits.update(ext)
            extra_ids = list(ext.keys())
        t1_rank, s1_map = rank_tier1(
            pools[qid], sr_maps[qid], combined_logits, cutoff_k=k1, w_r=w_r, extra_ids=extra_ids
        )
        cf_recs = (stage4_map.get(qid) or {}).get("cf") or {}
        t2_rank, _ = rank_tier2_cf(
            t1_rank,
            s1_map,
            cf_recs,
            k2=k2,
            lambda_cf=float(cfg.get("lambda_cf", 0.45)),
            m=float(cfg.get("cf_margin", 0.5)),
            tau=float(cfg.get("cf_tau", 1.0)),
            tau0=float(cfg.get("cf_tau0", 1.0)),
            mode="worst_case",
        )
        top_cands = t2_rank[:k3]
        ref_img = ds.gallery[q["reference"]].open()
        cand_imgs = [ds.gallery[c].open() for c in top_cands]
        res = vlm.run_listwise_critic(
            ref_img,
            cand_imgs,
            q["instruction"],
            hyp["q_core"],
            dual_order=dual_order,
            cell_size=cell_size,
        )
        rec = {"id": qid, "candidates": top_cands, **res}
        _append_jsonl_record(out_path, rec)
        if idx % 10 == 0 or idx == len(pending):
            print(f"[cer:stage5] {idx}/{len(pending)} ({perf_counter() - t0:.1f}s)", flush=True)


def _dispatch_parallel_stage(
    stage_name: str,
    pending_qids: list[str],
    out_dir: Path,
    data_dir: Path,
    cfg: dict,
    dataset: str,
    mode: str,
    gpus: list[int],
    extra_args: list[str] | None = None,
    *,
    force_qids: list[str] | None = None,
) -> dict[str, dict]:
    canonical = out_dir / f"{stage_name}.jsonl"
    shard_dir = out_dir / ".shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    # Recover any leftover shards from an interrupted previous run first
    merged_pre = _merge_stage_shards(canonical, shard_dir, stage_name)
    todo = list(force_qids) if force_qids is not None else [qid for qid in pending_qids if qid not in merged_pre]
    if not todo:
        print(f"[cer:{stage_name}] Already complete ({len(merged_pre)} queries cached).", flush=True)
        return merged_pre

    cfg_file = shard_dir / f"{stage_name}_cfg.json"
    save(cfg_file, cfg)
    slices = [(gpu, todo[r :: len(gpus)]) for r, gpu in enumerate(gpus) if todo[r :: len(gpus)]]
    procs = []
    qfile_list: list[Path] = []
    t0 = perf_counter()

    try:
        for rank, (gpu, chunk) in enumerate(slices):
            qf = shard_dir / f"{stage_name}_qids_{rank}.json"
            sf = shard_dir / f"{stage_name}_rank{rank}.jsonl"
            save(qf, chunk)
            qfile_list.append(qf)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
            cmd = [
                sys.executable,
                "-m",
                "cer.run",
                "--worker",
                stage_name,
                "--dataset",
                dataset,
                "--mode",
                mode,
                "--data-dir",
                str(data_dir),
                "--out-dir",
                str(out_dir),
                "--cfg-file",
                str(cfg_file),
                "--qids-file",
                str(qf),
                "--shard-out",
                str(sf),
            ]
            if extra_args:
                cmd.extend(extra_args)
            print(f"[cer:{stage_name}] Worker {rank} -> GPU {gpu} ({len(chunk)} queries)", flush=True)
            procs.append((rank, subprocess.Popen(cmd, env=env)))

        for rank, proc in procs:
            code = proc.wait()
            if code != 0:
                raise RuntimeError(f"[cer:{stage_name}] Worker {rank} failed with exit code {code}")

        merged = _merge_stage_shards(canonical, shard_dir, stage_name)
        print(f"[cer:{stage_name}] Completed {len(todo)} new queries (total {len(merged)}) in {perf_counter() - t0:.1f}s", flush=True)
        return merged
    finally:
        for p in [*qfile_list, cfg_file]:
            p.unlink(missing_ok=True)


def run_ab_prompt_check(
    ds,
    queries: list[dict],
    out_dir: Path,
    cfg: dict,
    *,
    n_queries: int = 20,
    vlm: QwenCERAdapter | None = None,
) -> dict:
    """Compare 2-image `ref_cand` vs 1-image `cand_qcore` Global Log-Odds on N queries."""
    from zscir.metrics import metrics

    stage1_map = _load_jsonl_map(out_dir / "stage1_hypotheses.jsonl")
    pools, sr_maps = load_stage2_pools(out_dir / "stage2_pools.npz")
    sample = [q for q in queries if q["id"] in pools and q["id"] in stage1_map][:n_queries]
    if not sample:
        raise ValueError("No queries available for A/B check; run stage1 + stage2 first.")
    if vlm is None:
        vlm = QwenCERAdapter(cfg, device_index=0)
    k1 = min(int(cfg.get("k1", 50)), 32)
    max_pixels = int(cfg.get("verify_max_pixels", 150528))
    bs = int(cfg.get("verify_batch_size", 4))
    w_r = float(cfg.get("w_r", 0.25))
    primary = {"circo": "mAP@5", "cirr": "R@1", "fashioniq": "R@10", "genecis": "R@1"}[ds.name]

    report: dict = {"n": len(sample), "k": k1, "max_pixels": max_pixels, "modes": {}}
    for mode in ("ref_cand", "cand_qcore"):
        t0 = perf_counter()
        total_pairs = 0
        scores_list = []
        for q in sample:
            qid = q["id"]
            hyp = stage1_map[qid]
            use_ref, prompt = _format_global_prompt(cfg, q, hyp, prompt_mode=mode)
            cands = pools[qid][:k1]
            ref_img = ds.gallery[q["reference"]].open() if use_ref else None
            items = [
                ([ref_img, ds.gallery[c].open()] if use_ref else [ds.gallery[c].open()], prompt)
                for c in cands
            ]
            logits = vlm.score_yesno_batch(items, max_pixels=max_pixels, batch_size=bs)
            l_map = {c: float(s) for c, s in zip(cands, logits)}
            ranking, _ = rank_tier1(pools[qid], sr_maps[qid], l_map, cutoff_k=k1, w_r=w_r)
            scores_list.append(metrics(ds.name, ranking, ds.labels[qid])[primary])
            total_pairs += len(cands)
        dt = perf_counter() - t0
        report["modes"][mode] = {
            primary: float(np.mean(scores_list)) * 100.0,
            "seconds": dt,
            "ms_per_pair": (dt / max(1, total_pairs)) * 1000.0,
            "pairs": total_pairs,
        }
    save(out_dir / "ab_prompt_check.json", report)
    print(json.dumps(report, indent=2), flush=True)
    return report


def _worker_main(args) -> None:
    from zscir import data

    cfg = read(args.cfg_file)
    ds = data.load_dataset(args.dataset, Path(args.data_dir), args.mode, int(cfg.get("seed", 17)))
    q_by_id = {q["id"]: q for q in ds.queries}
    qids = read(args.qids_file)
    queries = [q_by_id[qid] for qid in qids if qid in q_by_id]
    out_dir = Path(args.out_dir)
    shard_out = Path(args.shard_out)
    vlm = QwenCERAdapter(cfg, device_index=0)

    if args.worker == "stage1_hypotheses":
        _run_stage1_worker(ds, queries, vlm, shard_out, cfg)
    elif args.worker == "stage3_global_logits":
        stage1_map = _load_jsonl_map(out_dir / "stage1_hypotheses.jsonl")
        pools, _ = load_stage2_pools(out_dir / "stage2_pools.npz")
        canonical_map = _load_jsonl_map(out_dir / "stage3_global_logits.jsonl")
        _run_stage3_worker(
            ds,
            queries,
            stage1_map,
            pools,
            vlm,
            shard_out,
            cfg,
            prompt_mode=args.verify_prompt_mode,
            canonical_map=canonical_map,
        )
    elif args.worker == "lever2_expansion_logits":
        gallery_ids = read(out_dir / "index" / "gallery_ids.json")
        vectors = np.load(out_dir / "index" / "embeddings.npy", allow_pickle=False)
        hub_p = out_dir / "index" / "hubness.npy"
        hubness = np.load(hub_p, allow_pickle=False) if hub_p.is_file() else None
        stage1_map = _load_jsonl_map(out_dir / "stage1_hypotheses.jsonl")
        pools, sr_maps = load_stage2_pools(out_dir / "stage2_pools.npz")
        stage3_map = _load_jsonl_map(out_dir / "stage3_global_logits.jsonl")
        _run_lever2_worker(
            ds, queries, gallery_ids, vectors, hubness, stage1_map, pools, sr_maps, stage3_map, vlm, shard_out, cfg
        )
    elif args.worker == "stage4_cf_logits":
        stage1_map = _load_jsonl_map(out_dir / "stage1_hypotheses.jsonl")
        pools, sr_maps = load_stage2_pools(out_dir / "stage2_pools.npz")
        stage3_map = _load_jsonl_map(out_dir / "stage3_global_logits.jsonl")
        lever2_map = _load_jsonl_map(out_dir / "lever2_expansion_logits.jsonl")
        _run_stage4_worker(
            ds, queries, stage1_map, pools, sr_maps, stage3_map, lever2_map, vlm, shard_out, cfg
        )
    elif args.worker == "stage5_critic":
        stage1_map = _load_jsonl_map(out_dir / "stage1_hypotheses.jsonl")
        pools, sr_maps = load_stage2_pools(out_dir / "stage2_pools.npz")
        stage3_map = _load_jsonl_map(out_dir / "stage3_global_logits.jsonl")
        lever2_map = _load_jsonl_map(out_dir / "lever2_expansion_logits.jsonl")
        stage4_map = _load_jsonl_map(out_dir / "stage4_cf_logits.jsonl")
        _run_stage5_worker(
            ds, queries, stage1_map, pools, sr_maps, stage3_map, lever2_map, stage4_map, vlm, shard_out, cfg
        )
    else:
        raise ValueError(f"Unknown worker task: {args.worker}")


def main() -> None:
    parser = argparse.ArgumentParser(description="CER-CIR (ZSCIR v6) 3-lever pilot runner")
    parser.add_argument("--dataset", required=True, choices=("circo", "cirr", "fashioniq", "genecis"))
    parser.add_argument("--mode", default="full", choices=("full", "smoke", "dev", "pilot"))
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--stages", default="index,stage1,stage2,stage3,lever2,eval")
    parser.add_argument("--prev-index", action="append", default=[])
    parser.add_argument("--max-queries", type=int)
    parser.add_argument("--ab-prompt-check", type=int, default=0)
    parser.add_argument("--k1", type=int)
    parser.add_argument("--k2", type=int)
    parser.add_argument("--hubness-gamma", type=float)
    parser.add_argument("--w-r", type=float)
    parser.add_argument("--lever2-low-mode", choices=("rocchio", "reflect"))
    parser.add_argument("--real-i2i-aggregate", choices=("per_anchor_max", "centroid"))
    parser.add_argument("--disable-2hop", action="store_true")
    parser.add_argument("--verify-max-pixels", type=int)
    parser.add_argument("--verify-prompt-mode", choices=("ref_cand", "cand_qcore"))
    parser.add_argument("--gpus", default="")
    # Internal worker arguments
    parser.add_argument("--worker", default="")
    parser.add_argument("--cfg-file", default="")
    parser.add_argument("--qids-file", default="")
    parser.add_argument("--shard-out", default="")
    args = parser.parse_args()

    if args.worker:
        _worker_main(args)
        return

    from zscir import data, parallel

    overrides = {
        "k1": args.k1,
        "k2": args.k2,
        "hubness_gamma": args.hubness_gamma,
        "w_r": args.w_r,
        "lever2_low_mode": args.lever2_low_mode,
        "real_i2i_aggregate": args.real_i2i_aggregate,
        "verify_max_pixels": args.verify_max_pixels,
        "verify_prompt_mode": args.verify_prompt_mode,
    }
    if args.disable_2hop:
        overrides["enable_2hop_rescue"] = False
    cfg = make_config(overrides)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(args.data_dir)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus else parallel.gpu_indices()

    ds = data.load_dataset(args.dataset, data_dir, args.mode, int(cfg["seed"]))
    fast_validate_queries(ds)
    queries = ds.queries[: args.max_queries] if args.max_queries else ds.queries
    qids = [q["id"] for q in queries]
    save(out_dir / "cer_config.json", cfg)
    print(f"[cer:run] dataset={args.dataset} mode={args.mode} queries={len(queries)} gpus={gpus}", flush=True)

    index_dir = out_dir / "index"
    gallery_ids: list[str] | None = None
    vectors: np.ndarray | None = None
    hubness: np.ndarray | None = None

    if "index" in stages or "stage2" in stages:
        gallery_ids, vectors = resolve_or_build_index(
            ds, data_dir, index_dir, cfg, prev_index_dirs=[Path(p) for p in args.prev_index], gpus=gpus
        )
        if float(cfg.get("hubness_gamma", 0.0)) > 0.0:
            hubness = compute_i2i_hubness(
                vectors,
                k=int(cfg.get("hubness_k", 20)),
                cache_path=index_dir / "hubness.npy",
                sample_size=int(cfg.get("hubness_sample_size", 4096)),
                seed=int(cfg.get("seed", 17)),
            )
        else:
            hubness = None

    def _print_eval():
        if (out_dir / "stage2_pools.npz").is_file():
            rep = evaluate_cache(args.dataset, queries, ds.labels, out_dir, cfg, bootstrap=2000)
            text = format_report(rep)
            print("\n" + text + "\n", flush=True)
            save(out_dir / "cer_eval.json", rep)

    if "stage1" in stages:
        _dispatch_parallel_stage("stage1_hypotheses", qids, out_dir, data_dir, cfg, args.dataset, args.mode, gpus)

    if "stage2" in stages:
        assert gallery_ids is not None and vectors is not None
        stage1_map = _load_jsonl_map(out_dir / "stage1_hypotheses.jsonl")
        run_stage2_retrieval(
            ds, queries, gallery_ids, vectors, hubness, stage1_map, out_dir / "stage2_pools.npz", cfg
        )
        _print_eval()

    if args.ab_prompt_check > 0:
        run_ab_prompt_check(ds, queries, out_dir, cfg, n_queries=args.ab_prompt_check)

    if "stage3" in stages:
        extra = ["--verify-prompt-mode", args.verify_prompt_mode] if args.verify_prompt_mode else None
        # Compute per-(qid, cid) missing candidates so increasing K1 reuses cached logits.
        shard_dir = out_dir / ".shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        existing_s3 = _merge_stage_shards(out_dir / "stage3_global_logits.jsonl", shard_dir, "stage3_global_logits")
        k1_eff = int(cfg.get("k1", 50))
        force_qids: list[str] | None = None
        if (out_dir / "stage2_pools.npz").is_file():
            pools_s2, _ = load_stage2_pools(out_dir / "stage2_pools.npz")
            force_qids = [
                qid
                for qid in qids
                if qid in pools_s2
                and any(
                    cid not in ((existing_s3.get(qid) or {}).get("logits") or {})
                    for cid in pools_s2[qid][:k1_eff]
                )
            ]
        _dispatch_parallel_stage(
            "stage3_global_logits",
            qids,
            out_dir,
            data_dir,
            cfg,
            args.dataset,
            args.mode,
            gpus,
            extra_args=extra,
            force_qids=force_qids,
        )
        _print_eval()

    if "lever2" in stages:
        _dispatch_parallel_stage(
            "lever2_expansion_logits", qids, out_dir, data_dir, cfg, args.dataset, args.mode, gpus
        )
        _print_eval()

    if "stage4" in stages:
        _dispatch_parallel_stage("stage4_cf_logits", qids, out_dir, data_dir, cfg, args.dataset, args.mode, gpus)
        _print_eval()

    if "stage5" in stages:
        _dispatch_parallel_stage("stage5_critic", qids, out_dir, data_dir, cfg, args.dataset, args.mode, gpus)
        _print_eval()

    if "eval" in stages and not any(s in stages for s in ("stage2", "stage3", "lever2", "stage4", "stage5")):
        _print_eval()


if __name__ == "__main__":
    main()
