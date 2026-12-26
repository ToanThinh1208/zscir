"""Lever 2 expansion wrapper (Real-I2I, Contrastive Rocchio, 2-Hop Rescue) with M3 anchor selection."""

from __future__ import annotations

from collections.abc import Callable
from time import perf_counter
from typing import Any

import numpy as np

from cer.config import PROMPTS as CER_PROMPTS
from cer.retrieval import expand_contrastive_rocchio, expand_real_i2i, expand_reflection_t2i
from cer.schema import parse_reflect

from .policy import rank_base_tier1, select_m3_anchors
from .verify import SegmentedVerifier


def select_hard_negatives(
    pool_ids: list[str],
    visible_logits: dict[str, float],
    *,
    top_m: int = 20,
    max_k: int = 10,
    neg_tau: float = -1.0,
) -> list[str]:
    """Select top Stage 2 candidates strongly rejected by Stage 3 VLM (matches V6.1 exactly)."""
    top_slice = [cid for cid in pool_ids[:top_m] if cid in visible_logits]
    strong = sorted(
        (cid for cid in top_slice if float(visible_logits[cid]) <= neg_tau),
        key=lambda c: float(visible_logits[c]),
    )
    picked = strong[:max_k]
    if len(picked) < min(3, max_k):
        picked_set = set(picked)
        backfill = sorted(
            (cid for cid in top_slice if cid not in picked_set and float(visible_logits[cid]) < 0.0),
            key=lambda c: float(visible_logits[c]),
        )
        picked.extend(backfill[: min(3, max_k) - len(picked)])
    return picked


def plan_lever2_candidates(
    ds: Any,
    query: dict[str, Any],
    vectors: np.ndarray,
    lookup: dict[str, int],
    hubness: np.ndarray | None,
    hyp: dict[str, Any],
    pool_ids: list[str],
    s_r_map: dict[str, float],
    visible_logits: dict[str, float],
    *,
    k_chosen: int,
    cfg: dict[str, Any],
    encode_texts: Callable[[list[str]], np.ndarray] | None = None,
    vlm: Any = None,
) -> dict[str, Any]:
    """Plan Lever 2 anchor selection and candidate IDs (0 VLM yes/no calls yet)."""
    k_eff = min(int(k_chosen), len(pool_ids))
    l_glob = {cid: float(visible_logits[cid]) for cid in pool_ids[:k_eff] if cid in visible_logits}
    w_r = float(cfg.get("w_r", 0.10))
    z_clip = float(cfg.get("z_clip", 5.0))
    z_r_clip = float(cfg.get("z_r_clip", 3.0))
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
    reflect_fb_k = int(cfg.get("reflect_feedback_k", 3))
    reflect_new_k = int(cfg.get("reflect_new_k", 15))
    hub_gamma = float(cfg.get("hubness_gamma", 0.0))

    t1_rank, _ = rank_base_tier1(
        pool_ids, s_r_map, l_glob, cutoff_k=k_eff, w_r=w_r, z_clip=z_clip, z_r_clip=z_r_clip
    )
    already_seen = set(pool_ids[:k_eff]) | set(l_glob.keys()) | {query["reference"]}
    max_l = max(l_glob.values()) if l_glob else -1e9
    q_pool = ds.pool(query)
    hard_negs = select_hard_negatives(
        pool_ids, l_glob, top_m=rocchio_neg_top_m, max_k=rocchio_neg_max_k, neg_tau=rocchio_neg_tau
    )

    need_vecs = (
        (max_l >= tau_anchor and beta_high > 0.0)
        or (max_l < tau_anchor and (low_mode == "rocchio" or max_l >= tau_reflect))
    )
    q_core_vec = None
    instr_vec = None
    if need_vecs and encode_texts is not None:
        q_core_text = str(hyp.get("q_core") or query["instruction"])
        instr_text = str(query["instruction"])
        if q_core_text == instr_text:
            v0 = encode_texts([q_core_text])[0]
            q_core_vec = v0
            instr_vec = v0
        else:
            vs = encode_texts([q_core_text, instr_text])
            q_core_vec, instr_vec = vs[0], vs[1]

    mode = "none"
    anchor_ids: list[str] = []
    q_reflect: str | None = None
    new_ids_i2i: list[str] = []
    new_ids_rocchio: list[str] = []
    new_ids_reflect: list[str] = []

    if max_l >= tau_anchor:
        mode = "real_i2i"
        candidates = [cid for cid in t1_rank if cid in l_glob and l_glob[cid] >= tau_anchor][:max_anchors]
        if not candidates:
            candidates = t1_rank[:1]
        anchor_ids = candidates
        weights = [max(1e-3, l_glob[c] - tau_anchor + 1.0) for c in candidates]
        new_ids_i2i, _ = expand_real_i2i(
            q_pool,
            vectors,
            lookup,
            query["reference"],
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
        mode = "hybrid"
        candidates = [cid for cid in t1_rank if cid in l_glob][: min(2, max_anchors)]
        anchor_ids = candidates
        weights = [max(0.1, l_glob[c] - tau_reflect + 0.5) for c in candidates]
        new_ids_i2i, _ = expand_real_i2i(
            q_pool,
            vectors,
            lookup,
            query["reference"],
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
            query["reference"],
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
    elif low_mode == "reflect" and vlm is not None and encode_texts is not None:
        mode = "reflect"
        ref_img = ds.gallery[query["reference"]].open()
        fb_ids = t1_rank[:reflect_fb_k]
        fb_imgs = [ds.gallery[c].open() for c in fb_ids]
        r_prompt = CER_PROMPTS["reflect"].format(instruction=query["instruction"], q_core=hyp["q_core"])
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
            query["reference"],
            parsed_r["q_reflect"],
            parsed_r["edit_phrases"],
            encode_texts,
            already_seen,
            top_k=reflect_new_k,
            hubness=hubness,
            hubness_gamma=hub_gamma,
        )
    else:
        mode = "rocchio_neg"
        new_ids_rocchio, _ = expand_contrastive_rocchio(
            q_pool,
            vectors,
            lookup,
            query["reference"],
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

    new_ids = [
        cid
        for cid in dict.fromkeys([*new_ids_i2i, *new_ids_rocchio, *new_ids_reflect])
        if cid not in already_seen
    ]
    return {
        "mode": mode,
        "anchors": anchor_ids,
        "q_reflect": q_reflect,
        "hard_neg_count": len(hard_negs),
        "new_ids_i2i": new_ids_i2i,
        "new_ids_rocchio": new_ids_rocchio,
        "new_ids_reflect": new_ids_reflect,
        "new_ids": new_ids,
        "q_core_vec": q_core_vec,
        "already_seen": already_seen,
    }


def run_lever2_expansion(
    ds: Any,
    query: dict[str, Any],
    vectors: np.ndarray,
    lookup: dict[str, int],
    hubness: np.ndarray | None,
    hyp: dict[str, Any],
    pool_ids: list[str],
    s_r_map: dict[str, float],
    base_logits: dict[str, float],
    *,
    k_chosen: int,
    verifier: SegmentedVerifier,
    cfg: dict[str, Any],
    encode_texts: Callable[[list[str]], np.ndarray] | None = None,
    existing_extra_logits: dict[str, float] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Lever 2 expansion (with optional M3 anchor selection BEFORE VLM scoring) and 2-hop rescue."""
    t0 = perf_counter()
    k_init = int(cfg.get("k_init", 50))
    m3_enabled = bool(cfg.get("m3_anchor_select", False))
    m3_info: dict[str, Any] | None = None
    m3_extra_gen_s = 0.0

    plan_main = plan_lever2_candidates(
        ds,
        query,
        vectors,
        lookup,
        hubness,
        hyp,
        pool_ids,
        s_r_map,
        base_logits,
        k_chosen=k_chosen,
        cfg=cfg,
        encode_texts=encode_texts,
        vlm=verifier.vlm,
    )
    anchor_source = "k50" if k_chosen <= k_init else "k80"

    if m3_enabled and k_chosen > k_init:
        t_m3 = perf_counter()
        plan_k50 = plan_lever2_candidates(
            ds,
            query,
            vectors,
            lookup,
            hubness,
            hyp,
            pool_ids,
            s_r_map,
            base_logits,
            k_chosen=k_init,
            cfg=cfg,
            encode_texts=encode_texts,
            vlm=verifier.vlm,
        )
        m3_info = select_m3_anchors(
            pool_ids, s_r_map, base_logits, plan_k50["anchors"], plan_main["anchors"], cfg
        )
        anchor_source = str(m3_info["anchor_source"])
        m3_extra_gen_s = perf_counter() - t_m3
        if anchor_source == "k50":
            plan_main = plan_k50

    known_logits: dict[str, float] = {str(k): float(v) for k, v in (existing_extra_logits or {}).items()}
    # Reuse already-scored base logits so we never re-score duplicates.
    for cid, val in base_logits.items():
        known_logits.setdefault(str(cid), float(val))

    new_ids = list(plan_main["new_ids"])
    extra_logits: dict[str, float] = {}
    total_actual_calls = 0
    total_cache_hits = 0
    total_batches = 0

    if new_ids:
        scored_map, tel = verifier.score_candidates(ds, query, hyp, new_ids, existing_logits=known_logits)
        extra_logits = {cid: float(scored_map[cid]) for cid in new_ids if cid in scored_map}
        known_logits.update(extra_logits)
        total_actual_calls += tel["actual_vlm_calls"]
        total_cache_hits += tel["cache_hits"]
        total_batches += tel["batches"]

    # Optional 2-Hop Rescue (0 VLM generation).
    new_ids_2hop: list[str] = []
    tau_anchor = float(cfg.get("tau_anchor", 1.5))
    if bool(cfg.get("enable_2hop_rescue", True)) and plan_main["mode"] in ("hybrid", "rocchio_neg", "reflect") and extra_logits:
        rescued = sorted(
            ((cid, sc) for cid, sc in extra_logits.items() if sc >= tau_anchor),
            key=lambda item: -item[1],
        )[:2]
        if rescued:
            hop_anchors = [cid for cid, _ in rescued]
            hop_weights = [max(1e-3, sc - tau_anchor + 1.0) for _, sc in rescued]
            seen_hop = set(plan_main["already_seen"]) | set(new_ids)
            new_ids_2hop, _ = expand_real_i2i(
                ds.pool(query),
                vectors,
                lookup,
                query["reference"],
                hop_anchors,
                hop_weights,
                seen_hop,
                top_k=int(cfg.get("two_hop_k", 10)),
                q_core_vec=plan_main["q_core_vec"],
                beta_anchor=float(cfg.get("beta_anchor_high", 0.15)),
                aggregate=str(cfg.get("real_i2i_aggregate", "per_anchor_max")),
                hubness=hubness,
                hubness_gamma=float(cfg.get("hubness_gamma", 0.0)),
            )
            if new_ids_2hop:
                scored_hop, tel_hop = verifier.score_candidates(
                    ds, query, hyp, new_ids_2hop, existing_logits=known_logits
                )
                for cid in new_ids_2hop:
                    if cid in scored_hop:
                        extra_logits[cid] = float(scored_hop[cid])
                new_ids = list(dict.fromkeys([*new_ids, *new_ids_2hop]))
                total_actual_calls += tel_hop["actual_vlm_calls"]
                total_cache_hits += tel_hop["cache_hits"]
                total_batches += tel_hop["batches"]

    rec = {
        "id": str(query["id"]),
        "mode": plan_main["mode"],
        "anchor_source": anchor_source,
        "anchors": plan_main["anchors"],
        "q_reflect": plan_main["q_reflect"],
        "hard_neg_count": plan_main["hard_neg_count"],
        "new_ids_i2i": plan_main["new_ids_i2i"],
        "new_ids_rocchio": plan_main["new_ids_rocchio"],
        "new_ids_reflect": plan_main["new_ids_reflect"],
        "new_ids_2hop": new_ids_2hop,
        "new_ids": new_ids,
        "logits": extra_logits,
        "m3_info": m3_info,
        "m3_extra_gen_s": m3_extra_gen_s,
    }
    telemetry = {
        "logical_checks": len(new_ids),
        "actual_vlm_calls": total_actual_calls,
        "cache_hits": total_cache_hits,
        "batches": total_batches,
        "m3_extra_gen_s": m3_extra_gen_s,
        "elapsed_s": perf_counter() - t0,
    }
    return rec, telemetry
