"""Pure, stateless, leak-free VARE-CIR V7 policy logic (M1 early stop, M2 skip/margin, M3 anchor stability)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from cer.scoring import zscore_clipped


def rank_base_tier1(
    pool_ids: list[str],
    s_r_map: Mapping[str, float],
    visible_logits: Mapping[str, float],
    *,
    cutoff_k: int | None = None,
    w_r: float = 0.10,
    z_clip: float = 5.0,
    z_r_clip: float = 3.0,
    extra_ids: list[str] | None = None,
    expansion_margin: float = 0.0,
) -> tuple[list[str], dict[str, float]]:
    """Fuse VLM log-odds with Stage 2 RRF prior inside Top-`cutoff_k` + optional expansion margin.

    Parity guarantee:
    - When `expansion_margin == 0.0`, reproduces `cer.scoring.rank_tier1` bit-for-bit.
    - When `expansion_margin != 0.0`, subtracts `expansion_margin` STRICTLY ONCE from the
      fused score `s1` of candidates outside `pool_ids[:cutoff_k]`, leaving raw logits,
      in-pool candidates, and the unscored tail untouched.
    """
    base_candidates = pool_ids[:cutoff_k] if cutoff_k is not None else list(pool_ids)
    base_set = set(base_candidates)

    scored_ids: list[str] = []
    seen: set[str] = set()
    for cid in base_candidates:
        if cid in visible_logits and cid not in seen:
            scored_ids.append(cid)
            seen.add(cid)
    if extra_ids:
        for cid in extra_ids:
            if cid in visible_logits and cid not in seen:
                scored_ids.append(cid)
                seen.add(cid)

    if not scored_ids:
        return list(pool_ids), {}

    z_glob = zscore_clipped({cid: float(visible_logits[cid]) for cid in scored_ids}, clip=float(z_clip))
    in_base_sr = {cid: float(s_r_map[cid]) for cid in scored_ids if cid in base_set and cid in s_r_map}
    z_r = zscore_clipped(in_base_sr, clip=float(z_r_clip)) if in_base_sr else {}

    margin = float(expansion_margin)
    s1_map: dict[str, float] = {}
    for cid in scored_ids:
        score = z_glob[cid] + float(w_r) * z_r.get(cid, 0.0)
        if margin != 0.0 and cid not in base_set:
            score -= margin
        s1_map[cid] = score

    scored_sorted = sorted(
        scored_ids,
        key=lambda cid: (-s1_map[cid], -float(visible_logits[cid]), -float(s_r_map.get(cid, -1e9)), cid),
    )
    remaining = [cid for cid in pool_ids if cid not in seen]
    return scored_sorted + remaining, s1_map


def compute_confidence(
    pool_ids: list[str],
    s_r_map: Mapping[str, float],
    visible_logits: Mapping[str, float],
    *,
    k_curr: int,
    k_prev: int,
    tau_anchor: float = 1.5,
    w_r: float = 0.10,
    z_clip: float = 5.0,
    z_r_clip: float = 3.0,
    min_strong: int = 5,
    min_overlap: int = 4,
) -> dict[str, Any]:
    """Compute strong count and Top-5 overlap strictly from `pool_ids[:k_curr]` vs `pool_ids[:k_prev]`."""
    k_c = min(int(k_curr), len(pool_ids))
    k_p = min(int(k_prev), k_c)
    slice_curr = pool_ids[:k_c]
    slice_prev = pool_ids[:k_p]

    logits_curr = {cid: float(visible_logits[cid]) for cid in slice_curr if cid in visible_logits}
    logits_prev = {cid: float(visible_logits[cid]) for cid in slice_prev if cid in visible_logits}

    rank_curr, s1_curr = rank_base_tier1(
        pool_ids, s_r_map, logits_curr, cutoff_k=k_c, w_r=w_r, z_clip=z_clip, z_r_clip=z_r_clip
    )
    rank_prev, _ = rank_base_tier1(
        pool_ids, s_r_map, logits_prev, cutoff_k=k_p, w_r=w_r, z_clip=z_clip, z_r_clip=z_r_clip
    )

    strong = sum(1 for val in logits_curr.values() if val >= float(tau_anchor))
    top_n = min(5, k_c)
    overlap = len(set(rank_curr[:top_n]) & set(rank_prev[:top_n]))
    confident = (strong >= int(min_strong)) and (overlap >= int(min_overlap))
    return {
        "k_curr": k_c,
        "k_prev": k_p,
        "strong": strong,
        "overlap": overlap,
        "confident": confident,
        "rank_curr": rank_curr,
        "rank_prev": rank_prev,
        "s1_curr": s1_curr,
    }


def decide_stage3_cutoff(
    pool_ids: list[str],
    s_r_map: Mapping[str, float],
    logits_map: Mapping[str, float],
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Decide whether to stop at K50 (M1) or escalate to K80 without ever inspecting ranks 51..80."""
    k_ref_small = int(cfg.get("k_ref_small", 32))
    k_init = int(cfg.get("k_init", 50))
    k_max = int(cfg.get("k_max", 80))
    tau_anchor = float(cfg.get("tau_anchor", 1.5))
    w_r = float(cfg.get("w_r", 0.10))
    z_clip = float(cfg.get("z_clip", 5.0))
    z_r_clip = float(cfg.get("z_r_clip", 3.0))
    min_strong = int(cfg.get("m1_min_strong", 5))
    min_overlap = int(cfg.get("m1_min_overlap", 4))
    m1_enabled = bool(cfg.get("m1_early_stop", False))
    small_auto = bool(cfg.get("small_pool_auto_exhaustive", True))

    if small_auto and len(pool_ids) <= k_init:
        visible = {cid: float(logits_map[cid]) for cid in pool_ids if cid in logits_map}
        strong = sum(1 for val in visible.values() if val >= tau_anchor)
        return {
            "k_chosen": len(pool_ids),
            "stop_early": True,
            "small_pool": True,
            "strong": strong,
            "overlap": min(5, len(pool_ids)),
            "confident": True,
            "branch_reason": "small_pool_exhaustive",
        }

    # Strict anti-leakage slice: ranks 51..80 are completely invisible here.
    logits_k50 = {cid: float(logits_map[cid]) for cid in pool_ids[:k_init] if cid in logits_map}
    conf50 = compute_confidence(
        pool_ids,
        s_r_map,
        logits_k50,
        k_curr=k_init,
        k_prev=k_ref_small,
        tau_anchor=tau_anchor,
        w_r=w_r,
        z_clip=z_clip,
        z_r_clip=z_r_clip,
        min_strong=min_strong,
        min_overlap=min_overlap,
    )
    if m1_enabled and conf50["confident"]:
        return {
            "k_chosen": min(k_init, len(pool_ids)),
            "stop_early": True,
            "small_pool": False,
            "strong": conf50["strong"],
            "overlap": conf50["overlap"],
            "confident": True,
            "branch_reason": "m1_early_stop_k50",
        }
    return {
        "k_chosen": min(k_max, len(pool_ids)),
        "stop_early": False,
        "small_pool": False,
        "strong": conf50["strong"],
        "overlap": conf50["overlap"],
        "confident": conf50["confident"],
        "branch_reason": "m1_escalate_k80" if m1_enabled else "fixed_k80",
    }


def decide_lever2_expansion(
    pool_ids: list[str],
    s_r_map: Mapping[str, float],
    logits_map: Mapping[str, float],
    *,
    k_chosen: int,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Check confidence at `k_chosen` to decide whether M2 skip bypasses Lever 2 expansion."""
    k_ref_small = int(cfg.get("k_ref_small", 32))
    k_init = int(cfg.get("k_init", 50))
    tau_anchor = float(cfg.get("tau_anchor", 1.5))
    w_r = float(cfg.get("w_r", 0.10))
    z_clip = float(cfg.get("z_clip", 5.0))
    z_r_clip = float(cfg.get("z_r_clip", 3.0))
    min_strong = int(cfg.get("m1_min_strong", 5))
    min_overlap = int(cfg.get("m1_min_overlap", 4))
    m2_skip = bool(cfg.get("m2_skip_expansion", False))
    small_auto = bool(cfg.get("small_pool_auto_exhaustive", True))

    if small_auto and len(pool_ids) <= k_init:
        visible = {cid: float(logits_map[cid]) for cid in pool_ids if cid in logits_map}
        strong = sum(1 for val in visible.values() if val >= tau_anchor)
        rank_base, s1_base = rank_base_tier1(
            pool_ids, s_r_map, visible, cutoff_k=len(pool_ids), w_r=w_r, z_clip=z_clip, z_r_clip=z_r_clip
        )
        return {
            "run_expansion": False,
            "stop_reason": "small_pool_exhaustive",
            "strong": strong,
            "overlap": min(5, len(pool_ids)),
            "confident": True,
            "rank_base": rank_base,
            "s1_base": s1_base,
        }

    k_c = min(int(k_chosen), len(pool_ids))
    k_prev = k_ref_small if k_c <= k_init else k_init
    visible_k = {cid: float(logits_map[cid]) for cid in pool_ids[:k_c] if cid in logits_map}
    conf = compute_confidence(
        pool_ids,
        s_r_map,
        visible_k,
        k_curr=k_c,
        k_prev=k_prev,
        tau_anchor=tau_anchor,
        w_r=w_r,
        z_clip=z_clip,
        z_r_clip=z_r_clip,
        min_strong=min_strong,
        min_overlap=min_overlap,
    )
    if m2_skip and conf["confident"]:
        return {
            "run_expansion": False,
            "stop_reason": "m2_skip_confident",
            "strong": conf["strong"],
            "overlap": conf["overlap"],
            "confident": True,
            "rank_base": conf["rank_curr"],
            "s1_base": conf["s1_curr"],
        }
    return {
        "run_expansion": True,
        "stop_reason": "expand",
        "strong": conf["strong"],
        "overlap": conf["overlap"],
        "confident": conf["confident"],
        "rank_base": conf["rank_curr"],
        "s1_base": conf["s1_curr"],
    }


def select_m3_anchors(
    pool_ids: list[str],
    s_r_map: Mapping[str, float],
    logits_k80: Mapping[str, float],
    anchors_k50: list[str] | None,
    anchors_k80: list[str] | None,
    cfg: Mapping[str, Any],
) -> dict[str, Any]:
    """Select between K50 and K80 anchor groups using milestone Top-3 stability (no label access).

    For each anchor: `stability = top3_hits / (1 + milestones_in_pool)` across milestones `{20, 32, 50, 80}`.
    Chooses `"k50"` strictly if `mean_50 > mean_80`; ties or missing group fall back to `"k80"`.
    """
    if not anchors_k50 or not anchors_k80:
        return {
            "anchor_source": "k80",
            "mean_50": None,
            "mean_80": None,
            "reason": "m3_missing_group_default_k80",
        }

    milestones = [int(m) for m in cfg.get("k_milestones", (20, 32, 50, 80))]
    w_r = float(cfg.get("w_r", 0.10))
    z_clip = float(cfg.get("z_clip", 5.0))
    z_r_clip = float(cfg.get("z_r_clip", 3.0))

    milestone_top3: list[set[str]] = []
    milestone_pools: list[set[str]] = []
    for m in milestones:
        m_eff = min(m, len(pool_ids))
        sub_pool = pool_ids[:m_eff]
        sub_logits = {cid: float(logits_k80[cid]) for cid in sub_pool if cid in logits_k80}
        rk, _ = rank_base_tier1(
            pool_ids, s_r_map, sub_logits, cutoff_k=m_eff, w_r=w_r, z_clip=z_clip, z_r_clip=z_r_clip
        )
        milestone_top3.append(set(rk[:3]))
        milestone_pools.append(set(sub_pool))

    def _score_anchor(aid: str) -> float:
        hits = sum(1 for top3 in milestone_top3 if aid in top3)
        in_pool = sum(1 for pset in milestone_pools if aid in pset)
        return float(hits) / float(1 + in_pool)

    scores_50 = [_score_anchor(aid) for aid in anchors_k50]
    scores_80 = [_score_anchor(aid) for aid in anchors_k80]
    mean_50 = sum(scores_50) / len(scores_50)
    mean_80 = sum(scores_80) / len(scores_80)

    if mean_50 > mean_80:
        return {
            "anchor_source": "k50",
            "mean_50": mean_50,
            "mean_80": mean_80,
            "scores_50": dict(zip(anchors_k50, scores_50)),
            "scores_80": dict(zip(anchors_k80, scores_80)),
            "reason": "m3_selected_k50_higher_stability",
        }
    return {
        "anchor_source": "k80",
        "mean_50": mean_50,
        "mean_80": mean_80,
        "scores_50": dict(zip(anchors_k50, scores_50)),
        "scores_80": dict(zip(anchors_k80, scores_80)),
        "reason": "m3_selected_k80_tie_or_higher",
    }


def _extract_new_ids(rec: Mapping[str, Any] | None) -> dict[str, float]:
    if not rec:
        return {}
    return {str(k): float(v) for k, v in (rec.get("logits") or {}).items()}


def replay_query_policy(
    query_id: str,
    pool_ids: list[str],
    s_r_map: Mapping[str, float],
    stage3_logits: Mapping[str, float],
    lever2_k50_rec: Mapping[str, Any] | None,
    lever2_k80_rec: Mapping[str, Any] | None,
    cfg: Mapping[str, Any],
    *,
    reference_id: str | None = None,
) -> dict[str, Any]:
    """Execute the full single-query V7 policy flow purely from cached scores (no label access)."""
    k_init = int(cfg.get("k_init", 50))
    w_r = float(cfg.get("w_r", 0.10))
    z_clip = float(cfg.get("z_clip", 5.0))
    z_r_clip = float(cfg.get("z_r_clip", 3.0))
    margin = float(cfg.get("m2_expansion_margin", 0.0))
    m3_enabled = bool(cfg.get("m3_anchor_select", False))

    stage3_dec = decide_stage3_cutoff(pool_ids, s_r_map, stage3_logits, cfg)
    k_chosen = int(stage3_dec["k_chosen"])
    visible_base_logits = {cid: float(stage3_logits[cid]) for cid in pool_ids[:k_chosen] if cid in stage3_logits}

    exp_dec = decide_lever2_expansion(pool_ids, s_r_map, visible_base_logits, k_chosen=k_chosen, cfg=cfg)
    rank_before = list(exp_dec["rank_base"])

    anchor_source = "none"
    m3_info: dict[str, Any] | None = None
    chosen_rec: Mapping[str, Any] | None = None
    expansion_count = 0
    new_unique_ids: list[str] = []

    if exp_dec["run_expansion"]:
        if k_chosen <= k_init:
            anchor_source = "k50"
            chosen_rec = lever2_k50_rec
        elif m3_enabled:
            a50 = list((lever2_k50_rec or {}).get("anchors") or [])
            a80 = list((lever2_k80_rec or {}).get("anchors") or [])
            m3_info = select_m3_anchors(pool_ids, s_r_map, visible_base_logits, a50, a80, cfg)
            anchor_source = str(m3_info["anchor_source"])
            chosen_rec = lever2_k50_rec if anchor_source == "k50" else lever2_k80_rec
        else:
            anchor_source = "k80"
            chosen_rec = lever2_k80_rec

        ext_logits = _extract_new_ids(chosen_rec)
        # Re-use already-scored base logits; deduplicate reference & base pool candidates.
        combined_logits = dict(visible_base_logits)
        base_set = set(pool_ids[:k_chosen])
        for cid, val in ext_logits.items():
            if reference_id is not None and cid == reference_id:
                continue
            if cid in base_set:
                continue
            if cid not in combined_logits:
                combined_logits[cid] = val
                new_unique_ids.append(cid)
        expansion_count = len(ext_logits)
        rank_after, _ = rank_base_tier1(
            pool_ids,
            s_r_map,
            combined_logits,
            cutoff_k=k_chosen,
            w_r=w_r,
            z_clip=z_clip,
            z_r_clip=z_r_clip,
            extra_ids=new_unique_ids,
            expansion_margin=margin,
        )
        # Keep reference out if ever present in input pool.
        if reference_id is not None:
            rank_after = [c for c in rank_after if c != reference_id]
    else:
        rank_after = list(rank_before)

    # Logical verification count matches pilot definition: K used + expanded candidates verified.
    logical_verifications = len(visible_base_logits) + expansion_count

    return {
        "id": str(query_id),
        "reference_id": str(reference_id) if reference_id is not None else None,
        "k_used": k_chosen,
        "k_base_scored": len(visible_base_logits),
        "strong": int(exp_dec["strong"]),
        "overlap": int(exp_dec["overlap"]),
        "branch_reason": str(stage3_dec["branch_reason"]),
        "stop_reason": str(exp_dec["stop_reason"]),
        "anchor_source": anchor_source,
        "m3_info": m3_info,
        "expansion_count": expansion_count,
        "new_ids_count": len(new_unique_ids),
        "logical_verifications": logical_verifications,
        "actual_vlm_calls": 0,
        "cache_hits": logical_verifications,
        "execution_mode": "replay_cpu",
        "margin_applied": margin if exp_dec["run_expansion"] else 0.0,
        "rank_before": rank_before,
        "rank_after": rank_after,
    }
