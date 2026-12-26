"""Pure-CPU tiered ranking, counterfactual penalties, oracle audit, and ablation tables."""

from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path

import numpy as np

from zscir.common import lines
from zscir.metrics import cluster_ci, metrics


def _primary_metric(dataset_name: str) -> str:
    return {"circo": "mAP@5", "cirr": "R@1", "fashioniq": "R@10", "genecis": "R@1"}[dataset_name]


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _softplus(x: float) -> float:
    if x > 30.0:
        return x
    if x < -30.0:
        return math.exp(x)
    return math.log1p(math.exp(x))


def zscore_clipped(values: Mapping[str, float], clip: float = 3.0) -> dict[str, float]:
    if not values:
        return {}
    arr = np.asarray(list(values.values()), dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    if std <= 1e-8 or not math.isfinite(std):
        return {k: 0.0 for k in values}
    return {k: float(np.clip((float(v) - mean) / std, -clip, clip)) for k, v in values.items()}


def compute_oracle_table(
    dataset_name: str,
    pools: dict[str, list[str]],
    labels: dict[str, dict],
    cutoffs: tuple[int, ...] = (5, 10, 20, 32, 50, 100, 200),
) -> list[dict]:
    """Compute Recall@K, GT coverage, and exact Oracle primary metric for each pool cutoff K."""
    primary = _primary_metric(dataset_name)
    qids = sorted(q for q in pools if q in labels)
    rows: list[dict] = []
    if not qids:
        return rows

    for k in cutoffs:
        hit_any = []
        gt_cov = []
        oracle_scores = []
        for qid in qids:
            lab = labels[qid]
            targets = list(lab["targets"])
            tset = set(targets)
            sub_pool = pools[qid][:k]
            hits = [cid for cid in sub_pool if cid in tset]
            misses = [cid for cid in sub_pool if cid not in tset]
            hit_any.append(1.0 if hits else 0.0)
            gt_cov.append(len(hits) / max(1, len(targets)))
            oracle_rank = hits + misses
            if dataset_name == "cirr":
                # Keep full members present so metrics() validates subset@k cleanly
                seen = set(oracle_rank)
                extra_members = [m for m in lab.get("members", []) if m not in seen]
                oracle_rank = oracle_rank + extra_members
            if oracle_rank:
                oracle_scores.append(metrics(dataset_name, oracle_rank, lab)[primary])
            else:
                oracle_scores.append(0.0)
        rows.append(
            {
                "K": int(k),
                "n": len(qids),
                "Recall@K": float(np.mean(hit_any)) * 100.0,
                "GT_Coverage": float(np.mean(gt_cov)) * 100.0,
                f"Oracle_{primary}": float(np.mean(oracle_scores)) * 100.0,
            }
        )
    return rows


def rank_tier1(
    pool_ids: list[str],
    s_r_map: Mapping[str, float],
    l_glob_map: Mapping[str, float],
    *,
    cutoff_k: int | None = None,
    w_r: float = 0.10,
    z_clip: float = 5.0,
    extra_ids: list[str] | None = None,
) -> tuple[list[str], dict[str, float]]:
    """Combine Stage 3 Global Log-Odds with Retrieval RRF prior in a strict top tier.

    Only candidates inside Stage 2 Top-`cutoff_k` receive a Stage 2 retrieval z-score;
    all `extra_ids` (Lever 2 Real-I2I / Rocchio / Reflection) outside Top-`cutoff_k`
    receive a neutral prior (z_R = 0.0) so rank #180 and rank #201 are treated identically.
    """
    base_candidates = pool_ids[:cutoff_k] if cutoff_k is not None else list(pool_ids)
    base_set = set(base_candidates)
    scored_ids: list[str] = []
    seen: set[str] = set()
    for cid in base_candidates:
        if cid in l_glob_map and cid not in seen:
            scored_ids.append(cid)
            seen.add(cid)
    if extra_ids:
        for cid in extra_ids:
            if cid in l_glob_map and cid not in seen:
                scored_ids.append(cid)
                seen.add(cid)

    if not scored_ids:
        return list(pool_ids), {}

    z_glob = zscore_clipped({cid: float(l_glob_map[cid]) for cid in scored_ids}, clip=float(z_clip))
    in_base_sr = {cid: float(s_r_map[cid]) for cid in scored_ids if cid in base_set and cid in s_r_map}
    z_r = zscore_clipped(in_base_sr) if in_base_sr else {}

    s1_map: dict[str, float] = {}
    for cid in scored_ids:
        s1_map[cid] = z_glob[cid] + float(w_r) * z_r.get(cid, 0.0)

    scored_sorted = sorted(
        scored_ids,
        key=lambda cid: (-s1_map[cid], -float(l_glob_map[cid]), -float(s_r_map.get(cid, -1e9)), cid),
    )
    remaining = [cid for cid in pool_ids if cid not in seen]
    return scored_sorted + remaining, s1_map


def worst_case_cf_penalty(
    l_pos: float,
    l_cfs: list[float],
    *,
    m: float = 0.5,
    tau: float = 1.0,
    tau0: float = 1.0,
) -> float:
    """Monotone worst-case counterfactual competition penalty (immune to double-negative trap)."""
    if not l_cfs:
        return 0.0
    l_cf_max = max(float(v) for v in l_cfs)
    gap = (l_cf_max - float(l_pos) + float(m)) / max(1e-6, float(tau))
    gate = _sigmoid(l_cf_max / max(1e-6, float(tau0)))
    return float(_softplus(gap) * gate)


def avg_sigmoid_cf_score(l_pos: float, l_cfs: list[float], *, tau: float = 1.0) -> float:
    """Original draft's average sigmoid margin (kept purely for direct ablation)."""
    if not l_cfs:
        return 0.5
    t = max(1e-6, float(tau))
    return float(np.mean([_sigmoid((float(l_pos) - float(c)) / t) for c in l_cfs]))


def rank_tier2_cf(
    tier1_ranking: list[str],
    s1_map: Mapping[str, float],
    cf_records: Mapping[str, dict],
    *,
    k2: int = 12,
    lambda_cf: float = 0.45,
    m: float = 0.5,
    tau: float = 1.0,
    tau0: float = 1.0,
    mode: str = "worst_case",
) -> tuple[list[str], dict[str, float]]:
    """Apply Lever 3A counterfactual re-ranking strictly inside `tier1_ranking[:k2]`."""
    k_eff = min(max(0, int(k2)), len(tier1_ranking))
    top_slice = list(tier1_ranking[:k_eff])
    rest = list(tier1_ranking[k_eff:])
    s2_map: dict[str, float] = {cid: float(s1_map.get(cid, 0.0)) for cid in top_slice}
    if not top_slice or not cf_records:
        return top_slice + rest, s2_map

    if mode == "worst_case":
        for cid in top_slice:
            rec = cf_records.get(cid)
            if not rec:
                continue
            l_pos = rec.get("l_pos")
            l_cfs = rec.get("l_cfs") or []
            if l_pos is None or not l_cfs:
                continue
            pen = worst_case_cf_penalty(float(l_pos), l_cfs, m=m, tau=tau, tau0=tau0)
            s2_map[cid] = float(s1_map.get(cid, 0.0)) - float(lambda_cf) * pen
    elif mode == "avg_sigmoid":
        raw_cf: dict[str, float] = {}
        for cid in top_slice:
            rec = cf_records.get(cid)
            if not rec or rec.get("l_pos") is None or not (rec.get("l_cfs") or []):
                continue
            raw_cf[cid] = avg_sigmoid_cf_score(float(rec["l_pos"]), rec["l_cfs"], tau=tau)
        z_cf = zscore_clipped(raw_cf)
        for cid in top_slice:
            if cid in z_cf:
                s2_map[cid] = float(s1_map.get(cid, 0.0)) + float(lambda_cf) * z_cf[cid]
    else:
        raise ValueError(f"Unknown CF mode: {mode}")

    orig_pos = {cid: idx for idx, cid in enumerate(top_slice)}
    reranked = sorted(top_slice, key=lambda cid: (-s2_map[cid], orig_pos[cid]))
    return reranked + rest, s2_map


def kendall_tau_agreement(order_a: list[int], order_b: list[int]) -> float:
    """Normalized Kendall tau correlation in [-1, 1] between two permutations of the same items."""
    n = len(order_a)
    if n < 2 or len(order_b) != n:
        return 0.0
    rank_a = {item: pos for pos, item in enumerate(order_a)}
    rank_b = {item: pos for pos, item in enumerate(order_b)}
    concordant = 0
    discordant = 0
    items = list(order_a)
    for i in range(n):
        for j in range(i + 1, n):
            u, v = items[i], items[j]
            da = rank_a[u] - rank_a[v]
            db = rank_b[u] - rank_b[v]
            if da * db > 0:
                concordant += 1
            elif da * db < 0:
                discordant += 1
    total = concordant + discordant
    return (concordant - discordant) / total if total > 0 else 0.0


def rank_tier3_critic(
    tier2_ranking: list[str],
    s2_map: Mapping[str, float],
    critic_rec: dict | None,
    *,
    k3: int = 6,
    w_critic: float = 0.35,
    min_tau: float = 0.0,
) -> list[str]:
    """Apply Lever 3B dual-order Borda visual critic strictly inside `tier2_ranking[:k3]`.

    Anti-regression guard: when forward and reverse grid rankings disagree (tau < min_tau),
    sets effective critic weight to 0.0 and preserves `tier2_ranking` untouched.
    """
    if not critic_rec or w_critic <= 0.0:
        return list(tier2_ranking)
    cands = list(critic_rec.get("candidates") or tier2_ranking[:k3])
    k_eff = len(cands)
    if k_eff < 2 or not set(cands).issubset(set(tier2_ranking)):
        return list(tier2_ranking)

    fwd_valid = bool(critic_rec.get("fwd_valid"))
    rev_valid = bool(critic_rec.get("rev_valid"))
    fwd_order = list(critic_rec.get("fwd_order") or [])
    rev_order = list(critic_rec.get("rev_order") or [])

    if fwd_valid and rev_valid and len(fwd_order) == k_eff and len(rev_order) == k_eff:
        agreement = kendall_tau_agreement(fwd_order, rev_order)
        if agreement < float(min_tau):
            return list(tier2_ranking)
        w_eff = float(w_critic) * (0.5 + 0.5 * agreement)
        orders = [fwd_order, rev_order]
    elif fwd_valid and len(fwd_order) == k_eff:
        w_eff = float(w_critic) * 0.5
        orders = [fwd_order]
    elif rev_valid and len(rev_order) == k_eff:
        w_eff = float(w_critic) * 0.5
        orders = [rev_order]
    else:
        return list(tier2_ranking)

    denom = max(1.0, float(k_eff - 1))
    borda: dict[str, float] = {cid: 0.0 for cid in cands}
    for order in orders:
        for pos, idx in enumerate(order):
            if 0 <= idx < k_eff:
                borda[cands[idx]] += (denom - float(pos)) / denom
    for cid in borda:
        borda[cid] /= float(len(orders))

    z_s2 = zscore_clipped({cid: float(s2_map.get(cid, 0.0)) for cid in cands})
    z_borda = zscore_clipped(borda)
    orig_pos = {cid: i for i, cid in enumerate(cands)}
    reranked = sorted(
        cands,
        key=lambda cid: (-(z_s2[cid] + w_eff * z_borda[cid]), orig_pos[cid]),
    )
    cand_set = set(cands)
    rest = [cid for cid in tier2_ranking if cid not in cand_set]
    return reranked + rest


def load_stage2_pools(path: Path) -> tuple[dict[str, list[str]], dict[str, dict[str, float]]]:
    data = np.load(path, allow_pickle=False)
    pools: dict[str, list[str]] = {}
    sr_maps: dict[str, dict[str, float]] = {}
    qids = [str(x) for x in data["qids"].tolist()]
    for qid in qids:
        pids = [str(x) for x in data[f"ids_{qid}"].tolist()]
        sr = data[f"sr_{qid}"].astype(np.float64).tolist()
        pools[qid] = pids
        sr_maps[qid] = {cid: float(s) for cid, s in zip(pids, sr)}
    return pools, sr_maps


def _load_jsonl_by_id(path: Path) -> dict[str, dict]:
    if not path.is_file():
        return {}
    return {str(row["id"]): row for row in lines(path)}


def _eval_rankings(
    dataset_name: str,
    rankings: dict[str, list[str]],
    queries_by_id: dict[str, dict],
    labels: dict[str, dict],
    *,
    baseline_primary: list[float] | None = None,
    seed: int = 17,
    bootstrap: int = 2000,
) -> tuple[dict, list[float]]:
    primary = _primary_metric(dataset_name)
    qids = sorted(rankings)
    per_q = [metrics(dataset_name, rankings[qid], labels[qid]) for qid in qids]
    keys = list(per_q[0].keys()) if per_q else [primary]
    summary: dict = {"n": len(qids), "primary_metric": primary}
    for key in keys:
        summary[key] = float(np.mean([r[key] for r in per_q])) * 100.0
    prim_vals = [r[primary] for r in per_q]
    if baseline_primary is not None and len(baseline_primary) == len(prim_vals) and prim_vals:
        diffs = [a - b for a, b in zip(prim_vals, baseline_primary)]
        refs = [queries_by_id[q]["reference"] for q in qids]
        low, high = cluster_ci(diffs, refs, seed=seed, bootstrap=bootstrap)
        summary["delta_pp"] = float(np.mean(diffs)) * 100.0
        summary["ci_low_pp"] = float(low) * 100.0 if low is not None else None
        summary["ci_high_pp"] = float(high) * 100.0 if high is not None else None
        summary["fixed"] = sum(1 for d in diffs if d > 1e-9)
        summary["broken"] = sum(1 for d in diffs if d < -1e-9)
    return summary, prim_vals


def evaluate_cache(
    dataset_name: str,
    queries: list[dict],
    labels: dict[str, dict],
    cache_dir: Path,
    cfg: dict,
    *,
    bootstrap: int = 2000,
) -> dict:
    """Evaluate all available CER-CIR stages purely on CPU from cached JSONL/NPZ files."""
    if labels is None or not labels:
        raise ValueError("Local scoring is disabled when labels are absent (e.g. CIRR test1).")
    cache_dir = Path(cache_dir)
    stage2_path = cache_dir / "stage2_pools.npz"
    if not stage2_path.is_file():
        return {"error": f"Missing {stage2_path}"}

    pools, sr_maps = load_stage2_pools(stage2_path)
    stage3_map = _load_jsonl_by_id(cache_dir / "stage3_global_logits.jsonl")
    lever2_map = _load_jsonl_by_id(cache_dir / "lever2_expansion_logits.jsonl")
    stage4_map = _load_jsonl_by_id(cache_dir / "stage4_cf_logits.jsonl")
    stage5_map = _load_jsonl_by_id(cache_dir / "stage5_critic.jsonl")

    q_by_id = {q["id"]: q for q in queries}
    qids = sorted(q for q in pools if q in labels and q in q_by_id)
    if not qids:
        return {"error": "No overlapping query IDs between cache and labels"}

    oracle_rows = compute_oracle_table(dataset_name, {q: pools[q] for q in qids}, labels)
    seed = int(cfg.get("seed", 17))
    w_r = float(cfg.get("w_r", 0.10))
    z_clip = float(cfg.get("z_clip", 5.0))
    k1 = int(cfg.get("k1", 50))
    k2 = int(cfg.get("k2", 12))
    k3 = int(cfg.get("critic_top_k", 6))

    results: list[dict] = []
    lever2_stats: dict | None = None
    oracle_after_lever2: dict | None = None

    # Baseline CER-R / Stage 2
    cer_r_rank = {q: pools[q] for q in qids}
    s_r, base_vals = _eval_rankings(dataset_name, cer_r_rank, q_by_id, labels, seed=seed, bootstrap=bootstrap)
    results.append({"method": "Stage 2 (Hybrid Retrieval)", **s_r})

    # Stage 3 sweep: E@K at K in (5, 10, 20, 32, k1)
    stage3_qids = [q for q in qids if q in stage3_map]
    if stage3_qids:
        sub_base = [
            metrics(dataset_name, cer_r_rank[q], labels[q])[_primary_metric(dataset_name)]
            for q in stage3_qids
        ]
        cutoffs = sorted({c for c in (5, 10, 20, 32, k1) if c <= k1 or c == k1})
        t1_final_rank: dict[str, list[str]] = {}
        t1_final_s1: dict[str, dict[str, float]] = {}
        for k in cutoffs:
            r_k: dict[str, list[str]] = {}
            for q in stage3_qids:
                rk, s1 = rank_tier1(
                    pools[q], sr_maps[q], stage3_map[q]["logits"], cutoff_k=k, w_r=w_r, z_clip=z_clip
                )
                r_k[q] = rk
                if k == max(cutoffs):
                    t1_final_rank[q] = rk
                    t1_final_s1[q] = s1
            sk, _ = _eval_rankings(
                dataset_name,
                r_k,
                q_by_id,
                labels,
                baseline_primary=sub_base,
                seed=seed,
                bootstrap=bootstrap,
            )
            results.append({"method": f"E@K={k} (Stage 3)", **sk})

        # Lever 2: Per-Anchor Real-I2I + Contrastive Rocchio/Reflection + optional 2-Hop
        l2_rank: dict[str, list[str]] = dict(t1_final_rank)
        l2_s1: dict[str, dict[str, float]] = dict(t1_final_s1)
        if lever2_map:
            def _extract_branch_ids(rec: dict | None) -> tuple[list[str], list[str], list[str], list[str]]:
                if not rec:
                    return [], [], [], []
                ext_logits = rec.get("logits") or {}
                if any(k in rec for k in ("new_ids_i2i", "new_ids_rocchio", "new_ids_reflect", "new_ids_2hop")):
                    i2i_ids = [c for c in (rec.get("new_ids_i2i") or []) if c in ext_logits]
                    alt_ids = [
                        c
                        for c in (*(rec.get("new_ids_rocchio") or []), *(rec.get("new_ids_reflect") or []))
                        if c in ext_logits
                    ]
                    hop_ids = [c for c in (rec.get("new_ids_2hop") or []) if c in ext_logits]
                    all_ids = [c for c in ext_logits.keys()]
                    return i2i_ids, alt_ids, hop_ids, all_ids
                # Backward-compatible v6.0 cache fallback (only `mode` + `logits` saved)
                mode = str(rec.get("mode") or "")
                all_ids = list(ext_logits.keys())
                if mode == "real_i2i":
                    return all_ids, [], [], all_ids
                if mode in ("reflect", "rocchio_neg"):
                    return [], all_ids, [], all_ids
                return [], [], [], all_ids

            mode_counts: dict[str, int] = {}
            two_hop_count = 0
            new_counts: list[int] = []
            any_i2i = False
            any_alt = False
            any_2hop = False
            expanded_pools: dict[str, list[str]] = {}
            i2i_ranks: dict[str, list[str]] = {}
            alt_ranks: dict[str, list[str]] = {}
            no2h_ranks: dict[str, list[str]] = {}

            for q in stage3_qids:
                rec = lever2_map.get(q)
                if rec:
                    m_name = str(rec.get("mode") or "none")
                    mode_counts[m_name] = mode_counts.get(m_name, 0) + 1
                ext_logits = (rec.get("logits") or {}) if rec else {}
                i2i_ids, alt_ids, hop_ids, all_ids = _extract_branch_ids(rec)
                if i2i_ids:
                    any_i2i = True
                if alt_ids:
                    any_alt = True
                if hop_ids:
                    any_2hop = True
                    two_hop_count += 1
                new_counts.append(len(ext_logits))

                def _eval_subset(subset_ids: list[str]):
                    c_logits = dict(stage3_map[q]["logits"])
                    for cid in subset_ids:
                        if cid in ext_logits:
                            c_logits[cid] = ext_logits[cid]
                    return rank_tier1(
                        pools[q], sr_maps[q], c_logits, cutoff_k=k1, w_r=w_r, z_clip=z_clip, extra_ids=subset_ids
                    )

                i2i_ranks[q], _ = _eval_subset(i2i_ids)
                alt_ranks[q], _ = _eval_subset(alt_ids)
                no2h_ids = [c for c in all_ids if c not in set(hop_ids)]
                no2h_ranks[q], _ = _eval_subset(no2h_ids)
                l2_rank[q], l2_s1[q] = _eval_subset(all_ids)

                base_top = list(pools[q][:k1])
                base_seen = set(base_top)
                expanded_pools[q] = base_top + [c for c in all_ids if c not in base_seen]

            if any_i2i:
                s_i2i, _ = _eval_rankings(
                    dataset_name, i2i_ranks, q_by_id, labels, baseline_primary=sub_base, seed=seed, bootstrap=bootstrap
                )
                results.append({"method": "+Lever 2 (Real-I2I only)", **s_i2i})
            if any_alt:
                s_alt, _ = _eval_rankings(
                    dataset_name, alt_ranks, q_by_id, labels, baseline_primary=sub_base, seed=seed, bootstrap=bootstrap
                )
                results.append({"method": "+Lever 2 (Rocchio/Reflect)", **s_alt})
            if any_2hop:
                s_no2h, _ = _eval_rankings(
                    dataset_name, no2h_ranks, q_by_id, labels, baseline_primary=sub_base, seed=seed, bootstrap=bootstrap
                )
                results.append({"method": "+Lever 2 (No 2-Hop)", **s_no2h})

            s_l2, _ = _eval_rankings(
                dataset_name,
                l2_rank,
                q_by_id,
                labels,
                baseline_primary=sub_base,
                seed=seed,
                bootstrap=bootstrap,
            )
            results.append({"method": "+Lever 2 (Full VARE)", **s_l2})

            lever2_stats = {
                "n": len(stage3_qids),
                "modes": mode_counts,
                "two_hop_count": two_hop_count,
                "mean_new_candidates": float(np.mean(new_counts)) if new_counts else 0.0,
            }
            max_exp_k = max((len(p) for p in expanded_pools.values()), default=k1)
            oracle_exp = compute_oracle_table(dataset_name, expanded_pools, labels, cutoffs=(max_exp_k,))
            if oracle_exp:
                oracle_after_lever2 = oracle_exp[0]

        # Lever 3A: Counterfactual Contrasting (both worst_case and avg_sigmoid ablation)
        t2_rank: dict[str, list[str]] = dict(l2_rank)
        t2_s2: dict[str, dict[str, float]] = dict(l2_s1)
        if stage4_map:
            for mode_name, label_name in (
                ("avg_sigmoid", "+Lever 3A (CF Avg-Sigmoid)"),
                ("worst_case", "+Lever 3A (CF Worst-Case)"),
            ):
                rm: dict[str, list[str]] = {}
                sm: dict[str, dict[str, float]] = {}
                for q in stage3_qids:
                    cf_recs = (stage4_map.get(q) or {}).get("cf") or {}
                    rk, s2 = rank_tier2_cf(
                        l2_rank[q],
                        l2_s1[q],
                        cf_recs,
                        k2=k2,
                        lambda_cf=float(cfg.get("lambda_cf", 0.45)),
                        m=float(cfg.get("cf_margin", 0.5)),
                        tau=float(cfg.get("cf_tau", 1.0)),
                        tau0=float(cfg.get("cf_tau0", 1.0)),
                        mode=mode_name,
                    )
                    rm[q] = rk
                    sm[q] = s2
                sr_m, _ = _eval_rankings(
                    dataset_name,
                    rm,
                    q_by_id,
                    labels,
                    baseline_primary=sub_base,
                    seed=seed,
                    bootstrap=bootstrap,
                )
                results.append({"method": label_name, **sr_m})
                if mode_name == "worst_case":
                    t2_rank = rm
                    t2_s2 = sm

        # Lever 3B: Dual-Order Joint Listwise Visual Critic
        if stage5_map:
            t3_rank: dict[str, list[str]] = {}
            for q in stage3_qids:
                t3_rank[q] = rank_tier3_critic(
                    t2_rank[q],
                    t2_s2[q],
                    stage5_map.get(q),
                    k3=k3,
                    w_critic=float(cfg.get("w_critic", 0.35)),
                    min_tau=float(cfg.get("critic_min_tau", 0.0)),
                )
            s_t3, _ = _eval_rankings(
                dataset_name,
                t3_rank,
                q_by_id,
                labels,
                baseline_primary=sub_base,
                seed=seed,
                bootstrap=bootstrap,
            )
            results.append({"method": "+Lever 3B (Dual-Order Critic)", **s_t3})

    return {
        "dataset": dataset_name,
        "oracle": oracle_rows,
        "oracle_after_lever2": oracle_after_lever2,
        "lever2_stats": lever2_stats,
        "methods": results,
    }


def format_report(report: dict) -> str:
    """Format an `evaluate_cache` report as readable plain-text tables."""
    if "error" in report:
        return f"[cer:eval] {report['error']}"
    ds = report["dataset"]
    primary = _primary_metric(ds)
    lines_out = [f"=== VARE-CIR / CER-CIR Evaluation ({ds.upper()}) ===", "", "Oracle Upper Bound (Stage 2 pool):"]
    lines_out.append(f"{'K':>5} | {'n':>4} | {'Recall@K':>9} | {'GT_Cov':>8} | {'Oracle ' + primary:>14}")
    lines_out.append("-" * 52)
    for row in report["oracle"]:
        lines_out.append(
            f"{row['K']:>5} | {row['n']:>4} | {row['Recall@K']:>8.2f}% | {row['GT_Coverage']:>7.2f}% | {row[f'Oracle_{primary}']:>13.2f}%"
        )

    oracle_l2 = report.get("oracle_after_lever2")
    l2_stats = report.get("lever2_stats")
    if oracle_l2 or l2_stats:
        lines_out.append("")
    if oracle_l2:
        lines_out.append(
            "Oracle after Lever 2 (verified union, max_K="
            f"{oracle_l2['K']}): Recall={oracle_l2['Recall@K']:.2f}% | "
            f"GT_Cov={oracle_l2['GT_Coverage']:.2f}% | "
            f"Oracle {primary}={oracle_l2[f'Oracle_{primary}']:.2f}%"
        )
    if l2_stats:
        modes_str = ", ".join(f"{k}={v}" for k, v in sorted((l2_stats.get("modes") or {}).items()))
        lines_out.append(
            f"Lever 2 Mode Breakdown (n={l2_stats['n']}): {modes_str} | "
            f"2-hop={l2_stats.get('two_hop_count', 0)} | "
            f"mean_new={l2_stats.get('mean_new_candidates', 0.0):.1f}"
        )

    lines_out.extend(["", "Ablation & Progression:"])
    if ds == "circo":
        header = f"{'Method':<30} | {'n':>4} | {'mAP@5':>6} | {'mAP@10':>6} | {'mAP@50':>6} | {'R@1':>6} | {'d vs R':>7} | {'fix/brk':>7}"
    elif ds == "cirr":
        header = f"{'Method':<30} | {'n':>4} | {'R@1':>6} | {'R@5':>6} | {'Sub@1':>6} | {'d vs R':>7} | {'fix/brk':>7}"
    else:
        header = f"{'Method':<30} | {'n':>4} | {primary:>6} | {'R@50' if ds == 'fashioniq' else 'R@2':>6} | {'R@1':>6} | {'d vs R':>7} | {'fix/brk':>7}"
    lines_out.append(header)
    lines_out.append("-" * len(header))
    for m in report["methods"]:
        d_str = f"{m['delta_pp']:+.2f}" if "delta_pp" in m else "   —  "
        fb_str = f"{m['fixed']}/{m['broken']}" if "fixed" in m else "   —  "
        if ds == "circo":
            lines_out.append(
                f"{m['method']:<30} | {m['n']:>4} | {m['mAP@5']:>6.2f} | {m['mAP@10']:>6.2f} | {m['mAP@50']:>6.2f} | {m['R@1']:>6.2f} | {d_str:>7} | {fb_str:>7}"
            )
        elif ds == "cirr":
            lines_out.append(
                f"{m['method']:<30} | {m['n']:>4} | {m['R@1']:>6.2f} | {m['R@5']:>6.2f} | {m['subset@1']:>6.2f} | {d_str:>7} | {fb_str:>7}"
            )
        else:
            c2 = m.get("R@50", m.get("R@2", 0.0))
            lines_out.append(
                f"{m['method']:<30} | {m['n']:>4} | {m[primary]:>6.2f} | {c2:>6.2f} | {m['R@1']:>6.2f} | {d_str:>7} | {fb_str:>7}"
            )
    return "\n".join(lines_out)
