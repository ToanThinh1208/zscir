"""Lever 1 (Role-Aware Multi-Vector Retrieval + Hubness) and Lever 2A (Verified-Anchor Real-I2I)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from baseline.clip_slerp import slerp


def _unit_vec(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float64)
    norm = float(np.linalg.norm(arr))
    if not np.isfinite(norm) or norm <= 0.0:
        raise ValueError("Invalid zero or non-finite vector")
    return arr / norm


def _unit_rows(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms)) or np.any(norms <= 0.0):
        raise ValueError("Invalid zero or non-finite embedding row")
    return arr / norms


def logsumexp_scores(sim_matrix: np.ndarray, tau: float = 0.05) -> np.ndarray:
    """Numerically stable soft-max across multiple positive hypotheses (axis=1)."""
    if tau <= 0.0 or not np.isfinite(tau):
        raise ValueError("tau must be positive and finite")
    sim = np.asarray(sim_matrix, dtype=np.float64)
    if sim.ndim != 2 or sim.shape[1] == 0:
        raise ValueError("Expected 2D non-empty similarity matrix")
    if sim.shape[1] == 1:
        return sim[:, 0].copy()
    max_s = sim.max(axis=1, keepdims=True)
    exp_s = np.exp((sim - max_s) / tau)
    return (max_s[:, 0] + tau * np.log(np.mean(exp_s, axis=1))).astype(np.float64)


def _rank_map_topk(cand_ids: list[str], scores: np.ndarray, top_k: int) -> dict[str, int]:
    n = len(cand_ids)
    k = min(n, max(1, int(top_k)))
    if k < n:
        idx = np.argpartition(scores, n - k)[n - k :]
    else:
        idx = np.arange(n)
    ordered = sorted(idx.tolist(), key=lambda i: (-float(scores[i]), cand_ids[i]))
    return {cand_ids[i]: rank for rank, i in enumerate(ordered, start=1)}


def _rrf_combine(
    cand_ids: list[str],
    branches: list[np.ndarray],
    weights: list[float],
    *,
    rrf_k: int = 60,
    top_k_per_branch: int = 200,
) -> tuple[dict[str, float], set[str]]:
    score_map: dict[str, float] = {}
    union_ids: set[str] = set()
    for scores, w in zip(branches, weights):
        if w <= 0.0:
            continue
        rmap = _rank_map_topk(cand_ids, scores, top_k_per_branch)
        union_ids.update(rmap.keys())
        for cid, r in rmap.items():
            score_map[cid] = score_map.get(cid, 0.0) + float(w) / (float(rrf_k) + float(r))
    return score_map, union_ids


def retrieve_role_multivector(
    ids: list[str],
    vectors: np.ndarray,
    lookup: dict[str, int],
    ref_id: str,
    hyp: dict,
    encode_texts: Callable[[list[str]], np.ndarray],
    cfg: dict,
    *,
    hubness: np.ndarray | None = None,
) -> dict:
    """Lever 1: 3-branch Role-Aware Multi-Vector retrieval with RRF and optional hubness norm.

    Branches:
      - global: LogSumExp across up to 5 positive captions.
      - slerp:  Conservative SLERP (alpha >= 0.80) between reference image and mean positive text.
      - role:   q_core + w_edit * edit - w_keep -> + w_keep * keep - w_sup * max(0, neg - core).
    """
    cand_ids = [i for i in ids if i != ref_id]
    if not cand_ids:
        return {"pool_ids": [], "top_k1": [], "s_r": {}, "s_global": {}, "s_slerp": {}, "s_role": {}}

    cand_indices = np.fromiter((lookup[i] for i in cand_ids), dtype=np.int64, count=len(cand_ids))
    if len(cand_indices) * 2 >= len(vectors):
        use_full_matmul = True
        cand_vecs = None
    else:
        use_full_matmul = False
        cand_vecs = np.asarray(vectors[cand_indices], dtype=np.float32)

    def _matvec(q_mat: np.ndarray) -> np.ndarray:
        q = np.asarray(q_mat, dtype=np.float32)
        if use_full_matmul:
            return (vectors @ q)[cand_indices].astype(np.float64)
        return (cand_vecs @ q).astype(np.float64)

    q_core = hyp["q_core"]
    positives = list(hyp.get("positives") or [q_core])
    if q_core not in positives:
        positives = [q_core, *positives]
    roles = hyp.get("roles") or {}
    edit_phrases = list(roles.get("edit") or [])
    keep_phrases = list(roles.get("keep") or [])
    remove_phrases = list(roles.get("remove") or [])
    cf_ref_texts = [
        c["text"]
        for c in (hyp.get("counterfactuals") or [])
        if c.get("kind") == "cf_ref" and c.get("text")
    ]
    neg_phrases = remove_phrases + cf_ref_texts

    # Batch-encode all unique texts in a single CLIP call.
    all_texts: list[str] = []
    text_idx: dict[str, int] = {}
    for t in [q_core, *positives, *edit_phrases, *keep_phrases, *neg_phrases]:
        if t and t not in text_idx:
            text_idx[t] = len(all_texts)
            all_texts.append(t)

    encoded = _unit_rows(encode_texts(all_texts))

    def _vecs(texts: list[str]) -> np.ndarray | None:
        uniq = [text_idx[t] for t in texts if t in text_idx]
        return encoded[uniq] if uniq else None

    core_vec = encoded[text_idx[q_core]]
    pos_vecs = _vecs(positives)
    assert pos_vecs is not None

    # Branch A: Multi-Caption LogSumExp
    sim_pos = _matvec(pos_vecs.T)
    s_global = logsumexp_scores(sim_pos, tau=float(cfg.get("lse_tau", 0.05)))

    # Branch B: Conservative SLERP
    mean_pos = _unit_vec(pos_vecs.mean(axis=0))
    ref_vec = _unit_vec(vectors[lookup[ref_id]])
    alphas = [float(a) for a in cfg.get("alphas", (0.80, 0.90, 1.0))]
    raw_aw = np.asarray(cfg.get("alpha_weights", [1.0] * len(alphas)), dtype=np.float64)
    if len(raw_aw) != len(alphas) or raw_aw.sum() <= 0:
        raw_aw = np.full(len(alphas), 1.0 / len(alphas), dtype=np.float64)
    else:
        raw_aw = raw_aw / raw_aw.sum()
    q_slerps = np.stack([slerp(ref_vec, mean_pos, a) for a in alphas], axis=1)  # (d, len(alphas))
    s_slerp = (_matvec(q_slerps) * raw_aw[None, :]).sum(axis=1)

    # Branch C: Role-Aware Multi-Vector (MulVec-inspired)
    core_sim = _matvec(core_vec)
    s_role = core_sim.copy()
    edit_vecs = _vecs(edit_phrases)
    if edit_vecs is not None:
        s_role += float(cfg.get("role_edit_weight", 0.30)) * _matvec(edit_vecs.T).mean(axis=1)
    keep_vecs = _vecs(keep_phrases)
    if keep_vecs is not None:
        s_role += float(cfg.get("role_keep_weight", 0.15)) * _matvec(keep_vecs.T).mean(axis=1)
    neg_vecs = _vecs(neg_phrases)
    if neg_vecs is not None:
        neg_sim = _matvec(neg_vecs.T)
        penalty = np.maximum(0.0, neg_sim - core_sim[:, None]).mean(axis=1)
        s_role -= float(cfg.get("role_suppress_weight", 0.20)) * penalty

    # Optional leak-free gallery hubness penalty
    gamma_hub = float(cfg.get("hubness_gamma", 0.25))
    if hubness is not None and gamma_hub > 0.0:
        adj = gamma_hub * np.asarray(hubness[cand_indices], dtype=np.float64)
        s_global = s_global - adj
        s_slerp = s_slerp - adj
        s_role = s_role - adj

    pool_save_k = int(cfg.get("pool_save_k", 200))
    rrf_k = int(cfg.get("rrf_k", 60))
    rrf_w = list(cfg.get("rrf_weights", (1.0, 0.7, 0.8)))

    # If the candidate pool is already small (e.g. GeneCIS 10-15 items), score all of them.
    branch_top = len(cand_ids) if len(cand_ids) <= pool_save_k else pool_save_k
    rrf_scores, union_ids = _rrf_combine(
        cand_ids,
        [s_global, s_slerp, s_role],
        rrf_w,
        rrf_k=rrf_k,
        top_k_per_branch=branch_top,
    )

    pool_ids = sorted(union_ids, key=lambda cid: (-rrf_scores[cid], cid))[:pool_save_k]
    id_to_pos = {cid: i for i, cid in enumerate(cand_ids)}
    k1 = int(cfg.get("k1", 50))
    return {
        "pool_ids": pool_ids,
        "top_k1": pool_ids[:k1],
        "s_r": {cid: float(rrf_scores[cid]) for cid in pool_ids},
        "s_global": {cid: float(s_global[id_to_pos[cid]]) for cid in pool_ids},
        "s_slerp": {cid: float(s_slerp[id_to_pos[cid]]) for cid in pool_ids},
        "s_role": {cid: float(s_role[id_to_pos[cid]]) for cid in pool_ids},
    }


def _select_new_topk(
    ids: list[str],
    scores: np.ndarray,
    excluded: set[str],
    top_k: int,
) -> tuple[list[str], list[float]]:
    if top_k <= 0 or len(ids) == 0:
        return [], []
    masked = np.asarray(scores, dtype=np.float64).copy()
    for idx, cid in enumerate(ids):
        if cid in excluded:
            masked[idx] = -1e9
    valid_count = int(np.sum(masked > -1e8))
    k_eff = min(top_k, valid_count)
    if k_eff <= 0:
        return [], []
    if k_eff < len(ids):
        cand_idx = np.argpartition(masked, len(ids) - k_eff)[len(ids) - k_eff :]
    else:
        cand_idx = np.where(masked > -1e8)[0]
    ordered = sorted(cand_idx.tolist(), key=lambda i: (-float(masked[i]), ids[i]))[:k_eff]
    return [ids[i] for i in ordered], [float(scores[i]) for i in ordered]


def expand_real_i2i(
    ids: list[str],
    vectors: np.ndarray,
    lookup: dict[str, int],
    ref_id: str,
    anchor_ids: list[str],
    anchor_weights: list[float],
    already_seen: set[str],
    *,
    top_k: int = 20,
    hubness: np.ndarray | None = None,
    hubness_gamma: float = 0.25,
) -> tuple[list[str], list[float]]:
    """Lever 2A: Retrieve real visual neighbors around VLM-verified anchor images."""
    valid_pairs = [(aid, float(w)) for aid, w in zip(anchor_ids, anchor_weights) if aid in lookup and w > 0]
    if not valid_pairs:
        return [], []
    raw_w = np.asarray([w for _, w in valid_pairs], dtype=np.float64)
    raw_w = raw_w / raw_w.sum()
    anchor_vecs = np.asarray([vectors[lookup[aid]] for aid, _ in valid_pairs], dtype=np.float64)
    centroid = _unit_vec((anchor_vecs * raw_w[:, None]).sum(axis=0)).astype(np.float32)

    pool_indices = np.fromiter((lookup[i] for i in ids), dtype=np.int64, count=len(ids))
    if len(pool_indices) * 2 >= len(vectors):
        scores = (vectors @ centroid)[pool_indices].astype(np.float64)
    else:
        scores = (vectors[pool_indices] @ centroid).astype(np.float64)

    if hubness is not None and hubness_gamma > 0.0:
        scores = scores - float(hubness_gamma) * np.asarray(hubness[pool_indices], dtype=np.float64)

    excluded = set(already_seen)
    excluded.add(ref_id)
    excluded.update(aid for aid, _ in valid_pairs)
    return _select_new_topk(ids, scores, excluded, top_k)


def expand_reflection_t2i(
    ids: list[str],
    vectors: np.ndarray,
    lookup: dict[str, int],
    ref_id: str,
    q_reflect: str,
    edit_phrases: list[str],
    encode_texts: Callable[[list[str]], np.ndarray],
    already_seen: set[str],
    *,
    top_k: int = 15,
    edit_weight: float = 0.25,
    hubness: np.ndarray | None = None,
    hubness_gamma: float = 0.25,
) -> tuple[list[str], list[float]]:
    """Lever 2B: Retrieve new candidates from counterfactual-guided reflected query."""
    texts = [q_reflect] + [p for p in edit_phrases if p]
    if not texts or not q_reflect.strip():
        return [], []
    vecs = _unit_rows(encode_texts(texts))
    q_vec = vecs[0]
    pool_indices = np.fromiter((lookup[i] for i in ids), dtype=np.int64, count=len(ids))
    if len(pool_indices) * 2 >= len(vectors):
        scores = (vectors @ q_vec.astype(np.float32))[pool_indices].astype(np.float64)
        if len(vecs) > 1:
            e_scores = (vectors @ vecs[1:].T.astype(np.float32))[pool_indices].mean(axis=1).astype(np.float64)
            scores = scores + float(edit_weight) * e_scores
    else:
        sub = vectors[pool_indices]
        scores = (sub @ q_vec.astype(np.float32)).astype(np.float64)
        if len(vecs) > 1:
            scores = scores + float(edit_weight) * (sub @ vecs[1:].T.astype(np.float32)).mean(axis=1).astype(np.float64)

    if hubness is not None and hubness_gamma > 0.0:
        scores = scores - float(hubness_gamma) * np.asarray(hubness[pool_indices], dtype=np.float64)

    excluded = set(already_seen)
    excluded.add(ref_id)
    return _select_new_topk(ids, scores, excluded, top_k)
