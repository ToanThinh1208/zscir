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
    instruction: str | None = None,
) -> dict:
    """Stage 2 retrieval with RRF fusion and optional hubness norm.

    When `instruction` is provided (VARE-CIR v6.1 default), uses the minimal-load
    3-branch hybrid reference-preserving retriever:
      - slerp:  Multi-alpha SLERP between reference image and mean positive text.
      - global: LogSumExp across positive captions.
      - r1:     R1-SLERP safety branch between reference image and raw instruction.
      - role:   Optional legacy role branch (enabled when `role_rrf_weight > 0`).

    When `instruction` is None (legacy call signature), preserves the original
    (global, slerp, role) branch combination for backward compatibility.
    """
    cand_ids = [i for i in ids if i != ref_id]
    if not cand_ids:
        return {"pool_ids": [], "top_k1": [], "s_r": {}, "s_global": {}, "s_slerp": {}, "s_role": {}, "s_r1": {}}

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
    instr_text = instruction.strip() if isinstance(instruction, str) and instruction.strip() else None
    role_rrf_w = float(cfg.get("role_rrf_weight", 0.0))
    need_role = (instr_text is None) or (role_rrf_w > 0.0)

    roles = hyp.get("roles") or {}
    edit_phrases = list(roles.get("edit") or []) if need_role else []
    keep_phrases = list(roles.get("keep") or []) if need_role else []
    remove_phrases = list(roles.get("remove") or []) if need_role else []
    cf_ref_texts = (
        [
            c["text"]
            for c in (hyp.get("counterfactuals") or [])
            if c.get("kind") == "cf_ref" and c.get("text")
        ]
        if need_role
        else []
    )
    neg_phrases = remove_phrases + cf_ref_texts

    # Batch-encode all unique texts in a single CLIP call.
    all_texts: list[str] = []
    text_idx: dict[str, int] = {}
    for t in [q_core, *positives, *([instr_text] if instr_text else []), *edit_phrases, *keep_phrases, *neg_phrases]:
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
    instr_vec = encoded[text_idx[instr_text]] if instr_text and instr_text in text_idx else None

    # Branch A: Multi-Caption LogSumExp (T2I)
    sim_pos = _matvec(pos_vecs.T)
    s_global = logsumexp_scores(sim_pos, tau=float(cfg.get("lse_tau", 0.05)))

    # Branch B: Reference-Preserving Multi-Alpha SLERP
    mean_pos = instr_vec if (hyp.get("fallback") and instr_vec is not None) else _unit_vec(pos_vecs.mean(axis=0))
    ref_vec = _unit_vec(vectors[lookup[ref_id]])
    alphas = [float(a) for a in cfg.get("alphas", (0.55, 0.75, 0.90))]
    raw_aw = np.asarray(cfg.get("alpha_weights", [1.0] * len(alphas)), dtype=np.float64)
    if len(raw_aw) != len(alphas) or raw_aw.sum() <= 0:
        raw_aw = np.full(len(alphas), 1.0 / len(alphas), dtype=np.float64)
    else:
        raw_aw = raw_aw / raw_aw.sum()
    q_slerps = np.stack([slerp(ref_vec, mean_pos, a) for a in alphas], axis=1)  # (d, len(alphas))
    s_slerp = (_matvec(q_slerps) * raw_aw[None, :]).sum(axis=1)

    # Branch C: R1-SLERP safety branch (raw instruction, immune to VLM hallucination)
    s_r1: np.ndarray | None = None
    if instr_vec is not None:
        r1_alpha = float(cfg.get("r1_slerp_alpha", 0.80))
        q_r1 = slerp(ref_vec, instr_vec, r1_alpha)
        s_r1 = _matvec(q_r1)

    # Optional Branch D: Role-Aware Multi-Vector
    s_role: np.ndarray | None = None
    if need_role:
        core_sim = _matvec(core_vec)
        s_role = core_sim.copy()
        edit_vecs = _vecs(edit_phrases)
        if edit_vecs is not None:
            s_role += float(cfg.get("role_edit_weight", 0.08)) * _matvec(edit_vecs.T).mean(axis=1)
        keep_vecs = _vecs(keep_phrases)
        if keep_vecs is not None:
            s_role += float(cfg.get("role_keep_weight", 0.05)) * _matvec(keep_vecs.T).mean(axis=1)
        neg_vecs = _vecs(neg_phrases)
        if neg_vecs is not None:
            neg_sim = _matvec(neg_vecs.T)
            penalty = np.maximum(0.0, neg_sim - core_sim[:, None]).mean(axis=1)
            s_role -= float(cfg.get("role_suppress_weight", 0.08)) * penalty

    # Optional leak-free gallery hubness penalty (disabled by default in v6.1)
    gamma_hub = float(cfg.get("hubness_gamma", 0.0))
    if hubness is not None and gamma_hub > 0.0:
        adj = gamma_hub * np.asarray(hubness[cand_indices], dtype=np.float64)
        s_global = s_global - adj
        s_slerp = s_slerp - adj
        if s_r1 is not None:
            s_r1 = s_r1 - adj
        if s_role is not None:
            s_role = s_role - adj

    pool_save_k = int(cfg.get("pool_save_k", 200))
    rrf_k = int(cfg.get("rrf_k", 60))
    rrf_w = list(cfg.get("rrf_weights", (1.0, 0.8, 0.6)))

    if instr_vec is not None and s_r1 is not None:
        branches = [s_slerp, s_global, s_r1]
        weights = [float(w) for w in rrf_w[:3]]
        if len(weights) < 3:
            weights = [1.0, 0.8, 0.6]
        if s_role is not None and role_rrf_w > 0.0:
            branches.append(s_role)
            weights.append(role_rrf_w)
    else:
        assert s_role is not None
        branches = [s_global, s_slerp, s_role]
        weights = [float(w) for w in rrf_w[:3]]
        if len(weights) < 3:
            weights = [1.0, 0.8, 0.6]

    # If the candidate pool is already small (e.g. GeneCIS 10-15 items), score all of them.
    branch_top = len(cand_ids) if len(cand_ids) <= pool_save_k else pool_save_k
    rrf_scores, union_ids = _rrf_combine(
        cand_ids,
        branches,
        weights,
        rrf_k=rrf_k,
        top_k_per_branch=branch_top,
    )

    pool_ids = sorted(union_ids, key=lambda cid: (-rrf_scores[cid], cid))[:pool_save_k]
    id_to_pos = {cid: i for i, cid in enumerate(cand_ids)}
    k1 = int(cfg.get("k1", 50))
    out = {
        "pool_ids": pool_ids,
        "top_k1": pool_ids[:k1],
        "s_r": {cid: float(rrf_scores[cid]) for cid in pool_ids},
        "s_global": {cid: float(s_global[id_to_pos[cid]]) for cid in pool_ids},
        "s_slerp": {cid: float(s_slerp[id_to_pos[cid]]) for cid in pool_ids},
        "s_role": {cid: float(s_role[id_to_pos[cid]]) for cid in pool_ids} if s_role is not None else {},
    }
    if s_r1 is not None:
        out["s_r1"] = {cid: float(s_r1[id_to_pos[cid]]) for cid in pool_ids}
    return out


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
    q_core_vec: np.ndarray | None = None,
    beta_anchor: float = 0.0,
    aggregate: str = "per_anchor_max",
    hubness: np.ndarray | None = None,
    hubness_gamma: float = 0.0,
) -> tuple[list[str], list[float]]:
    """Lever 2A: Retrieve real visual neighbors around VLM-verified anchor images.

    Supports semantic-guided steering (`slerp(anchor, q_core_vec, beta_anchor)`) and
    `per_anchor_max` aggregation (avoids blurring distinct anchor viewpoints).
    """
    valid_pairs = [(aid, float(w)) for aid, w in zip(anchor_ids, anchor_weights) if aid in lookup and w > 0]
    if not valid_pairs:
        return [], []
    raw_w = np.asarray([w for _, w in valid_pairs], dtype=np.float64)
    steered: list[np.ndarray] = []
    q_unit = _unit_vec(q_core_vec) if (q_core_vec is not None and float(beta_anchor) > 0.0) else None
    for aid, _ in valid_pairs:
        a_vec = _unit_vec(vectors[lookup[aid]])
        if q_unit is not None:
            a_vec = slerp(a_vec, q_unit, float(beta_anchor))
        steered.append(a_vec)

    pool_indices = np.fromiter((lookup[i] for i in ids), dtype=np.int64, count=len(ids))
    if aggregate == "centroid":
        norm_w = raw_w / raw_w.sum()
        centroid = _unit_vec((np.asarray(steered, dtype=np.float64) * norm_w[:, None]).sum(axis=0)).astype(
            np.float32
        )
        if len(pool_indices) * 2 >= len(vectors):
            scores = (vectors @ centroid)[pool_indices].astype(np.float64)
        else:
            scores = (vectors[pool_indices] @ centroid).astype(np.float64)
    elif aggregate == "per_anchor_max":
        rel_w = 0.85 + 0.15 * (raw_w / max(1e-12, float(raw_w.max())))
        anchor_mat = np.asarray(steered, dtype=np.float32)  # (m, d)
        if len(pool_indices) * 2 >= len(vectors):
            sims = (vectors @ anchor_mat.T)[pool_indices].astype(np.float64)
        else:
            sims = (vectors[pool_indices] @ anchor_mat.T).astype(np.float64)
        scores = (sims * rel_w[None, :]).max(axis=1)
    else:
        raise ValueError(f"Unknown Real-I2I aggregate mode: {aggregate}")

    if hubness is not None and hubness_gamma > 0.0:
        scores = scores - float(hubness_gamma) * np.asarray(hubness[pool_indices], dtype=np.float64)

    excluded = set(already_seen)
    excluded.add(ref_id)
    excluded.update(aid for aid, _ in valid_pairs)
    return _select_new_topk(ids, scores, excluded, top_k)


def expand_contrastive_rocchio(
    ids: list[str],
    vectors: np.ndarray,
    lookup: dict[str, int],
    ref_id: str,
    q_core_vec: np.ndarray | None,
    instr_vec: np.ndarray | None,
    pos_anchor_ids: list[str],
    pos_anchor_weights: list[float],
    neg_ids: list[str],
    already_seen: set[str],
    *,
    top_k: int = 20,
    init_alpha: float = 0.75,
    r1_alpha: float = 0.80,
    pos_weight: float = 0.35,
    neg_weight: float = 0.25,
    use_r1_branch: bool = False,
    hubness: np.ndarray | None = None,
    hubness_gamma: float = 0.0,
) -> tuple[list[str], list[float]]:
    """Lever 2B (Minimal-Load): VLM-Guided Contrastive Rocchio expansion (0 VLM generation).

    Uses Stage 3 verified positives (anchors) and verified hard negatives (top Stage 2
    candidates strongly rejected by the VLM) to steer the query away from false clusters.
    """
    ref_vec = _unit_vec(vectors[lookup[ref_id]]) if ref_id in lookup else None
    if ref_vec is not None and q_core_vec is not None:
        q_init = slerp(ref_vec, _unit_vec(q_core_vec), float(init_alpha))
    elif q_core_vec is not None:
        q_init = _unit_vec(q_core_vec)
    elif ref_vec is not None and instr_vec is not None:
        q_init = slerp(ref_vec, _unit_vec(instr_vec), float(r1_alpha))
    elif instr_vec is not None:
        q_init = _unit_vec(instr_vec)
    elif ref_vec is not None:
        q_init = ref_vec
    else:
        return [], []

    v_pos: np.ndarray | None = None
    valid_pos = [(aid, float(w)) for aid, w in zip(pos_anchor_ids, pos_anchor_weights) if aid in lookup and w > 0]
    if valid_pos and float(pos_weight) > 0.0:
        pw = np.asarray([w for _, w in valid_pos], dtype=np.float64)
        pw = pw / pw.sum()
        p_mat = np.asarray([vectors[lookup[aid]] for aid, _ in valid_pos], dtype=np.float64)
        p_raw = (p_mat * pw[:, None]).sum(axis=0)
        p_norm = float(np.linalg.norm(p_raw))
        if np.isfinite(p_norm) and p_norm > 1e-6:
            v_pos = p_raw / p_norm

    v_neg: np.ndarray | None = None
    valid_neg = [nid for nid in neg_ids if nid in lookup]
    if valid_neg and float(neg_weight) > 0.0:
        n_mat = np.asarray([vectors[lookup[nid]] for nid in valid_neg], dtype=np.float64)
        n_raw = n_mat.mean(axis=0)
        n_norm = float(np.linalg.norm(n_raw))
        if np.isfinite(n_norm) and n_norm > 1e-6:
            v_neg = n_raw / n_norm

    q_roc_raw = q_init.copy()
    if v_pos is not None:
        q_roc_raw = q_roc_raw + float(pos_weight) * v_pos
    if v_neg is not None:
        q_roc_raw = q_roc_raw - float(neg_weight) * v_neg
    roc_norm = float(np.linalg.norm(q_roc_raw))
    q_roc = (q_roc_raw / roc_norm if (np.isfinite(roc_norm) and roc_norm > 1e-6) else q_init).astype(np.float32)

    pool_indices = np.fromiter((lookup[i] for i in ids), dtype=np.int64, count=len(ids))
    if len(pool_indices) * 2 >= len(vectors):
        scores = (vectors @ q_roc)[pool_indices].astype(np.float64)
    else:
        scores = (vectors[pool_indices] @ q_roc).astype(np.float64)

    if use_r1_branch and ref_vec is not None and instr_vec is not None:
        q_r1_raw = slerp(ref_vec, _unit_vec(instr_vec), float(r1_alpha))
        if v_neg is not None:
            q_r1_raw = q_r1_raw - float(neg_weight) * v_neg
        r1_norm = float(np.linalg.norm(q_r1_raw))
        if np.isfinite(r1_norm) and r1_norm > 1e-6:
            q_r1 = (q_r1_raw / r1_norm).astype(np.float32)
            if len(pool_indices) * 2 >= len(vectors):
                scores_r1 = (vectors @ q_r1)[pool_indices].astype(np.float64)
            else:
                scores_r1 = (vectors[pool_indices] @ q_r1).astype(np.float64)
            scores = np.maximum(scores, scores_r1)

    if hubness is not None and hubness_gamma > 0.0:
        scores = scores - float(hubness_gamma) * np.asarray(hubness[pool_indices], dtype=np.float64)

    excluded = set(already_seen)
    excluded.add(ref_id)
    excluded.update(aid for aid, _ in valid_pos)
    excluded.update(valid_neg)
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
    ref_alphas: tuple[float, ...] = (0.65, 0.80, 0.95),
    hubness: np.ndarray | None = None,
    hubness_gamma: float = 0.0,
) -> tuple[list[str], list[float]]:
    """Optional Lever 2B ablation: Retrieve new candidates from reflected query with ref SLERP."""
    texts = [q_reflect] + [p for p in edit_phrases if p]
    if not texts or not q_reflect.strip():
        return [], []
    vecs = _unit_rows(encode_texts(texts))
    q_vec = vecs[0]
    pool_indices = np.fromiter((lookup[i] for i in ids), dtype=np.int64, count=len(ids))
    if ref_id in lookup and ref_alphas:
        ref_vec = _unit_vec(vectors[lookup[ref_id]])
        q_slerps = np.stack([slerp(ref_vec, q_vec, float(a)) for a in ref_alphas], axis=1).astype(np.float32)
        if len(pool_indices) * 2 >= len(vectors):
            scores = (vectors @ q_slerps)[pool_indices].mean(axis=1).astype(np.float64)
            if len(vecs) > 1:
                e_scores = (vectors @ vecs[1:].T.astype(np.float32))[pool_indices].mean(axis=1).astype(np.float64)
                scores = scores + float(edit_weight) * e_scores
        else:
            sub = vectors[pool_indices]
            scores = (sub @ q_slerps).mean(axis=1).astype(np.float64)
            if len(vecs) > 1:
                scores = scores + float(edit_weight) * (sub @ vecs[1:].T.astype(np.float32)).mean(axis=1).astype(np.float64)
    elif len(pool_indices) * 2 >= len(vectors):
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
