"""Attribute utilities and acceptance rules, independent of retrieval labels."""

from collections.abc import Mapping

import numpy as np


def sigmoid_scores(positive, negative, tau=0.02):
    """Relative evidence from matrices of positive/negative cosine scores."""
    if not np.isfinite(tau) or tau <= 0:
        raise ValueError("tau must be finite and positive")
    pos, neg = np.asarray(positive, dtype=np.float64), np.asarray(negative, dtype=np.float64)
    if pos.shape != neg.shape or not np.isfinite(pos).all() or not np.isfinite(neg).all():
        raise ValueError("Invalid or misaligned pairs of CLIP scores")
    return np.exp(-np.logaddexp(0, (neg - pos) / tau))


def score_intervals(intervals, A, probabilities, *, beta=1.0, gamma=0.05, method="P"):
    """Add G, L and U to each interval, preserving path order for logging.

    The caller supplies only valid pairs D in the same order for every image.
    Empty D has no defined utility. In particular, it is distinct from U = 0.
    """
    if not intervals:
        return []
    if (
        not probabilities
        or A not in probabilities
        or len(probabilities[A]) == 0
        or any(r["id"] not in probabilities for r in intervals)
    ):
        return [dict(row, G=None, L=None, U=None) for row in intervals]
    p = np.asarray([probabilities[A], *(probabilities[r["id"]] for r in intervals)], dtype=np.float64)
    if p.ndim != 2 or not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Expected aligned probabilities between 0 and 1")
    if not np.isfinite([beta, gamma]).all():
        raise ValueError("Expected finite selection weights")
    delta = p[1:] - p[0]
    gains = ((1 - p[0]) * np.maximum(0, delta)).mean(axis=1)
    losses = (p[0] * np.maximum(0, -delta)).mean(axis=1)
    if method == "P-L":
        beta = 0.0
    if method in ("P-W", "P-out"):
        gamma = 0.0
    out = []
    for row, gain, loss in zip(intervals, gains, losses):
        u = (0.0 if method == "P-G" else gain) - beta * loss + gamma * row["width"]
        out.append(dict(row, G=float(gain), L=float(loss), U=float(u)))
    return out


def widest(intervals):
    return min(intervals, key=lambda item: (-item["width"], item["id"]))


def preference(candidates, method):
    """Return best first, breaking P-W utility ties without looking at width."""

    def key(r):
        width = 0 if method in ("P-W", "P-out") else r["width"]
        return -r["U"], -width, r["id"]

    return sorted(candidates, key=key)


def valid_verdict(labels, reference_labels=None):
    return (
        isinstance(labels, Mapping)
        and bool(labels)
        and (reference_labels is None or labels.keys() == reference_labels.keys())
        and all(v in ("pass", "fail", "unclear") for v in labels.values())
    )


def all_pass(labels):
    return valid_verdict(labels) and all(v == "pass" for v in labels.values())


def accept(A, F, middle_ids, verdicts, *, count_only=False):
    """Return A or a permitted improvement. Pass middle IDs in priority order."""
    reference = verdicts.get(A)
    if not valid_verdict(reference):
        return A
    held = {k for k, v in reference.items() if v == "pass"}
    best, size = A, len(held)
    # F first, then decreasing U. Equal pass counts never displace an earlier ID.
    for i in [F, *middle_ids]:
        labels = verdicts.get(i)
        if not valid_verdict(labels, reference):
            continue
        proven = {k for k, v in labels.items() if v == "pass"}
        if len(proven) > size and (count_only or held < proven):
            best, size = i, len(proven)
    return best


def adaptive_base_scores(
    a, b, *, drift_cos: float = 1.0, gap: float = 0.0, drift_floor: float = 0.70, use_drift_guard: bool = True
) -> tuple[np.ndarray, float]:
    """Blend initial and rewritten scores while dampening rewrite weight on semantic drift."""
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if not use_drift_guard:
        weight = 0.5
    else:
        low = drift_floor - 0.30
        drift_factor = float(np.clip((float(drift_cos) - low) / 0.30, 0.0, 1.0))
        conf_factor = 1.0 / (1.0 + max(0.0, float(gap)) * 10.0)
        weight = 0.5 * drift_factor * conf_factor
    return (1.0 - weight) * a_arr + weight * b_arr, float(weight)


def score_pool(
    entries: list[dict],
    A: str,
    probabilities: Mapping,
    base_map: Mapping[str, float],
    *,
    eta_g: float = 0.15,
    eta_l: float = 0.20,
    gamma: float = 0.05,
    use_attr: bool = True,
    role_scores: Mapping[str, float] | None = None,
    eta_role: float = 0.03,
) -> list[dict]:
    """Rerank an arbitrary Top-K candidate pool using base retrieval + attribute utility + role scores."""
    if not entries:
        return []
    has_probs = bool(use_attr and probabilities and A in probabilities and len(probabilities[A]) > 0)
    p_a = np.asarray(probabilities[A], dtype=np.float64) if has_probs else None
    role_z_map: dict[str, float] = {}
    if role_scores:
        present = [(row["id"], float(role_scores[row["id"]])) for row in entries if row["id"] in role_scores]
        if present:
            arr = np.asarray([val for _, val in present], dtype=np.float64)
            mean = float(arr.mean())
            std = float(arr.std())
            if std > 1e-8:
                for cid, val in present:
                    role_z_map[cid] = float(np.clip((val - mean) / std, -3.0, 3.0))
            else:
                for cid, _ in present:
                    role_z_map[cid] = 0.0
    out = []
    for row in entries:
        cid = row["id"]
        base = float(base_map[cid])
        width = float(row.get("width", 0.0))
        role_bonus = float(eta_role) * role_z_map.get(cid, 0.0) if role_z_map else 0.0
        if has_probs and cid in probabilities:
            p_i = np.asarray(probabilities[cid], dtype=np.float64)
            delta = p_i - p_a
            gain = float(((1.0 - p_a) * np.maximum(0.0, delta)).mean())
            loss = float((p_a * np.maximum(0.0, -delta)).mean())
            score = base + eta_g * gain - eta_l * loss + gamma * width + role_bonus
            out.append(dict(row, base=base, G=gain, L=loss, S_rerank=float(score)))
        else:
            score = base + gamma * width + role_bonus
            out.append(dict(row, base=base, G=None, L=None, S_rerank=float(score)))
    return sorted(out, key=lambda r: (-r["S_rerank"], -r["base"], r["id"]))


def rank_verified_v4(
    A: str,
    candidate_ids: list[str],
    verdicts: Mapping,
    tie_scores: Mapping[str, float],
    *,
    count_only: bool = False,
    unclear_penalty: float = 0.25,
) -> tuple[list[str], str]:
    """Preservation-aware ranking of ALL verified candidates.

    Demotes candidates that violate conditions passed by A below all preserved
    candidates, ranks by verified pass count (penalizing 'unclear'), and breaks
    ties continuously using tie_scores. Uses (-orig_pos) as the final tie-breaker
    so ranked[0] matches accept_v4(...) identically on every input.
    """
    ordered = list(dict.fromkeys([A, *candidate_ids]))
    reference = verdicts.get(A)
    if not valid_verdict(reference):
        valid_candidates = [i for i in ordered if valid_verdict(verdicts.get(i))]
        if not valid_candidates:
            return ordered, "retain_A"
        invalid_candidates = [i for i in ordered if i not in valid_candidates]
        valid_sorted = sorted(
            valid_candidates,
            key=lambda i: (float(tie_scores.get(i, -1e9)), i != A, i),
            reverse=True,
        )
        ranked = valid_sorted + invalid_candidates
        return ranked, "retain_A" if ranked[0] == A else "v4_verified_fallback"

    held = {k for k, v in reference.items() if v == "pass"}
    a_pass_count = len(held)
    keyed = []
    for pos, i in enumerate(ordered):
        labels = verdicts.get(i)
        if valid_verdict(labels, reference):
            proven = {k for k, v in labels.items() if v == "pass"}
            failed = {k for k, v in labels.items() if v == "fail"}
            unclear = {k for k, v in labels.items() if v == "unclear"}
            preserved = 1 if (count_only or i == A or not (held & failed)) else 0
            key = (
                1,
                preserved,
                len(proven),
                -len(failed),
                -float(unclear_penalty) * len(unclear),
                float(tie_scores.get(i, -1e9)),
                -pos,
            )
        else:
            key = (0, 0, -1, -1, 0.0, float(tie_scores.get(i, -1e9)), -pos)
        keyed.append((key, i))
    keyed.sort(key=lambda item: item[0], reverse=True)
    ranked = [i for _, i in keyed]
    winner = ranked[0]
    if winner == A:
        return ranked, "retain_A"
    best_pass = sum(v == "pass" for v in verdicts[winner].values())
    if best_pass > a_pass_count:
        return ranked, "v4_verified_improve"
    return ranked, "v4_verified_tiebreak"


def accept_v4(
    A: str,
    candidate_ids: list[str],
    verdicts: Mapping,
    tie_scores: Mapping[str, float],
    *,
    count_only: bool = False,
    unclear_penalty: float = 0.25,
) -> tuple[str, str]:
    """Preservation-aware acceptance with continuous tie-breaking.

    1. Reject candidates that flip any condition passed by A into 'fail'.
    2. Prefer higher verified pass count (penalizing 'unclear').
    3. Break ties using tie_scores (e.g. S_rerank or S_base) instead of blindly keeping A.
    """
    ordered = list(dict.fromkeys([A, *candidate_ids]))
    reference = verdicts.get(A)
    if not valid_verdict(reference):
        valid_candidates = [i for i in ordered if valid_verdict(verdicts.get(i))]
        if not valid_candidates:
            return A, "retain_A"
        best = max(valid_candidates, key=lambda i: (float(tie_scores.get(i, -1e9)), i != A, i))
        return best, "retain_A" if best == A else "v4_verified_fallback"

    held = {k for k, v in reference.items() if v == "pass"}
    a_pass_count = len(held)
    best_id = A
    best_key = None

    for i in ordered:
        labels = verdicts.get(i)
        if not valid_verdict(labels, reference):
            continue
        proven = {k for k, v in labels.items() if v == "pass"}
        failed = {k for k, v in labels.items() if v == "fail"}
        unclear = {k for k, v in labels.items() if v == "unclear"}
        if not count_only and i != A:
            # Strict preservation: never turn a condition A passed into a visible violation.
            if held & failed:
                continue
        key = (
            len(proven),
            -len(failed),
            -float(unclear_penalty) * len(unclear),
            float(tie_scores.get(i, -1e9)),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_id = i

    if best_id == A:
        return A, "retain_A"
    best_pass = sum(v == "pass" for v in verdicts[best_id].values())
    if best_pass > a_pass_count:
        return best_id, "v4_verified_improve"
    return best_id, "v4_verified_tiebreak"
