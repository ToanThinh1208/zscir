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
    if not probabilities or len(probabilities[A]) == 0:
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
