"""Adapted G-MIXER (R4). See arXiv:2604.14710 §3.2 and docs/baselines.md."""

import numpy as np

from zscir.path import order

from .clip_slerp import slerp

RATIOS = (0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00)


def explicit_scores(base, modification, include, exclude):
    """Equations 5 and 6. All arguments are aligned cosine scores."""
    return modification + base + np.maximum(0, base - exclude) - np.maximum(0, base - include)


def _top_indices(ids, scores, k):
    """Find top-k with deterministic boundary ties without sorting the gallery."""
    if k >= len(scores):
        return np.arange(len(scores))
    threshold = np.partition(scores, -k)[-k]
    better = np.flatnonzero(scores > threshold)
    ties = np.flatnonzero(scores == threshold)
    chosen = sorted(ties, key=ids.__getitem__)[: k - len(better)]
    return np.concatenate((better, chosen))


def rank(ids, vectors, image, instruction, model, description, include, exclude, *, top_k=100):
    """Return the entire ranking and the number of distinct ER candidates."""
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    reference = model.encode_images([image])[0]
    target, mod, inc, exc = model.encode_texts(
        [description, instruction, " and ".join(include), " and ".join(exclude)]
    )
    mixtures = np.stack([slerp(reference, target, w) for w in RATIOS])
    scores = mixtures.astype(vectors.dtype) @ vectors.T
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite G-MIXER similarity")

    # Match the authors' max aggregation only over lists retrieving this ID.
    best = np.full(len(ids), -np.inf)
    for row in scores:
        idx = _top_indices(ids, row, top_k)
        best[idx] = np.maximum(best[idx], row[idx])
    candidates = np.flatnonzero(np.isfinite(best))
    subset = vectors[candidates]
    final = explicit_scores(best[candidates], subset @ mod, subset @ inc, subset @ exc)
    reranked = order([ids[i] for i in candidates], final)
    selected = set(reranked)
    tail = [i for i in order(ids, scores[-1]) if i not in selected]
    return reranked + tail, len(reranked)
