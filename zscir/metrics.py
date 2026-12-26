"""Retrieval metrics and paired bootstrap. Only call after predictions are locked."""

from __future__ import annotations

import numpy as np


def metrics(dataset: str, ranking: list[str], label: dict) -> dict[str, float]:
    """One query, scores in [0,1]. Supply the full reference-free permutation.

    CIRCO's auxiliary R@1 counts any valid target for internal diagnostics.
    The main CIRCO table uses only mAP, as specified in the protocol.
    """
    if not isinstance(label, dict) or not label.get("targets"):
        raise ValueError(
            "Cannot compute local metrics on unlabeled split (e.g. CIRR test1); export predictions for official server evaluation."
        )
    targets = set(label["targets"])
    if not targets or not ranking:
        raise ValueError("Empty target set or ranking")
    if len(set(ranking)) != len(ranking):
        raise ValueError("Duplicate image in ranking")
    result = {"R@1": float(ranking[0] in targets)}
    if dataset == "circo":
        # miccunifi/CIRCO, src/evaluation.py: precision at hits, capped denominator.
        hits = np.array([item in targets for item in ranking[:50]])
        precision_at_hits = hits * hits.cumsum() / np.arange(1, len(hits) + 1)
        for k in (5, 10, 25, 50):
            result[f"mAP@{k}"] = float(precision_at_hits[:k].sum()) / min(len(targets), k)
        return result

    cutoffs = {"cirr": (5, 10, 50), "fashioniq": (10, 50), "genecis": (2, 3)}
    if dataset not in cutoffs:
        raise ValueError(f"Unknown dataset: {dataset}")
    for k in cutoffs[dataset]:
        result[f"R@{k}"] = float(not targets.isdisjoint(ranking[:k]))
    if dataset == "cirr":
        members = set(label["members"])
        if not targets <= members:
            raise ValueError("CIRR target missing from official group")
        # Filtering *after* cutting the full ranking to 50 is incorrect.
        group = [item for item in ranking if item in members]
        for k in (1, 2, 3):
            result[f"subset@{k}"] = float(not targets.isdisjoint(group[:k]))
    return result


def cluster_draws(values, refs, seed=17, bootstrap=10_000) -> np.ndarray:
    """Paired draws of query means, resampling entire reference clusters.

    Each column is a metric or a within-query difference. The same reference
    counts weight every column. Group sums and sizes preserve unequal numbers
    of queries per reference. Draw in blocks to bound memory on notebook CPUs.
    """
    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim == 1:
        matrix = matrix[:, None]
    if matrix.ndim != 2 or len(matrix) != len(refs) or not len(refs):
        raise ValueError("Need a nonempty query matrix aligned with references")
    if not np.isfinite(matrix).all() or bootstrap < 1:
        raise ValueError("Invalid values or bootstrap count")
    _, inverse = np.unique(refs, return_inverse=True)
    inverse = inverse.ravel()
    sizes = np.bincount(inverse)
    groups = len(sizes)
    sums = np.zeros((groups, matrix.shape[1]))
    np.add.at(sums, inverse, matrix)
    rng = np.random.default_rng(seed)
    draws = np.empty((bootstrap, matrix.shape[1]))
    for start in range(0, bootstrap, 128):
        count = min(128, bootstrap - start)
        sample = rng.integers(groups, size=(count, groups))
        sample += groups * np.arange(count)[:, None]
        freq = np.bincount(sample.ravel(), minlength=sample.size).reshape(sample.shape)
        # Avoid nested BLAS thread pools when comparing many methods on a T4 host.
        totals = np.einsum("ij,jk->ik", freq.astype(float), sums)
        draws[start : start + count] = totals / (freq @ sizes)[:, None]
    return draws


def cluster_ci(values, refs, seed=17, bootstrap=10_000):
    """Percentile interval for one series, undefined on an empty subgroup."""
    if not len(values) and not len(refs):
        return None, None
    draws = cluster_draws(values, refs, seed, bootstrap)
    if draws.shape[1] != 1:
        raise ValueError("cluster_ci expects a single vector of paired differences")
    low, high = np.quantile(draws[:, 0], [0.025, 0.975])
    return float(low), float(high)
