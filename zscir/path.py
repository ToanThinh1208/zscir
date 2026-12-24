"""Exact upper envelope and the grid control. The gallery excludes the reference."""

from collections.abc import Sequence

import numpy as np

MIN_WIDTH = 1e-10


def vector(ids: Sequence[str], scores) -> np.ndarray:
    x = np.asarray(scores, dtype=np.float64)
    if x.shape != (len(ids),) or not x.size or not np.isfinite(x).all():
        raise ValueError("Expected one finite score per gallery ID and a nonempty gallery")
    return x


def order(ids: Sequence[str], scores) -> list[str]:
    """Sort the full gallery by descending score, then increasing string ID."""
    scores = vector(ids, scores)
    names = np.asarray(ids)
    return names[np.lexsort((names, -scores))].tolist()


def _best(ids, scores):
    return min(np.flatnonzero(scores == scores.max()), key=ids.__getitem__)


def winner(ids: Sequence[str], scores) -> str:
    return ids[_best(ids, vector(ids, scores))]


def interpolate(a: np.ndarray, b: np.ndarray, weight: float) -> np.ndarray:
    # Use b directly at 1.0, avoiding roundoff when several b values are tied.
    if weight == 0.0:
        return a
    if weight == 1.0:
        return b
    return a + weight * (b - a)


def intermediates(ids: Sequence[str], a, b) -> list[dict]:
    """Find positive-width intermediate winners in O(n log n) time, O(n) space.

    A line below either endpoint winner at *both* ends cannot beat it in
    the interior. Removing these lines first is useful for large galleries.
    """
    a, b = vector(ids, a), vector(ids, b)
    first, last = _best(ids, a), _best(ids, b)
    if first == last:
        return []

    keep = (a > a[last]) & (b > b[first])
    keep[[first, last]] = True
    idx = np.flatnonzero(keep)
    slopes = b - a
    # The first line for a slope has the highest intercept and smallest tied ID.
    ix = np.lexsort((np.asarray(ids)[idx], -a[idx], slopes[idx]))
    lines = idx[ix]
    lines = lines[np.r_[True, np.diff(slopes[lines]) != 0.0]]

    hull, starts = [], []
    for i in lines:
        while hull:
            j = hull[-1]
            cross = float((a[j] - a[i]) / (slopes[i] - slopes[j]))
            if cross > starts[-1]:
                break
            # The last line is dominated or wins at a single point.
            hull.pop()
            starts.pop()
        starts.append(cross if hull else -np.inf)
        hull.append(i)

    results = []
    for i, start, end in zip(hull, starts, starts[1:] + [np.inf]):
        left, right = max(0.0, start), min(1.0, end)
        if i not in (first, last) and right - left > MIN_WIDTH:
            results.append({"id": ids[i], "left": left, "right": right, "width": right - left})
    return results


def grid_intermediates(ids: Sequence[str], a, b) -> list[dict]:
    """Sample 101 points. W is a frequency, not the distance between extrema."""
    a, b = vector(ids, a), vector(ids, b)
    endpoints = {_best(ids, a), _best(ids, b)}
    wins = {}
    for k in range(101):
        weight = k / 100
        i = _best(ids, interpolate(a, b, weight))
        if i not in endpoints:
            wins.setdefault(i, []).append(weight)
    return [
        {"id": ids[i], "left": values[0], "right": values[-1], "width": len(values) / 101}
        for i, values in wins.items()
    ]


def candidate_union(
    ids: Sequence[str], a, b, *, k: int = 25, intervals: list[dict] | None = None
) -> list[dict]:
    """Unified v4.0 candidate pool: Top-K(a) | Top-K(b) | Envelope(a, b).

    Works even when endpoints agree (A == F) or K < 2, and naturally caps at len(ids).
    """
    a, b = vector(ids, a), vector(ids, b)
    limit = max(1, min(int(k), len(ids)))
    top_a = order(ids, a)[:limit]
    top_b = order(ids, b)[:limit]
    env = intermediates(ids, a, b) if intervals is None else intervals
    widths = {row["id"]: float(row.get("width", 0.0)) for row in env}
    merged = sorted(set(top_a) | set(top_b) | set(widths))
    return [
        {"id": name, "width": widths.get(name, 0.0), "in_envelope": name in widths}
        for name in merged
    ]
