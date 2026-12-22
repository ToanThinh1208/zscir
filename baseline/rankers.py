"""Shared evidence rankers. Verification and CLIP evidence are lazy callbacks."""

import math
import random

import numpy as np

from zscir import path, selector

METHODS = {
    "B0",
    "B1",
    "B2",
    "B3",
    "B4",
    "P",
    "P-G",
    "P-L",
    "P-W",
    "P-stop",
    "P-gate",
    "P-random",
    "P-noFB",
    "P-noV",
    "P-out",
    "P-all",
    "P-count",
    "Fixed",
    "Grid",
    "RRF",
}


def _rrf(ids, a, b):
    scores = dict.fromkeys(ids, 0.0)
    for endpoint in (a, b):
        for i, name in enumerate(path.order(ids, endpoint), start=1):
            scores[name] += 1 / (60 + i)
    return path.order(ids, [scores[name] for name in ids])


def _candidates(method, ids, a, b, A, F, intervals, probabilities, beta, gamma, seed):
    """Return the entries to verify, in priority order, and any selector fallback."""
    if method == "B2":
        return [], ""
    if method == "P-out":
        pool = set(path.order(ids, a)[:10]) | set(path.order(ids, b)[:10])
        intervals = [{"id": name, "width": 0.0} for name in sorted(pool - {A, F})]
    elif method == "Grid":
        intervals = path.grid_intermediates(ids, a, b)
    elif intervals is None:
        intervals = path.intermediates(ids, a, b)

    if len(intervals) <= 1:
        return intervals, ""
    if method == "B3":
        return [random.Random(seed).choice(intervals)], ""
    if method == "B4":
        return [selector.widest(intervals)], ""

    evidence = probabilities([A] + [row["id"] for row in intervals])
    scored = selector.score_intervals(intervals, A, evidence, beta=beta, gamma=gamma, method=method)
    if scored[0]["U"] is None:
        # No path width is defined for the outside pool. Fall back to A vs F.
        if method == "P-out":
            return [], "empty_D"
        ordered = sorted(intervals, key=lambda r: (-r["width"], r["id"]))
        fallback = "empty_D"
    else:
        ordered = selector.preference(scored, method)
        fallback = ""
    return (ordered if method == "P-all" else ordered[:1]), fallback


def rank(
    method,
    ids,
    a,
    b,
    probabilities,
    verify,
    *,
    beta=1.0,
    gamma=0.05,
    seed=17,
    threshold=None,
    skip=False,
    intervals=None,
    error=None,
):
    """Run one method on one reference-free gallery, without target labels.

    probabilities(names) supplies relative attribute evidence, or {} for D empty.
    verify(name) supplies the fixed-condition verdict map, or None for failure.
    Returned counters represent calls inherent to this method even in replay.
    B0 and gated requests may supply b=None. P-noFB supplies its own b and path.
    """
    if method not in METHODS:
        raise ValueError(f"Unknown ranker {method}")
    if error not in (None, "", "initial", "empty", "rewrite"):
        raise ValueError(f"Unknown generation fallback {error}")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate gallery IDs")
    a = path.vector(ids, a)
    verdicts = {}
    generation_calls, generation_images = 1, 1
    chosen = None
    warnings = []

    def finish(ranking, weight, reason):
        return {
            "ranking": ranking,
            "top": ranking[0],
            "M": chosen,
            "lambda": weight,
            "reason": ",".join(warnings + [reason]),
            "verified": list(verdicts),
            "calls": generation_calls + len(verdicts),
            "images": generation_images + 2 * len(verdicts),
        }

    def initial(reason):
        return finish(path.order(ids, a), 0.0, reason)

    if error in ("initial", "empty"):
        return initial(error)
    if method == "B0":
        return initial("initial_only")
    if method == "P-gate" and threshold is not None and len(a) >= 2:
        if not math.isfinite(threshold):
            raise ValueError("P-gate requires a finite dev threshold")
        top = np.partition(a, -2)[-2:]
        skip = top[1] - top[0] > threshold
    if method in ("P-gate", "P-random") and skip:
        return initial("skip")

    generation_calls += 1
    generation_images += 1 if method == "P-noFB" else 1 + min(len(ids), 3)
    if error == "rewrite":
        return initial(error)
    b = path.vector(ids, b)
    if method == "B1":
        return finish(path.order(ids, b), 1.0, "rewrite_only")
    if method == "Fixed":
        return finish(path.order(ids, path.interpolate(a, b, 0.5)), 0.5, "fixed")
    if method == "RRF":
        return finish(_rrf(ids, a, b), None, "rrf")

    A, F = path.winner(ids, a), path.winner(ids, b)
    if A == F:
        if method == "P-noV":
            return finish(path.order(ids, b), 1.0, "no_verification")
        return initial("same_endpoints")

    def check(image, role):
        if image not in verdicts:
            verdicts[image] = verify(image)
            if not selector.valid_verdict(verdicts[image], verdicts.get(A)):
                warnings.append(f"invalid_{role}")
        return verdicts[image]

    # Deliberately defer U and the envelope until an intermediate could matter.
    if method in ("P-stop", "P-gate", "P-random"):
        base = check(A, "A")
        if not selector.valid_verdict(base) or selector.all_pass(base):
            return initial("stop_A")
        final = check(F, "F")
        if selector.valid_verdict(final, base) and selector.all_pass(final):
            return finish(path.order(ids, b), 1.0, "stop_F")

    entries, fallback = _candidates(
        method, ids, a, b, A, F, intervals, probabilities, beta, gamma, seed
    )
    if fallback:
        warnings.append(fallback)
    middle = {row["id"]: row for row in entries}
    chosen = next(iter(middle), None)

    if method == "P-noV":
        winner = chosen if chosen is not None else F
    else:
        check(A, "A")
        check(F, "F")
        for name in middle:
            check(name, "M")
        winner = selector.accept(A, F, middle, verdicts, count_only=method == "P-count")
    if winner == A:
        return initial("retain_A")
    if winner == F:
        return finish(path.order(ids, b), 1.0, "use_F")
    if method == "P-out":
        rest = [i for i in path.order(ids, a) if i != winner]
        return finish([winner, *rest], None, "promote_outside")
    # P-all may have accepted a lower-U image with more verified conditions.
    chosen = winner
    interval = middle[winner]
    weight = (interval["left"] + interval["right"]) / 2
    ranking = path.order(ids, path.interpolate(a, b, weight))
    if ranking[0] != winner:
        raise ValueError(f"Bad midpoint for {winner} at lambda={weight}")
    return finish(ranking, weight, "use_M")


def selector_selftest():
    """Mandatory pre-pilot test for both outcomes of the proposal's example."""
    ids = ["A", "M1", "M2", "F"]
    a, b = [0.35, 0.33, 0.27, 0.20], [0.20, 0.28, 0.32, 0.35]
    p = {
        "A": [0.95, 0.91, 0.12],
        "M1": [0.35, 0.62, 0.90],
        "M2": [0.89, 0.88, 0.85],
        "F": [0.21, 0.83, 0.96],
    }
    labels = {
        "A": {"hat": "pass", "shirt": "pass", "bag": "fail"},
        "M1": {"hat": "fail", "shirt": "pass", "bag": "pass"},
        "M2": {"hat": "pass", "shirt": "pass", "bag": "pass"},
    }
    labels["F"] = labels["M1"]
    rows = selector.score_intervals(path.intermediates(ids, a, b), "A", p)
    if [round(row["U"], 4) for row in rows] != [-0.0292, 0.1910]:
        raise AssertionError(f"Unexpected utilities: {rows}")

    def run(method):
        return rank(method, ids, a, b, lambda names: {i: p[i] for i in names}, labels.get)

    old, new = run("B4"), run("P")
    if (old["M"], old["top"], new["M"], new["top"]) != ("M1", "A", "M2", "M2"):
        raise AssertionError(f"Unexpected selection: {old} {new}")
    if not math.isclose(new["lambda"], 0.65, abs_tol=1e-12):
        raise AssertionError("Expected M2 at 0.65")
    labels["F"] = labels["M2"]
    if any(run(method)["top"] != "F" for method in ("B4", "P")):
        raise AssertionError("F must win ties after verification")
    return True
