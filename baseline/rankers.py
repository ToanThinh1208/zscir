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
    "P-v4",
    "P-v4-ref",
    "P-v4-rerank",
    "P-v4-clip-tie",
    "P-v4-nodrift",
}

V4_METHODS = {"P-v4", "P-v4-ref", "P-v4-rerank", "P-v4-clip-tie", "P-v4-nodrift"}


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


def _rank_v4(
    method,
    ids,
    a,
    b,
    probabilities,
    verify,
    *,
    gamma=0.05,
    a_ref=None,
    b_ref=None,
    drift_cos=1.0,
    v4_cfg=None,
    intervals=None,
    error=None,
    role_scores=None,
    rerank_grid=None,
):
    cfg = v4_cfg or {}
    pool_k = int(cfg.get("pool_k", 40))
    eta_g = float(cfg.get("eta_g", 0.15))
    eta_l = float(cfg.get("eta_l", 0.20))
    eta_role = float(cfg.get("eta_role", 0.03))
    verify_top = int(cfg.get("verify_top", 3))
    grid_k = int(cfg.get("grid_k", 9))
    vlm_weight = float(cfg.get("vlm_weight", 0.70))
    drift_floor = float(cfg.get("drift_floor", 0.70))
    unclear_penalty = float(cfg.get("unclear_penalty", 0.25))

    a_use = path.vector(ids, a_ref if a_ref is not None else a)
    verdicts = {}
    generation_calls, generation_images = 1, 1
    extra_calls, extra_images = 0, 0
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
            "calls": generation_calls + len(verdicts) + extra_calls,
            "images": generation_images + 2 * len(verdicts) + extra_images,
        }

    if error in ("initial", "empty"):
        return finish(path.order(ids, a_use), 0.0, error)

    generation_calls += 1
    generation_images += 1 + min(len(ids), 3)
    if error == "rewrite":
        return finish(path.order(ids, a_use), 0.0, error)

    b_use = path.vector(ids, b_ref if b_ref is not None else b)
    top2 = np.partition(a_use, -2)[-2:] if len(a_use) > 1 else [0.0, 0.0]
    gap = float(top2[-1] - top2[-2])
    base_scores, lambda_w = selector.adaptive_base_scores(
        a_use,
        b_use,
        drift_cos=drift_cos,
        gap=gap,
        drift_floor=drift_floor,
        use_drift_guard=(method != "P-v4-nodrift"),
    )
    base_order = path.order(ids, base_scores)
    if method == "P-v4-ref":
        return finish(base_order, lambda_w, "v4_ref_only")

    A, F = path.winner(ids, a_use), path.winner(ids, b_use)
    entries = path.candidate_union(ids, a_use, b_use, k=pool_k, intervals=intervals)
    base_map = {name: float(score) for name, score in zip(ids, base_scores)}
    evidence = probabilities([A] + [r["id"] for r in entries])
    role_map = role_scores([r["id"] for r in entries]) if role_scores is not None else None
    reranked = selector.score_pool(
        entries,
        A,
        evidence,
        base_map,
        eta_g=eta_g,
        eta_l=eta_l,
        gamma=gamma,
        use_attr=True,
        role_scores=role_map,
        eta_role=eta_role,
    )
    if not evidence or A not in evidence or len(evidence[A]) == 0:
        warnings.append("empty_D")
    pool_order = [r["id"] for r in reranked]
    pool_set = set(pool_order)
    full_reranked = pool_order + [i for i in base_order if i not in pool_set]
    chosen = next((i for i in pool_order if i not in (A, F)), pool_order[0] if pool_order else None)
    if method == "P-v4-rerank":
        return finish(full_reranked, lambda_w, "v4_rerank_only")

    rerank_map = dict(base_map)
    for row in reranked:
        rerank_map[row["id"]] = float(row["S_rerank"])

    if method in ("P-v4", "P-v4-nodrift") and rerank_grid is not None and grid_k >= 2 and len(pool_order) >= 2:
        grid_targets = list(pool_order[: min(grid_k, len(pool_order))])
        if A not in grid_targets and A in pool_set:
            grid_targets[-1] = A
        grid_result = rerank_grid(grid_targets)
        extra_calls += 1
        extra_images += 2
        if grid_result is not None:
            fused_grid, reason = selector.fuse_grid_rerank(
                grid_targets, grid_result[0], grid_result[1], rerank_map, vlm_weight=vlm_weight
            )
            fused_set = set(fused_grid)
            final_ranking = fused_grid + [i for i in full_reranked if i not in fused_set]
            winner = final_ranking[0]
            if winner != A:
                chosen = winner
            return finish(final_ranking, lambda_w, reason)
        warnings.append("grid_parse_skip")
        return finish(full_reranked, lambda_w, "v4_rerank_retained")

    # Select up to verify_top unique high-priority candidates for VLM verification.
    verify_targets = []
    for cand in [A, *pool_order[:verify_top], F]:
        if cand not in verify_targets:
            verify_targets.append(cand)
        if len(verify_targets) >= max(1, verify_top):
            break

    def check(image, role):
        if image not in verdicts:
            verdicts[image] = verify(image)
            if not selector.valid_verdict(verdicts[image], verdicts.get(A)):
                warnings.append(f"invalid_{role}")
        return verdicts[image]

    for idx, cand in enumerate(verify_targets):
        role = "A" if cand == A else ("F" if cand == F else f"M{idx}")
        check(cand, role)

    tie_scores = base_map if method == "P-v4-clip-tie" else rerank_map
    winner, reason = selector.accept_v4(
        A,
        verify_targets,
        verdicts,
        tie_scores,
        unclear_penalty=unclear_penalty,
    )
    if winner != A:
        chosen = winner
    final_ranking = [winner] + [i for i in full_reranked if i != winner]
    return finish(final_ranking, lambda_w, reason)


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
    a_ref=None,
    b_ref=None,
    drift_cos=1.0,
    v4_cfg=None,
    role_scores=None,
    rerank_grid=None,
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
    if method in V4_METHODS:
        return _rank_v4(
            method,
            ids,
            a,
            b,
            probabilities,
            verify,
            gamma=gamma,
            a_ref=a_ref,
            b_ref=b_ref,
            drift_cos=drift_cos,
            v4_cfg=v4_cfg,
            intervals=intervals,
            error=error,
            role_scores=role_scores,
            rerank_grid=rerank_grid,
        )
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
