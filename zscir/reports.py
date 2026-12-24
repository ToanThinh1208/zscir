"""CPU reporting on locked predictions, human ratings and optional live measurements."""

from __future__ import annotations

import random
from collections import defaultdict
from statistics import fmean

import numpy as np

from .common import atomic, save, table
from .metrics import cluster_draws

_METRICS = {
    "cirr": ("R@1", "R@5", "R@10", "R@50", "subset@1", "subset@2", "subset@3"),
    "circo": ("mAP@5", "mAP@10", "mAP@25", "mAP@50"),
    "fashioniq": ("R@10", "R@50"),
    "genecis": ("R@1", "R@2", "R@3"),
}


def _paired(cfg, rows, candidates):
    """Reduce repeated seeds before pairing, never treat seeds as independent queries."""
    evidence = {q["id"]: q for q in candidates}
    if not evidence or len(evidence) != len(candidates):
        raise ValueError("Missing or duplicated candidate IDs")
    runs = defaultdict(lambda: defaultdict(list))
    identity = {}
    for r in rows:
        q = r["id"]
        key = tuple(r.get(k) for k in ("dataset", "split", "protocol", "reference", "group"))
        if identity.setdefault(q, key) != key:
            raise ValueError(f"Unpaired query {q}")
        runs[r["method"]][q].append(r)
    if not {"P", "B4"} <= runs.keys():
        raise ValueError("P and B4 on the same queries are required")
    data = {}
    for method, queries in runs.items():
        if queries.keys() != evidence.keys():
            raise ValueError(f"Incomplete paired sample for {method}")
        data[method] = {}
        nseed = cfg.get("random_seeds", 10) if method in ("B3", "P-random") else 1
        for q, records in queries.items():
            if len(records) != nseed or len({r.get("seed") for r in records}) != nseed:
                raise ValueError(f"Incorrect seed coverage for {method} on {q}")
            out = records[0]
            if nseed > 1:
                # No representative seed may stand in for a random policy's decision.
                out = dict(
                    out,
                    top=None,
                    M=None,
                    error=any(r["error"] for r in records),
                    metrics={k: fmean(r["metrics"][k] for r in records) for k in out["metrics"]},
                )
                for k in ("calls", "images", "M_hit", "skip"):
                    out[k] = fmean(r.get(k) or 0 for r in records)
            data[method][q] = out
    return evidence, data


def _groups(cfg, data):
    buckets = defaultdict(list)
    for q, r in sorted(data["P"].items()):
        group = r["group"] if cfg["dataset"] in ("genecis", "fashioniq") else "all"
        buckets[group].append(q)
    return dict(sorted(buckets.items()))


def _primary_metric(cfg):
    return _METRICS[cfg["dataset"]][0]


def _means(cfg, data, groups, timings):
    """Primary metric and method minus P, with stratified FashionIQ/GeneCIS macro rows."""
    names = _METRICS[cfg["dataset"]]
    methods = list(data)
    p = methods.index("P")
    out, per_group, samples = [], [], []
    rng = np.random.default_rng(cfg["seed"])
    for group, ids in groups.items():
        scores = np.array([[[data[m][q]["metrics"][k] for k in names] for m in methods] for q in ids])
        diff = scores[:, :, 0] - scores[:, p : p + 1, 0]
        refs = [data["P"][q]["reference"] for q in ids]
        samples.append(cluster_draws(diff, refs, rng, cfg["bootstrap"]))
        per_group.append((group, ids, scores.mean(axis=0)))
    if (cfg["dataset"] == "fashioniq" and len(groups) == 3) or (
        cfg["dataset"] == "genecis" and len(groups) == 4
    ):
        # Each category/task has its own gallery. Resample within group, then average
        # the group estimates with equal weights on every draw.
        macro = np.mean([a for _, _, a in per_group], axis=0)
        per_group.append(("macro", list(data["P"]), macro))
        samples.append(np.mean(samples, axis=0))

    for (group, ids, means), draws in zip(per_group, samples):
        low, high = np.quantile(draws, [0.025, 0.975], axis=0)
        for i, m in enumerate(methods):
            records = [data[m][q] for q in ids]
            timing = timings.get(m, {})
            out.append(
                {
                    "dataset": cfg["dataset"],
                    "mode": cfg["mode"],
                    "group": group,
                    "method": m,
                    "version": cfg.get("version"),
                    "n": len(ids),
                    "implementation": "adapted" if m in ("R1", "R2", "R3", "R4") else "local",
                    **dict(zip(names, means[i].tolist())),
                    "metric": names[0],
                    "delta_vs_P": float(means[i, 0] - means[p, 0]),
                    "ci_low": float(low[i]),
                    "ci_high": float(high[i]),
                    "calls": fmean(r["calls"] for r in records),
                    "images": fmean(r["images"] for r in records),
                    "errors": sum(bool(r["error"]) for r in records),
                    "timing_source": timing.get("source"),
                    "timing_n": timing.get("n"),
                    **{k: timing.get(k) for k in ("seconds", "p50", "p95", "vram_mb", "gpu_hours_1k")},
                    "clip": cfg.get("model", {}).get("clip_revision"),
                    "vlm": cfg.get("model", {}).get("vlm_revision")
                    if m not in ("R0-image", "R0-text", "R0-sum", "R1")
                    else None,
                }
            )
    return out


def _hit(record):
    return record["metrics"]["R@1"]


def _primary_score(cfg, record):
    return record["metrics"][_primary_metric(cfg)]


def _comparisons(cfg, data, evidence, groups):
    """Within-query contrasts in R@1 and dataset primary metric. H1 is P minus B4 on full CIRR val only."""
    primary_name = _primary_metric(cfg)
    h1, ablation = [], []
    pairs = [(m, "P") for m in data if m != "P"]
    if "B0" in data and "B1" in data:
        pairs.append(("B0", "B1"))
    for cand, base in (("P-v4", "B4"), ("P-v4", "P"), ("P-v4", "R4")):
        if cand in data and base in data and (cand, base) not in pairs:
            pairs.append((cand, base))
    pairs.append(("P", "B4"))
    for group, ids in groups.items():
        scopes = {"all": ids, "K>=2": [q for q in ids if evidence[q]["K"] >= 2]}
        for scope, qs in scopes.items():
            refs = [data["P"][q]["reference"] for q in qs]
            if qs:
                diff = np.array(
                    [[_hit(data[m][q]) - _hit(data[b][q]) for m, b in pairs] for q in qs], dtype=float
                )
                draws = cluster_draws(diff, refs, cfg["seed"], cfg["bootstrap"])
                low, high = np.quantile(draws, [0.025, 0.975], axis=0)
                if primary_name == "R@1":
                    pdiff, plow, phigh = diff, low, high
                else:
                    pdiff = np.array(
                        [
                            [_primary_score(cfg, data[m][q]) - _primary_score(cfg, data[b][q]) for m, b in pairs]
                            for q in qs
                        ],
                        dtype=float,
                    )
                    pdraws = cluster_draws(pdiff, refs, cfg["seed"], cfg["bootstrap"])
                    plow, phigh = np.quantile(pdraws, [0.025, 0.975], axis=0)
            for i, (m, b) in enumerate(pairs):
                record = {
                    "dataset": cfg["dataset"],
                    "mode": cfg["mode"],
                    "group": group,
                    "scope": scope,
                    "method": m,
                    "baseline": b,
                    "metric": "R@1",
                    "primary_metric": primary_name,
                    "n": len(qs),
                    "n_references": len(set(refs)),
                    "delta": None,
                    "ci_low": None,
                    "ci_high": None,
                    "primary_delta": None,
                    "primary_ci_low": None,
                    "primary_ci_high": None,
                    "fixed": 0,
                    "broken": 0,
                    "M_hit_rate": None,
                }
                if qs:
                    record.update(
                        delta=float(diff[:, i].mean()),
                        ci_low=float(low[i]),
                        ci_high=float(high[i]),
                        primary_delta=float(pdiff[:, i].mean()),
                        primary_ci_low=float(plow[i]),
                        primary_ci_high=float(phigh[i]),
                        fixed=float(diff[:, i].clip(min=0).sum()),
                        broken=float((-diff[:, i]).clip(min=0).sum()),
                        M_hit_rate=fmean(data[m][q].get("M_hit") or 0 for q in qs),
                    )
                if (m, b) == ("P", "B4"):
                    changes = sum(data[m][q]["M"] != data[b][q]["M"] for q in qs)
                    top_changes = sum(data[m][q]["top"] != data[b][q]["top"] for q in qs)
                    k2 = sum(evidence[q]["K"] >= 2 for q in qs)
                    only_m = sum(
                        data[m][q]["target_in_M"] and not data[m][q]["endpoint_hit"] for q in qs
                    )
                    if not (abs(record["fixed"] - record["broken"]) <= top_changes <= changes <= k2):
                        raise ValueError("P and B4 violate the paired improvement bound")
                    record.update(
                        K_ge2=k2,
                        changed_M=changes,
                        changed_top=top_changes,
                        changed_M_rate=changes / len(qs) if qs else None,
                        changed_top_rate=top_changes / len(qs) if qs else None,
                        oracle_M_only=only_m / len(qs) if qs else None,
                    )
                    h1.append(record)
                else:
                    ablation.append(record)

    # Add stratified macro summary row for multi-group datasets (FashionIQ / GeneCIS).
    expected_groups = {"fashioniq": 3, "genecis": 4}.get(cfg["dataset"])
    if expected_groups and len(groups) == expected_groups:
        primary_name = _primary_metric(cfg)
        for target_list in (h1, ablation):
            all_scope_rows = [r for r in target_list if r["scope"] == "all"]
            pair_keys = list(dict.fromkeys((r["method"], r["baseline"]) for r in all_scope_rows))
            for m, b in pair_keys:
                g_rows = [r for r in all_scope_rows if r["method"] == m and r["baseline"] == b]
                if len(g_rows) != expected_groups:
                    continue
                rng = np.random.default_rng(cfg["seed"])
                r1_draws, p_draws = [], []
                for g_ids in groups.values():
                    refs = [data["P"][q]["reference"] for q in g_ids]
                    d_r1 = np.array([_hit(data[m][q]) - _hit(data[b][q]) for q in g_ids], dtype=float)
                    r1_draws.append(cluster_draws(d_r1, refs, rng, cfg["bootstrap"])[:, 0])
                    if primary_name == "R@1":
                        p_draws.append(r1_draws[-1])
                    else:
                        d_p = np.array(
                            [_primary_score(cfg, data[m][q]) - _primary_score(cfg, data[b][q]) for q in g_ids],
                            dtype=float,
                        )
                        p_draws.append(cluster_draws(d_p, refs, rng, cfg["bootstrap"])[:, 0])
                m_r1 = np.mean(r1_draws, axis=0)
                m_p = np.mean(p_draws, axis=0)
                lo, hi = np.quantile(m_r1, [0.025, 0.975])
                plo, phi = np.quantile(m_p, [0.025, 0.975])
                macro_rec = {
                    "dataset": cfg["dataset"],
                    "mode": cfg["mode"],
                    "group": "macro",
                    "scope": "all",
                    "method": m,
                    "baseline": b,
                    "metric": "R@1",
                    "primary_metric": primary_name,
                    "n": sum(r["n"] for r in g_rows),
                    "n_references": sum(r["n_references"] for r in g_rows),
                    "delta": float(fmean(r["delta"] for r in g_rows)),
                    "ci_low": float(lo),
                    "ci_high": float(hi),
                    "primary_delta": float(fmean(r["primary_delta"] for r in g_rows)),
                    "primary_ci_low": float(plo),
                    "primary_ci_high": float(phi),
                    "fixed": float(sum(r["fixed"] for r in g_rows)),
                    "broken": float(sum(r["broken"] for r in g_rows)),
                    "M_hit_rate": float(fmean(r["M_hit_rate"] for r in g_rows)),
                }
                if (m, b) == ("P", "B4"):
                    n_tot = macro_rec["n"]
                    macro_rec.update(
                        K_ge2=sum(r["K_ge2"] for r in g_rows),
                        changed_M=sum(r["changed_M"] for r in g_rows),
                        changed_top=sum(r["changed_top"] for r in g_rows),
                        changed_M_rate=sum(r["changed_M"] for r in g_rows) / n_tot if n_tot else None,
                        changed_top_rate=sum(r["changed_top"] for r in g_rows) / n_tot if n_tot else None,
                        oracle_M_only=float(fmean(r["oracle_M_only"] for r in g_rows)),
                    )
                target_list.append(macro_rec)
    return h1, ablation


def _diagnostics(cfg, data, evidence, groups):
    """Per-group pipeline funnel, error breakdown, selector activation and oracle coverage."""
    primary_name = _primary_metric(cfg)
    has_b0_b1 = "B0" in data and "B1" in data
    buckets = list(groups.items())
    if len(groups) > 1:
        buckets.append(("overall", sorted(data["P"])))
    rows = []
    for group, ids in buckets:
        n = len(ids)
        if not n:
            continue
        err_initial = sum(evidence[q].get("error") == "initial" for q in ids)
        err_empty_c = sum(evidence[q].get("error") == "empty" for q in ids)
        err_empty_d = sum(not evidence[q].get("D") for q in ids)
        err_rewrite = sum(evidence[q].get("error") == "rewrite" for q in ids)
        err_verify = sum(data["P"][q].get("error") == "verify" for q in ids)
        valid_pipeline = sum(
            evidence[q].get("error") not in ("initial", "empty", "rewrite") for q in ids
        )
        a_ne_f = sum(evidence[q].get("A") != evidence[q].get("F") for q in ids)
        k_ge1 = sum(evidence[q].get("K", 0) >= 1 for q in ids)
        k_ge2 = sum(evidence[q].get("K", 0) >= 2 for q in ids)
        k_ge2_d = sum(evidence[q].get("K", 0) >= 2 and bool(evidence[q].get("D")) for q in ids)
        p_diff_m = sum(data["P"][q]["M"] != data["B4"][q]["M"] for q in ids)
        p_diff_top = sum(data["P"][q]["top"] != data["B4"][q]["top"] for q in ids)
        oracle_afm = sum(
            bool(data["P"][q].get("endpoint_hit") or data["P"][q].get("target_in_M")) for q in ids
        )
        oracle_m_only = sum(
            bool(data["P"][q].get("target_in_M") and not data["P"][q].get("endpoint_hit")) for q in ids
        )
        helped = regressed = 0
        if has_b0_b1:
            for q in ids:
                s0 = _primary_score(cfg, data["B0"][q])
                s1 = _primary_score(cfg, data["B1"][q])
                if s1 > s0:
                    helped += 1
                elif s1 < s0:
                    regressed += 1
        rows.append(
            {
                "dataset": cfg["dataset"],
                "mode": cfg["mode"],
                "group": group,
                "primary_metric": primary_name,
                "n_queries": n,
                "err_initial": err_initial,
                "err_initial_rate": err_initial / n,
                "err_empty_C": err_empty_c,
                "err_empty_D": err_empty_d,
                "err_empty_D_rate": err_empty_d / n,
                "err_rewrite": err_rewrite,
                "err_verify": err_verify,
                "valid_pipeline": valid_pipeline,
                "A_ne_F": a_ne_f,
                "K_ge1": k_ge1,
                "K_ge2": k_ge2,
                "K_ge2_and_D_gt0": k_ge2_d,
                "P_diff_B4_M": p_diff_m,
                "P_diff_B4_top": p_diff_top,
                "oracle_A_F_M": oracle_afm,
                "oracle_A_F_M_rate": oracle_afm / n,
                "oracle_M_only": oracle_m_only,
                "rewrite_helped": helped if has_b0_b1 else None,
                "rewrite_regressed": regressed if has_b0_b1 else None,
            }
        )
    return rows


def _vlm_counts(verdicts):
    seen = {}
    for row in verdicts:
        for c, label in (row["labels"] or {}).items():
            key = (row["id"], row["image"], c)
            if seen.setdefault(key, label) != label:
                raise ValueError(f"Inconsistent replay labels for {key}")
    unclear = sum(value == "unclear" for value in seen.values())
    return {
        "n_labels": len(seen),
        "unclear_labels": unclear,
        "unclear_rate": unclear / len(seen) if seen else None,
    }


def pilot_decision(h1, counts, h2):
    """H2 needs human evidence and has its own warning, independent of the H1 gate."""
    if h1["n"] != 120:
        raise ValueError("Pilot decision requires exactly 120 paired queries")
    reasons = []
    if h1["K_ge2"] < 12:
        reasons.append("too_few_intermediates")
    if h1["changed_M"] < 6:
        reasons.append("too_few_M_changes")
    status = "stop" if reasons else "continue"
    if counts["unclear_rate"] is None or counts["unclear_rate"] > 0.30:
        reasons.append("review_VLM")
        if status != "stop":
            status = "review"
    losses = h2.get("count_loss") if h2.get("complete") else None
    return {
        "continue": status == "continue",
        "decision": status,
        "reasons": reasons,
        "n": h1["n"],
        "K_ge2": h1["K_ge2"],
        "changed_M": h1["changed_M"],
        "changed_top": h1["changed_top"],
        **counts,
        "count_loss": losses,
        "h2_status": (
            "pending" if losses is None else "challenge_set_needed" if losses < 10 else "screened"
        ),
    }


def _conclusions(cfg, n, h1, h2, ablation, timings):
    confirm = (
        cfg["dataset"] == "cirr" and cfg["mode"] == "full" and n == 4181 and cfg["bootstrap"] >= 10_000
    )
    result = {"H1": "not_tested", "H2": "not_tested", "H3": "not_tested"}
    if confirm:
        result["H1"] = "supported" if h1["ci_low"] > 0 else "inconclusive"
        result["H2"] = "pending"
        if h2.get("complete") and h2.get("n") == 300:
            result["H2"] = (
                "supported" if h2.get("ci_high") is not None and h2["ci_high"] < 0 else "inconclusive"
            )
    contrast = next((a for a in ablation if a["method"] == "P-all" and a["scope"] == "all"), None)
    if contrast:
        # Reverse both limits since the ablation row uses P-all minus P.
        result.update(
            h3_delta=-contrast["delta"], h3_ci_low=-contrast["ci_high"], h3_ci_high=-contrast["ci_low"]
        )
        p, all_m = timings.get("P", {}), timings.get("P-all", {})
        direct = all(
            t.get("source") == "live"
            and t.get("complete")
            and t["n"] == n
            and t.get("repeats", 0) >= 3
            and t.get("seconds", 0) > 0
            for t in (p, all_m)
        )
        if confirm and direct and p.get("gpu") and p["gpu"] == all_m["gpu"]:
            result["h3_seconds_delta"] = p["seconds"] - all_m["seconds"]
            result["H3"] = (
                "supported"
                if result["h3_seconds_delta"] < 0 and result["h3_ci_low"] > -0.02
                else "inconclusive"
            )
    return result


def _figures(folder, h1, main, simulated):
    from matplotlib.figure import Figure

    folder.mkdir(exist_ok=True, parents=True)
    note = " · Mô phỏng" if simulated else ""
    fig = Figure(figsize=(9, 4.8), layout="constrained")
    ax = fig.subplots()
    keys = ("K_ge2", "changed_M", "changed_top", "fixed", "broken")
    labels = ["K ≥ 2", "Đổi M", "Đổi ảnh đầu", "Sửa đúng", "Làm hỏng"]
    bars = ax.bar(
        labels,
        [sum(r[k] for r in h1 if r["scope"] == "all") for k in keys],
        color=["#264653", "#287d8f", "#327e75", "#45a780", "#cb624d"],
    )
    ax.set_title("P so với B4" + note, loc="left")
    ax.set_ylabel("Số truy vấn")
    ax.bar_label(bars)
    ax.margins(y=0.15)
    fig.savefig(folder / "fig_selection.png", dpi=150)
    fig = Figure(figsize=(9, 5), layout="constrained")
    ax = fig.subplots()
    all_timed = [r for r in main if r["timing_source"] == "live" and r["seconds"]]
    if any(r["group"] == "macro" for r in all_timed):
        timed = [r for r in all_timed if r["group"] == "macro"]
    elif all_timed:
        target_group = all_timed[0]["group"]
        timed = [r for r in all_timed if r["group"] == target_group]
    else:
        timed = []
    for r in timed:
        dominated = any(
            t["group"] == r["group"] and t["seconds"] < r["seconds"] and t[t["metric"]] > r[r["metric"]]
            for t in timed
        )
        x, y = r["seconds"], r[r["metric"]]
        ax.scatter(x, y, color="#98a5ae" if dominated else "#007a70")
        ax.annotate(r["method"], (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    if not timed:
        ax.text(0.5, 0.5, "Chưa có số đo trực tiếp", ha="center", transform=ax.transAxes)
    ax.set(xlabel="Giây / truy vấn", ylabel=main[0]["metric"], title="Chất lượng và chi phí" + note)
    fig.savefig(folder / "fig_quality_cost.png", dpi=150)


def export(root, cfg, rows, candidates, verdicts, h2, cost):
    evidence, data = _paired(cfg, rows, candidates)
    groups = _groups(cfg, data)
    timings = {r["method"]: r for r in cost}
    main = _means(cfg, data, groups, timings)
    h1, ablations = _comparisons(cfg, data, evidence, groups)
    diagnostics = _diagnostics(cfg, data, evidence, groups)
    counts = _vlm_counts(verdicts)
    n = len(evidence)
    summary = _conclusions(cfg, n, h1[0], h2, ablations, timings)
    summary.update(
        n=n,
        primary_metric=_primary_metric(cfg),
        **counts,
        n_ge3=sum(len(e["conditions"]) >= 3 for e in candidates),
        empty_D=sum(not e["D"] for e in candidates),
        human=h2["status"],
        diagnostics=diagnostics[-1] if diagnostics else {},
    )
    report = root / "report"
    dest = report / "tables"
    if cfg["mode"] == "pilot":
        decision = pilot_decision(h1[0], counts, h2)
        decision["projected_gpu_hours"] = {
            name: sum(
                r["seconds"] * size * cfg["experiments"]["live"]["repeats"]
                for r in cost
                if r["method"] in methods
            )
            if all(timings.get(m, {}).get("complete") for m in methods)
            else None
            for name, methods in cfg["experiments"]["full"].items()
            for size in [cfg["experiments"]["expected"].get(name, 8032)]
        }
        save(root / "pilot_decision.json", decision)
        summary["pilot_decision"] = decision
    for name, records in (
        ("main", main),
        ("h1", h1),
        ("ablation", ablations),
        ("cost", cost),
        ("diagnostics", diagnostics),
    ):
        if records:
            table(dest / f"table_{name}.csv", records)
    table(
        dest / "table_author.csv",
        [],
        [
            "method",
            "dataset",
            "split",
            "commit",
            "command",
            "weights",
            "prompt",
            "api",
            "network_seconds",
            "metric",
            "value",
        ],
    )
    table(
        dest / "table_published.csv",
        [],
        ["paper", "source_table", "dataset", "split", "metric", "value"],
    )
    _figures(report / "figures", h1, main, cfg["mode"] == "demo")
    status = {
        "not_tested": "chưa kiểm định",
        "supported": "được ủng hộ",
        "inconclusive": "chưa đủ bằng chứng",
        "pending": "đang chờ phiếu chấm",
    }
    with atomic(report / "summary.md") as f:
        print(f"# ZS-CIR · {cfg['dataset'].upper()} · {cfg['mode']}\n", file=f)
        if cfg["mode"] == "demo":
            print("**Ba ví dụ mô phỏng chỉ dùng để kiểm tra mã.**\n", file=f)
        print(
            f"Đã kiểm tra {n} truy vấn với {len(data)} phương pháp. "
            f"Có {summary['empty_D']} ca D rỗng và {summary['n_ge3']} ca có ít nhất ba điều kiện.\n",
            file=f,
        )
        for name in ("H1", "H2", "H3"):
            print(f"- {name} {status[summary[name]]}", file=f)
        if h2["status"] == "pending":
            print(f"\nCòn thiếu phiếu cho {h2['missing']} truy vấn H2.", file=f)
        print(
            "Các tỷ lệ và khoảng tin cậy trong CSV dùng thang 0–1. "
            "Cột logical chỉ đếm lượt suy luận. Chỉ hàng live có số đo thời gian.\n",
            file=f,
        )
        for r in h1:
            if r["scope"] == "all":
                p_note = ""
                if r.get("primary_metric") and r["primary_metric"] != "R@1":
                    p_note = (
                        f"Δ{r['primary_metric']} P − B4 là {r['primary_delta']:.2%}, "
                        f"CI 95% [{r['primary_ci_low']:.2%}, {r['primary_ci_high']:.2%}]. "
                    )
                print(
                    f"Nhóm {r['group']} có {r['changed_M']} lần đổi M và {r['changed_top']} lần đổi ảnh đầu. "
                    f"{p_note}ΔR@1 P − B4 là {r['delta']:.2%}, CI 95% [{r['ci_low']:.2%}, {r['ci_high']:.2%}].\n",
                    file=f,
                )
        if "pilot_decision" in summary:
            print("Quyết định pilot", summary["pilot_decision"]["decision"], file=f)
        print("R1–R4 là các bản điều chỉnh. Chưa nhập kết quả mã gốc hoặc điểm công bố.", file=f)
    return summary


def posthoc(root, cfg, rows, candidates):
    evidence, data = _paired(cfg, rows, candidates)
    dest = root / "posthoc"
    errors, groups, gates = [], [], []
    primary_name = _primary_metric(cfg)
    for i, p in data["P"].items():
        e = evidence[i]
        p_score = _primary_score(cfg, p)
        p_correct = bool(p_score > 0)
        r1_hit = bool(_hit(p))
        if p_correct if primary_name != "R@1" else r1_hit:
            reason = "correct"
        elif p["error"]:
            reason = "inference_error"
        elif not p["endpoint_hit"] and not p["target_in_M"]:
            reason = "missing_candidate"
        elif not p["endpoint_hit"] and not p["M_hit"]:
            reason = "selection"
        else:
            reason = "verification"
        gate = data.get("P-gate", {}).get(i, {})
        errors.append(
            dict(
                id=i,
                reason=reason,
                primary_metric=primary_name,
                primary_score=p_score,
                primary_correct=p_correct,
                r1_hit=r1_hit,
                missed_by_gate=bool(gate.get("skip") and _hit(p) and not p["A_hit"]),
                group=p["group"],
                K=e["K"],
                D=e["D"],
                conditions=len(e["conditions"]),
            )
        )
    table(dest / "errors.csv", errors)
    for group, ids in _groups(cfg, data).items():
        for name, pred in (
            ("K=0", lambda e: e["K"] == 0),
            ("K=1", lambda e: e["K"] == 1),
            ("K>=2", lambda e: e["K"] >= 2),
            ("D=0", lambda e: e["D"] == 0),
            ("C<3", lambda e: len(e["conditions"]) < 3),
            ("C>=3", lambda e: len(e["conditions"]) >= 3),
            ("no_errors", lambda e: not e["error"] and not e.get("failures")),
        ):
            subset = [i for i in ids if pred(evidence[i])]
            groups.append(
                dict(
                    group=group,
                    scope=name,
                    n=len(subset),
                    primary_metric=primary_name,
                    P_primary=fmean(_primary_score(cfg, data["P"][i]) for i in subset) if subset else None,
                    B4_primary=fmean(_primary_score(cfg, data["B4"][i]) for i in subset) if subset else None,
                    P=fmean(_hit(data["P"][i]) for i in subset) if subset else None,
                    B4=fmean(_hit(data["B4"][i]) for i in subset) if subset else None,
                )
            )
    table(dest / "subgroups.csv", groups)
    if "P-gate" not in data:
        return
    eligible = sorted(i for i, e in evidence.items() if e["error"] not in ("initial", "empty"))
    for quantile, threshold in zip([25, 50, 75], cfg["thresholds"]):
        skipped = {i for i in eligible if evidence[i]["gap"] > threshold}
        for seed in [None, *range(cfg["seed"], cfg["seed"] + cfg["random_seeds"])]:
            chosen = (
                skipped if seed is None else set(random.Random(seed).sample(eligible, len(skipped)))
            )
            for role in ("all", "keep", "add", "remove"):
                ids = [
                    i
                    for i, e in evidence.items()
                    if role == "all" or any(c["role"] == role for c in e["conditions"])
                ]
                delta = [int(data["P"][i]["A_hit"]) - _hit(data["P"][i]) for i in ids if i in chosen]
                gates.append(
                    dict(
                        quantile=quantile,
                        threshold=threshold,
                        role=role,
                        n=len(ids),
                        policy="gate" if seed is None else "random",
                        seed=seed,
                        skips=len(delta),
                        lost=delta.count(-1),
                        avoided=delta.count(1),
                        delta=sum(delta) / len(ids) if ids else None,
                    )
                )
    table(dest / "gate.csv", gates)
