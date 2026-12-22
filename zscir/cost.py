"""Direct measurements. Only the frozen models and gallery survive across queries."""

from __future__ import annotations

import random
from collections import defaultdict
from statistics import fmean
from time import perf_counter

import numpy as np

from .common import digest, file_hash, lines, read, save, save_lines, seal, table, valid


def _warmups(ctx, count):
    # Reserve gallery photos that are never references in a measured query.
    refs = {q["reference"] for q in ctx.data.queries}
    spare = sorted(set(ctx.data.gallery) - refs)
    if len(spare) < count:
        raise ValueError("Not enough disjoint warmup references")
    for q, ref in zip(ctx.data.queries[:count], spare):
        # Keep the pool ID for GeneCIS. No measured instruction or label is used.
        yield dict(q, reference=ref, instruction="Find a similar scene with one more person in blue.")


def measure(ctx, skips):
    import torch

    cfg, folder = ctx.cfg, ctx.root / "live"
    opts = cfg["experiments"]["live"]
    ctx.model.load()
    gpu = torch.cuda.get_device_name(0)
    key = digest([cfg, gpu, file_hash(ctx.root / "replay/predictions_lock.json")])
    warm = list(_warmups(ctx, opts["warmup"]))
    if len(warm) != opts["warmup"]:
        raise ValueError("Insufficient warmups")
    for q in warm:
        ctx.session(q).run("P", cfg["seed"], live=True)
    first = [m for m in opts["first"] if m in cfg["methods"]]
    later = [m for m in cfg["methods"] if m not in first]
    if ctx.core_only:
        later = []
    rows = []
    size = cfg["shard_size"]
    queries = ctx.data.queries
    for stage, methods in enumerate([first, later]):
        if not methods:
            continue
        for repeat in range(opts["repeats"]):
            rng = random.Random(cfg["seed"] + repeat)
            for i in range(0, len(queries), size):
                batch = queries[i : i + size]
                block = folder / f"{stage}-{repeat}-{i:05d}"
                order = methods.copy()
                rng.shuffle(order)
                n = len(order) * len(batch)
                if valid(block, "block_done.json", files=["times.jsonl"], key=key, n=n):
                    rows.extend(lines(block / "times.jsonl"))
                    continue
                records = []
                for m in order:
                    seed = cfg["seed"] + (
                        repeat % cfg["random_seeds"] if m in ("P-random", "B3") else 0
                    )
                    for q in batch:
                        ctx.model.reset_stats()
                        torch.cuda.reset_peak_memory_stats(0)
                        torch.cuda.synchronize(0)
                        start = perf_counter()
                        try:
                            session = ctx.session(q)
                            r = session.run(m, seed, q["id"] in skips.get(seed, ()), live=True)
                            torch.cuda.synchronize(0)
                        except RuntimeError as exc:
                            save(
                                block / "failure.json",
                                dict(id=q["id"], method=m, error=type(exc).__name__),
                            )
                            raise
                        seconds = perf_counter() - start
                        records.append(
                            dict(
                                id=q["id"],
                                method=m,
                                seed=seed,
                                repeat=repeat,
                                gpu=gpu,
                                seconds=seconds,
                                top=r["top"],
                                error=r["error"],
                                reason=r["reason"],
                                vram_mb=torch.cuda.max_memory_allocated(0) / 2**20,
                                failures=session.errors,
                                **ctx.model.stats,
                                **session.stats,
                            )
                        )
                save_lines(block / "times.jsonl", records)
                seal(block, "block_done.json", ["times.jsonl"], n=n, key=key)
                rows.extend(records)
                print(f"Live {block.name} · {n}", flush=True)
    # A later core-only invocation must not erase a completed full measurement.
    if ctx.core_only and valid(folder, "done.json", key=key):
        if any(r["method"] not in first for r in lines(folder / "times.jsonl")):
            return
    columns = sorted(set().union(*(row.keys() for row in rows)))
    table(folder / "latency.csv", rows, columns)
    table(folder / "failures.csv", [r for r in rows if r["error"]], columns)
    save_lines(folder / "times.jsonl", rows)
    setup = read(ctx.root / "index/index.json")["seconds"]
    save(
        folder / "resources.json",
        dict(
            gpu=gpu,
            gpus=1,
            load=ctx.model.load_seconds,
            index_seconds=setup,
            warmup=len(warm),
            warmup_kind="synthetic edits on disjoint gallery references",
            warmup_references=[q["reference"] for q in warm],
            gpu_hours=(setup + sum(ctx.model.load_seconds.values()) + sum(r["seconds"] for r in rows))
            / 3600,
        ),
    )
    seal(folder, "done.json", ["times.jsonl", "latency.csv", "failures.csv", "resources.json"], key=key)


def summary(root, cfg, rows):
    folder = root / "live"
    live, logical = defaultdict(list), defaultdict(list)
    for row in rows:
        logical[row["method"]].append(row)
    if (folder / "done.json").exists():
        gpu = read(folder / "resources.json")["gpu"]
        key = digest([cfg, gpu, file_hash(root / "replay/predictions_lock.json")])
        if not valid(folder, "done.json", key=key):
            raise ValueError("Invalid live timing lock")
        for row in lines(folder / "times.jsonl"):
            live[row["method"]].append(row)
    result = []
    for method, group in logical.items():
        actual = live[method]
        ids = {r["id"] for r in group}
        times = [r["seconds"] for r in actual]
        repeats = cfg["experiments"]["live"]["repeats"]
        complete = (
            len(actual) == len(ids) * repeats
            and {(r["id"], r["repeat"]) for r in actual}
            == {(i, j) for i in ids for j in range(repeats)}
            and len({r["gpu"] for r in actual}) == 1
            and not any("OutOfMemoryError" in str(r["failures"]) for r in actual)
        )
        mean = fmean(times) if times else None
        result.append(
            dict(
                method=method,
                n=len(ids),
                repeats=repeats if times else 0,
                gpu=actual[0]["gpu"] if times else None,
                source="live" if times else "logical",
                complete=complete,
                seconds=mean,
                p50=float(np.median(times)) if times else None,
                p95=float(np.percentile(times, 95)) if times else None,
                vram_mb=max((r["vram_mb"] for r in actual), default=None),
                mean_calls=fmean(r["calls"] for r in (actual or group)),
                images=fmean(r["images"] for r in (actual or group)),
                gpu_hours_1k=mean / 3.6 if mean else None,
                qps=1 / mean if mean else None,
                failures=sum(bool(r["error"]) for r in actual) if actual else None,
                **{
                    k: fmean(r[k] for r in actual) if actual else None
                    for k in (
                        "tokens_in",
                        "tokens_out",
                        "image_tokens",
                        "text_tokens_in",
                        "clip_batches",
                        "batches",
                    )
                },
            )
        )
    if live.get("P") and live.get("P-all"):
        from .metrics import cluster_ci

        refs = {r["id"]: r["reference"] for r in rows if r["method"] == "P"}
        methods = {r["method"]: r for r in result}
        if all(methods[m]["complete"] for m in ("P", "P-all")):
            paired = defaultdict(float)
            for m, sign in (("P", 1), ("P-all", -1)):
                for r in live[m]:
                    paired[r["id"]] += sign * r["seconds"] / methods[m]["repeats"]
            low, high = cluster_ci(
                [paired[q] for q in refs], list(refs.values()), cfg["seed"], cfg["bootstrap"]
            )
            save(
                folder / "paired_seconds.json",
                dict(
                    contrast="P - P-all",
                    delta=fmean(paired.values()),
                    ci_low=low,
                    ci_high=high,
                    n=len(refs),
                ),
            )
    return result
