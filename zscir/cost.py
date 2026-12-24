"""Direct measurements. Only the frozen models and gallery survive across queries."""

from __future__ import annotations

import random
import sys
import time
from collections import defaultdict
from statistics import fmean
from time import perf_counter

import numpy as np

from . import data, demo, parallel
from .common import digest, file_hash, lines, read, save, save_lines, seal, table, valid


def select_live_queries(queries: list[dict], limit: int | None, seed: int) -> list[dict]:
    """Deterministically sample a group-stratified subset for live GPU timing."""
    if limit is None or limit <= 0 or limit >= len(queries):
        return list(queries)
    groups = sorted({q["group"] for q in queries})
    q_count, rem = divmod(limit, len(groups))
    quotas = {g: q_count + (1 if idx < rem else 0) for idx, g in enumerate(groups)}
    return data.sample_smoke_queries(queries, quotas, seed, limit=limit)


def _clear_cuda_cache() -> None:
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].cuda.empty_cache()
        except Exception:
            pass


def _run_live_block(ctx, block, batch, order, repeat, gpu, key, skips):
    import torch

    n = len(order) * len(batch)
    if valid(block, "block_done.json", files=["times.jsonl"], key=key, n=n):
        return
    records = []
    for m in order:
        seed = ctx.cfg["seed"] + (repeat % ctx.cfg["random_seeds"] if m in ("P-random", "B3") else 0)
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
    _clear_cuda_cache()
    print(f"Live {block.name} · {n}", flush=True)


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

    from .proposal_pipeline import SessionTimeLimit

    cfg, folder = ctx.cfg, ctx.root / "live"
    opts = cfg["experiments"]["live"]
    gpu = torch.cuda.get_device_name(0)
    measured_queries = select_live_queries(ctx.data.queries, ctx.live_max_queries, cfg["seed"])
    measured_ids = [q["id"] for q in measured_queries]
    is_subset = len(measured_ids) < len(ctx.data.queries)
    base_key = [cfg, gpu, file_hash(ctx.root / "replay/predictions_lock.json")]
    key = digest(base_key + [measured_ids] if is_subset else base_key)
    first = [m for m in opts["first"] if m in cfg["methods"]]
    later = [m for m in cfg["methods"] if m not in first]
    if ctx.core_only:
        later = []
    # A later core-only invocation must not erase a completed full measurement.
    if ctx.core_only and valid(folder, "done.json", key=key):
        if any(r["method"] not in first for r in lines(folder / "times.jsonl")):
            return
    size = cfg["shard_size"]
    all_blocks = []
    for stage, methods in enumerate([first, later]):
        if not methods:
            continue
        for repeat in range(opts["repeats"]):
            rng = random.Random(cfg["seed"] + repeat)
            for i in range(0, len(measured_queries), size):
                batch = measured_queries[i : i + size]
                order = methods.copy()
                rng.shuffle(order)
                name = f"{stage}-{repeat}-{i:05d}"
                all_blocks.append(
                    dict(
                        name=name,
                        stage=stage,
                        repeat=repeat,
                        order=order,
                        batch=batch,
                        query_ids=[q["id"] for q in batch],
                        n=len(order) * len(batch),
                    )
                )
    pending = [
        b
        for b in all_blocks
        if not valid(folder / b["name"], "block_done.json", files=["times.jsonl"], key=key, n=b["n"])
    ]
    warm = list(_warmups(ctx, opts["warmup"])) if pending else []
    if pending and len(warm) != opts["warmup"]:
        raise ValueError("Insufficient warmups")
    gpus = (
        [0]
        if cfg["mode"] == "demo" or isinstance(ctx.model, demo.DemoModels)
        else parallel.gpu_indices()
    )
    if pending and len(gpus) > 1:
        folder.mkdir(parents=True, exist_ok=True)
        spec_path = folder / "live_spec.json"
        save(
            spec_path,
            dict(
                key=key,
                gpu=gpu,
                warmup_queries=warm,
                skips={str(k): sorted(v) for k, v in skips.items()},
                blocks={
                    b["name"]: {
                        "stage": b["stage"],
                        "repeat": b["repeat"],
                        "order": b["order"],
                        "query_ids": b["query_ids"],
                    }
                    for b in pending
                },
            ),
        )
        ctx.model = None
        timed_out = parallel.run_workers(
            "live",
            ctx.root,
            ctx.source,
            [b["name"] for b in pending],
            gpus,
            deadline=ctx.deadline,
            extra_args=["--spec-file", str(spec_path)],
        )
        if timed_out:
            raise SessionTimeLimit("Reached session time limit during measure_live")
        spec_path.unlink(missing_ok=True)
        load_file = folder / "load_0.json"
        load_seconds = read(load_file) if load_file.exists() else {}
    else:
        if pending:
            ctx.model.load()
            for q in warm:
                ctx.session(q).run("P", cfg["seed"], live=True)
            for b in pending:
                if ctx.deadline is not None and time.time() >= ctx.deadline:
                    raise SessionTimeLimit(f"Reached session time limit before live:{b['name']}")
                _run_live_block(ctx, folder / b["name"], b["batch"], b["order"], b["repeat"], gpu, key, skips)
        load_seconds = getattr(ctx.model, "load_seconds", {})
    rows = [r for b in all_blocks for r in lines(folder / b["name"] / "times.jsonl")]
    columns = sorted(set().union(*(row.keys() for row in rows)))
    table(folder / "latency.csv", rows, columns)
    table(folder / "failures.csv", [r for r in rows if r["error"]], columns)
    save_lines(folder / "times.jsonl", rows)
    setup = read(ctx.root / "index/index.json")["seconds"]
    res = dict(
        gpu=gpu,
        gpus=len(gpus),
        load=load_seconds,
        index_seconds=setup,
        warmup=len(warm),
        warmup_kind="synthetic edits on disjoint gallery references",
        warmup_references=[q["reference"] for q in warm],
        gpu_hours=(setup + sum(load_seconds.values()) + sum(r["seconds"] for r in rows)) / 3600,
    )
    if is_subset:
        res["live_queries"] = measured_ids
    save(folder / "resources.json", res)
    seal(folder, "done.json", ["times.jsonl", "latency.csv", "failures.csv", "resources.json"], key=key)


def summary(root, cfg, rows):
    folder = root / "live"
    live, logical = defaultdict(list), defaultdict(list)
    for row in rows:
        logical[row["method"]].append(row)
    measured_ids = None
    if (folder / "done.json").exists():
        res = read(folder / "resources.json")
        gpu = res["gpu"]
        measured_ids = res.get("live_queries")
        base_key = [cfg, gpu, file_hash(root / "replay/predictions_lock.json")]
        key = digest(base_key + [measured_ids] if measured_ids is not None else base_key)
        if not valid(folder, "done.json", key=key):
            raise ValueError("Invalid live timing lock")
        for row in lines(folder / "times.jsonl"):
            live[row["method"]].append(row)
    measured_set = set(measured_ids) if measured_ids is not None else None
    result = []
    for method, group in logical.items():
        actual = live[method]
        ids = {r["id"] for r in group}
        expected_ids = measured_set if measured_set is not None else ids
        times = [r["seconds"] for r in actual]
        repeats = cfg["experiments"]["live"]["repeats"]
        complete = (
            len(actual) == len(expected_ids) * repeats
            and {(r["id"], r["repeat"]) for r in actual}
            == {(i, j) for i in expected_ids for j in range(repeats)}
            and len({r["gpu"] for r in actual}) == 1
            and not any("OutOfMemoryError" in str(r["failures"]) for r in actual)
        )
        mean = fmean(times) if times else None
        result.append(
            dict(
                method=method,
                n=len(expected_ids) if times else len(ids),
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

        refs = {
            r["id"]: r["reference"]
            for r in rows
            if r["method"] == "P" and (measured_set is None or r["id"] in measured_set)
        }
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
