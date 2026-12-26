"""Shared notebook/CLI stages. All evaluation joins happen after replay is sealed."""

from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import platform
import random
import shutil
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from baseline.rankers import selector_selftest

from . import cost, data, demo, human, parallel, reports
from .common import (
    PROJECT,
    atomic,
    digest,
    file_hash,
    lines,
    read,
    save,
    save_lines,
    seal,
    source_versions,
    table,
    valid,
)
from .engine import QuerySession
from .metrics import metrics
from .models import Models

EVIDENCE = ["queries.jsonl", "scores.npz"]
OUTPUTS = ["predictions.jsonl", "candidates.jsonl", "verdicts.jsonl", "rankings.npz"]
LOCK = [
    "manifest.csv",
    "queries.jsonl",
    "labels.jsonl",
    "pools.json",
    "config.json",
    "provenance.json",
    "protocol_lock.json",
]


class SessionTimeLimit(RuntimeError):
    """Raised cleanly when a session approaches its wall-clock deadline."""


@dataclass
class Context:
    root: Path
    cfg: dict
    source: Path | None = None
    live: bool = False
    core_only: bool = False
    data: data.Dataset | None = None
    model: object = None
    vectors: object = None
    lookup: dict | None = None
    live_max_queries: int | None = None
    deadline: float | None = None

    def image(self, name):
        return demo.picture(name) if self.cfg["mode"] == "demo" else self.data.gallery[name].open()

    def session(self, q):
        return QuerySession(
            self.cfg, self.model, q, self.data.pool(q), self.vectors, self.lookup, self.image
        )


def _require(directory, marker, **kwargs):
    if not valid(directory, marker, **kwargs):
        raise ValueError(f"Missing, changed or incomplete artifacts at {directory}/{marker}")


def setup_run(
    mode="demo",
    dataset="cirr",
    data_dir=None,
    output_dir="zscir_runs",
    *,
    seed=17,
    bootstrap=10000,
    random_seeds=10,
    resume=True,
    measure_live=False,
    core_only=False,
    dev_run=None,
    pilot_run=None,
    run_dir=None,
    extended=False,
    config_dir=None,
    live_max_queries=None,
    max_session_hours=None,
    session_start=None,
):
    if mode in ("review", "posthoc"):
        if not run_dir or measure_live:
            raise ValueError("CPU modes require --run-dir and cannot measure live")
        root = Path(run_dir)
        _require(root / "lock", "locked.json", files=LOCK)
        return Context(root, read(root / "lock/config.json"))
    selector_selftest()
    folder = Path(config_dir or PROJECT / "config")
    cfg, prompts, matrix = [read(folder / (i + ".json")) for i in ("default", "prompts", "experiments")]
    if mode not in (*matrix["train"], "full") or dataset not in matrix["full"]:
        raise ValueError("Unknown experiment")
    if dataset != "cirr" and mode not in ("full", "smoke"):
        raise ValueError("Dev, pilot and demo are CIRR-only")
    if min(seed, bootstrap, random_seeds, cfg["shard_size"]) < 0 or not all(
        (bootstrap, random_seeds, cfg["shard_size"])
    ):
        raise ValueError("Invalid run parameters")
    if mode in ("pilot", "full") and (seed, bootstrap, random_seeds) != (17, 10000, 10):
        raise ValueError("Locked v3 uses seed 17, 10000 bootstrap draws and 10 random seeds")
    if mode == "demo" and measure_live:
        raise ValueError("No live timing on synthetic data")
    versions = {}
    for name in (
        "numpy",
        "Pillow",
        "matplotlib",
        "torch",
        "torchvision",
        "open_clip_torch",
        "transformers",
        "accelerate",
        "bitsandbytes",
        "huggingface-hub",
        "safetensors",
    ):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    code = source_versions()
    cfg.update(
        seed=seed,
        bootstrap=bootstrap,
        random_seeds=random_seeds,
        prompts=prompts,
        experiments=matrix,
        code=digest(code),
    )
    protocol = digest(cfg)
    thresholds, previous = None, None
    if mode == "pilot" or (mode == "full" and pilot_run is not None):
        parent = dev_run if mode == "pilot" else pilot_run
        stage = "dev" if mode == "pilot" else "pilot"
        if not parent:
            raise ValueError(f"Expected completed --{stage}-run")
        parent = Path(parent)
        _require(parent / "lock", "locked.json", files=LOCK)
        _require(parent / "report", "report_done.json")
        if not read(parent / "report/checks.json")["complete"]:
            raise ValueError("Previous stage is incomplete")
        old = read(parent / "lock/config.json")
        if old["mode"] != stage or old["protocol"] != protocol or old["dataset"] != "cirr":
            raise ValueError("Incompatible upstream protocol or split")
        if stage == "pilot" and not read(parent / "pilot_decision.json")["continue"]:
            raise ValueError("Pilot decision does not permit full validation")
        thresholds = old["thresholds"]
        previous = dict(
            run=parent.name,
            report=file_hash(parent / "report/report_done.json"),
            gallery=old["gallery_hash"],
            references=sorted({q["reference"] for q in lines(parent / "lock/queries.jsonl")})
            if stage == "dev"
            else [],
        )
    methods = (
        matrix["full"][dataset][:]
        if mode == "full" or (mode == "smoke" and dataset != "cirr")
        else matrix["train"][mode][:]
    )
    if extended and mode == "full":
        methods.extend(matrix["extended"][dataset])
    cfg.update(
        dataset=dataset,
        mode=mode,
        protocol=protocol,
        thresholds=thresholds,
        methods=methods,
        previous=previous,
    )
    root = Path(output_dir) / f"{cfg['version']}-{dataset}-{mode}-{digest(cfg)[:12]}"
    if root.exists() and not resume:
        raise FileExistsError("Choose a new output directory or enable resume")
    gpu = None
    if mode != "demo":
        if not data_dir:
            raise ValueError("Provide the dataset root via --data")
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for real inference. Choose demo for CPU.")
        gpu = torch.cuda.get_device_name(0)
        torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    provenance = dict(
        python=sys.version,
        os=platform.platform(),
        gpu=gpu,
        packages=versions,
        sources=code,
        model=cfg["model"],
        prompts=prompts,
        seed=seed,
        simulated=mode == "demo",
    )
    prov = root / "lock/provenance.json"
    if prov.exists():
        old = read(prov)
        if any(old[k] != provenance[k] for k in ("gpu", "packages", "sources", "prompts")):
            raise ValueError("Runtime or source changed. Use a separate output directory.")
    else:
        save(prov, provenance)
    deadline = (
        (session_start if session_start is not None else time.time()) + max_session_hours * 3600.0
        if max_session_hours is not None and max_session_hours > 0
        else None
    )
    return Context(
        root,
        cfg,
        Path(data_dir) if data_dir else None,
        measure_live,
        core_only,
        live_max_queries=live_max_queries,
        deadline=deadline,
    )


def lock_data(ctx):
    cfg, folder = ctx.cfg, ctx.root / "lock"
    if cfg["mode"] == "demo":
        ds = demo.dataset()
        fingerprint = digest(sorted(ds.gallery))
    else:
        ds = data.load_dataset(cfg["dataset"], ctx.source, cfg["mode"], cfg["seed"])
        fingerprint = data.validate_images(ds, folder / "missing_files.csv")
    if cfg["mode"] == "pilot" and fingerprint != cfg["previous"]["gallery"]:
        raise ValueError("Train gallery changed after dev")
    if cfg["mode"] == "pilot" and set(cfg["previous"]["references"]).intersection(
        q["reference"] for q in ds.queries
    ):
        raise ValueError("Overlapping dev and pilot references")
    expected = cfg["experiments"]["expected"].get(
        cfg["mode"], cfg["experiments"]["expected"].get(cfg["dataset"])
    )
    if expected and len(ds.queries) != expected:
        raise ValueError("Unexpected number of queries")
    ctx.data = ds
    clip = {k: v for k, v in cfg["model"].items() if k.startswith("clip_")}
    index_key = digest(
        [
            ds.name,
            ds.split,
            fingerprint,
            clip,
            file_hash(PROJECT / "zscir/models.py"),
            file_hash(PROJECT / "zscir/genecis.py"),
            read(folder / "provenance.json")["packages"],
        ]
    )
    data_key = digest([ds.name, ds.split, fingerprint, ds.queries, ds.labels, ds.pools])
    evidence_key = digest(
        [data_key, index_key, cfg["prompts"], cfg["model"], cfg["code"], "P-noFB" in cfg["methods"]]
    )
    keys = dict(data=data_key, index=index_key, generation=evidence_key, policy=cfg["protocol"])
    cfg.update(gallery_hash=fingerprint, keys=keys, split=ds.split)
    if (folder / "protocol_lock.json").exists() and read(folder / "protocol_lock.json") != keys:
        raise ValueError("Data or protocol changed. Preserve old outputs and use another directory.")
    if (folder / "locked.json").exists():
        _require(folder, "locked.json", files=LOCK)
        old = read(folder / "config.json")
        if cfg["thresholds"] is None:
            cfg["thresholds"] = old["thresholds"]
        if cfg != old:
            raise ValueError("Run parameters changed")
    save(folder / "protocol_lock.json", keys)
    save(folder / "config.json", cfg)
    table(folder / "manifest.csv", [dict(**q, split=ds.split, dataset=ds.name) for q in ds.queries])
    save_lines(folder / "queries.jsonl", ds.queries)
    save_lines(folder / "labels.jsonl", [dict(id=i, **v) for i, v in ds.labels.items()])
    save(folder / "pools.json", ds.pools)
    save(ctx.root / "index/gallery_ids.json", sorted(ds.gallery))
    seal(folder, "locked.json", LOCK)
    return len(ds.queries)


def _check_deadline(ctx, label):
    if ctx.deadline is not None and time.time() >= ctx.deadline:
        raise SessionTimeLimit(f"Reached session time limit before {label}")


def _use_multi_gpu(ctx):
    if ctx.cfg["mode"] == "demo" or isinstance(ctx.model, demo.DemoModels):
        return [0]
    return parallel.gpu_indices()


def _index(ctx):
    cfg, folder = ctx.cfg, ctx.root / "index"
    key = cfg["keys"]["index"]
    ids = sorted(ctx.data.gallery)
    files = ["gallery_ids.json", "embeddings.npy"]
    cache = ctx.root.parent / "_index" / key
    if not valid(folder, "index.json", files=files, key=key):
        if not valid(cache, "index.json", files=files, key=key):
            save(cache / files[0], ids)
            start = perf_counter()
            batch = cfg["model"]["clip_batch"]
            gpus = _use_multi_gpu(ctx)
            if len(gpus) > 1 and len(ids) >= 2 * batch:
                ctx.model = None
                parallel.run_workers(
                    "index",
                    ctx.root,
                    ctx.source,
                    ids,
                    gpus,
                    extra_args=["--cache-dir", str(cache)],
                    contiguous=True,
                )
                parts = [cache / f"part_{r}.npy" for r in range(len(gpus))]
                blocks = [np.load(p, allow_pickle=False) for p in parts]
                with atomic(cache / files[1], binary=True) as f:
                    np.save(f, np.concatenate(blocks))
                for p in parts:
                    p.unlink(missing_ok=True)
            else:
                if ctx.model is None:
                    ctx.model = (
                        demo.DemoModels()
                        if cfg["mode"] == "demo"
                        else Models(cfg["model"], cfg["prompts"])
                    )
                blocks = []
                for offset in range(0, len(ids), batch):
                    blocks.append(
                        ctx.model.encode_images([ctx.image(i) for i in ids[offset : offset + batch]])
                    )
                with atomic(cache / files[1], binary=True) as f:
                    np.save(f, np.concatenate(blocks))
            seal(cache, "index.json", files, key=key, seconds=perf_counter() - start)
        for name in files + ["index.json"]:
            with atomic(folder / name, binary=True) as out, (cache / name).open("rb") as src:
                shutil.copyfileobj(src, out)
    if ids != read(folder / files[0]):
        raise ValueError("Changed index order")
    ctx.vectors = np.load(folder / files[1], allow_pickle=False)
    if len(ctx.vectors) != len(ids) or not np.allclose(
        np.linalg.norm(ctx.vectors, axis=1), 1, atol=1e-5
    ):
        raise ValueError("Index vectors must be aligned unit vectors")
    ctx.lookup = {i: j for j, i in enumerate(ids)}


def _chunks(ctx):
    size = ctx.cfg["shard_size"]
    queries = list(lines(ctx.root / "lock/queries.jsonl"))
    for i in range(0, len(queries), size):
        yield f"{i // size:04d}", queries[i : i + size]


def _evidence_key(ctx, batch):
    return dict(
        key=ctx.cfg["keys"]["generation"],
        ids=[q["id"] for q in batch],
        n=len(batch),
        index=file_hash(ctx.root / "index/index.json"),
    )


def _clear_cuda_cache() -> None:
    if "torch" in sys.modules:
        try:
            sys.modules["torch"].cuda.empty_cache()
        except Exception:
            pass


def _run_evidence_shard(ctx, name, batch):
    cfg = ctx.cfg
    folder = ctx.root / "shards" / name
    key = _evidence_key(ctx, batch)
    if valid(folder, "shard_done.json", files=EVIDENCE, **key):
        return
    if cfg["mode"] != "demo":
        ctx.model.load()  # configuration/load failures are fatal, never retrieval fallbacks
    ctx.model.reset_stats()
    evidence, arrays = [], {}
    for j, q in enumerate(batch):
        start = perf_counter()
        s = ctx.session(q)
        s.initial()
        s.rewrite()
        if "P-noFB" in cfg["methods"]:
            s.rewrite(nofb=True)
        evidence.append(dict(s.evidence, seconds=perf_counter() - start, stages=s.stats))
        arrays.update({f"{j}_{k}": v for k, v in s.scores.items()})
    with atomic(folder / "scores.npz", binary=True) as f:
        np.savez(f, **arrays)
    save_lines(folder / "queries.jsonl", evidence)
    if [i["id"] for i in lines(folder / "queries.jsonl")] != key["ids"]:
        raise ValueError("Incomplete evidence")
    seal(folder, "shard_done.json", EVIDENCE, **key, stats=ctx.model.stats)
    _clear_cuda_cache()
    print(f"Evidence {name} · {len(evidence)}", flush=True)


def build_evidence(ctx):
    cfg = ctx.cfg
    _require(ctx.root / "lock", "locked.json", files=LOCK)
    if ctx.model is None:
        ctx.model = demo.DemoModels() if cfg["mode"] == "demo" else Models(cfg["model"], cfg["prompts"])
    _index(ctx)
    chunks = list(_chunks(ctx))
    pending = [
        (name, batch)
        for name, batch in chunks
        if not valid(ctx.root / "shards" / name, "shard_done.json", files=EVIDENCE, **_evidence_key(ctx, batch))
    ]
    gpus = _use_multi_gpu(ctx)
    if pending and len(gpus) > 1:
        ctx.model = None
        timed_out = parallel.run_workers(
            "evidence",
            ctx.root,
            ctx.source,
            [name for name, _ in pending],
            gpus,
            deadline=ctx.deadline,
        )
        if timed_out:
            raise SessionTimeLimit("Reached session time limit during build_evidence")
    else:
        if pending and ctx.model is None:
            ctx.model = (
                demo.DemoModels() if cfg["mode"] == "demo" else Models(cfg["model"], cfg["prompts"])
            )
        for name, batch in pending:
            _check_deadline(ctx, f"evidence:{name}")
            _run_evidence_shard(ctx, name, batch)
    gaps = [r["gap"] for name, _ in chunks for r in lines(ctx.root / "shards" / name / "queries.jsonl")]
    if cfg["mode"] in ("dev", "smoke", "demo") or (
        cfg["mode"] == "full" and cfg["previous"] is None
    ):
        values = np.quantile(gaps, [0.25, 0.5, 0.75]).tolist()
        if cfg["thresholds"] and cfg["thresholds"] != values:
            raise ValueError("Recomputed thresholds differ from the locked values")
        cfg["thresholds"] = values
        save(ctx.root / "lock/config.json", cfg)
        seal(ctx.root / "lock", "locked.json", LOCK)
    return cfg["thresholds"]


def variants(cfg):
    for method in cfg["methods"]:
        n = cfg["random_seeds"] if method in ("B3", "P-random") else 1
        for seed in range(cfg["seed"], cfg["seed"] + n):
            yield method, seed


def _skip_sets(ctx):
    eligible = {
        r["id"]: r["gap"]
        for name, _ in _chunks(ctx)
        for r in lines(ctx.root / "shards" / name / "queries.jsonl")
        if r["error"] not in ("initial", "empty")
    }
    k = sum(g > ctx.cfg["thresholds"][1] for g in eligible.values())
    return {
        seed: set(random.Random(seed).sample(sorted(eligible), k))
        for m, seed in variants(ctx.cfg)
        if m == "P-random"
    }


def _replay_batch(ctx, batch, source, folder, skips):
    ctx.model.reset_stats()
    candidates, verdicts, predictions, rankings = [], [], [], {}
    with np.load(source / "scores.npz", allow_pickle=False) as scores:
        for j, (q, evidence) in enumerate(zip(batch, lines(source / "queries.jsonl"), strict=True)):
            s = ctx.session(q)
            prefix = f"{j}_"
            s.restore(
                evidence, {k[len(prefix) :]: scores[k] for k in scores.files if k.startswith(prefix)}
            )
            pool = set(s.ids)
            pair = {}
            for method, seed in variants(ctx.cfg):
                r = s.run(method, seed, q["id"] in skips.get(seed, ()))
                order = r.pop("ranking")
                if len(order) != len(pool) or set(order) != pool or r["top"] != order[0]:
                    raise ValueError(f"Invalid full ranking {method} / {q['id']}")
                array = np.fromiter((ctx.lookup[i] for i in order), dtype=np.uint32)
                key = hashlib.sha256(array.tobytes()).hexdigest()
                rankings[key] = array
                predictions.append(dict(id=q["id"], method=method, seed=seed, ranking=key, **r))
                if method in ("P", "P-stop"):
                    pair[method] = (key, r["top"], r["lambda"])
            if "P-stop" in pair and pair["P-stop"] != pair["P"]:
                raise ValueError("P-stop must exactly reproduce P")
            candidates.append(s.candidate_record())
            verdicts.extend(dict(id=q["id"], image=i, labels=v) for i, v in s.verdicts.items())
    for name, rows in zip(OUTPUTS, [predictions, candidates, verdicts]):
        save_lines(folder / name, rows)
    with atomic(folder / "rankings.npz", binary=True) as f:
        np.savez_compressed(f, **rankings)


def _replay_key(ctx, batch, source):
    return dict(
        n=len(batch) * len(list(variants(ctx.cfg))),
        ids=[q["id"] for q in batch],
        config=digest(ctx.cfg),
        evidence=file_hash(source / "shard_done.json"),
    )


def _run_replay_shard(ctx, name, batch, skips):
    root = ctx.root
    src, folder = root / "shards" / name, root / "replay" / name
    key = _replay_key(ctx, batch, src)
    if valid(folder, "shard_done.json", files=OUTPUTS, **key):
        return
    if ctx.cfg["mode"] != "demo":
        ctx.model.load()
    start = perf_counter()
    _replay_batch(ctx, batch, src, folder, skips)
    if sum(1 for _ in lines(folder / "predictions.jsonl")) != key["n"]:
        raise ValueError("Incomplete predictions")
    seal(
        folder,
        "shard_done.json",
        OUTPUTS,
        **key,
        stats=ctx.model.stats,
        seconds=perf_counter() - start,
    )
    _clear_cuda_cache()
    print(f"Replay {name} · {key['n']}", flush=True)


def run_methods(ctx):
    root = ctx.root
    _require(root / "index", "index.json", key=ctx.cfg["keys"]["index"])
    skips = _skip_sets(ctx)
    chunks = list(_chunks(ctx))
    pending = []
    for name, batch in chunks:
        src, folder = root / "shards" / name, root / "replay" / name
        _require(src, "shard_done.json", files=EVIDENCE, **_evidence_key(ctx, batch))
        key = _replay_key(ctx, batch, src)
        if not valid(folder, "shard_done.json", files=OUTPUTS, **key):
            pending.append((name, batch))
    gpus = _use_multi_gpu(ctx)
    if pending and len(gpus) > 1:
        ctx.model = None
        timed_out = parallel.run_workers(
            "replay",
            ctx.root,
            ctx.source,
            [name for name, _ in pending],
            gpus,
            deadline=ctx.deadline,
        )
        if timed_out:
            raise SessionTimeLimit("Reached session time limit during run_methods")
    else:
        if pending and ctx.model is None:
            ctx.model = (
                demo.DemoModels()
                if ctx.cfg["mode"] == "demo"
                else Models(ctx.cfg["model"], ctx.cfg["prompts"])
            )
        for name, batch in pending:
            _check_deadline(ctx, f"replay:{name}")
            _run_replay_shard(ctx, name, batch, skips)
    predictions, candidates, verdicts, files = [], [], [], []
    for name, _ in chunks:
        folder = root / "replay" / name
        predictions.extend(lines(folder / "predictions.jsonl"))
        candidates.extend(lines(folder / "candidates.jsonl"))
        verdicts.extend(lines(folder / "verdicts.jsonl"))
        files.append(name + "/shard_done.json")
    dest = root / "replay"
    table(dest / "predictions.csv", predictions)
    save_lines(dest / "candidates.jsonl", candidates)
    save_lines(dest / "verdicts.jsonl", verdicts)
    # Summarize the actual cost to build the cache separately from policy counts.
    stages = {}
    for stage in ("shards", "replay"):
        markers = [read(root / stage / name / "shard_done.json") for name, _ in _chunks(ctx)]
        stages[stage] = {
            field: sum(m["stats"].get(field, 0) for m in markers)
            for field in ("calls", "images", "batches", "tokens_in", "tokens_out", "clip_batches")
        }
        stages[stage]["seconds"] = (
            sum(m["seconds"] for m in markers)
            if stage == "replay"
            else sum(r["seconds"] for r in candidates)
        )
    if not (dest / "resources.json").exists() or getattr(ctx.model, "load_seconds", {}).get("vlm"):
        save(
            dest / "resources.json",
            dict(
                stages=stages,
                model_load=getattr(ctx.model, "load_seconds", {}),
                simulated=ctx.cfg["mode"] == "demo",
            ),
        )
    seal(
        dest,
        "predictions_lock.json",
        files + ["predictions.csv", "candidates.jsonl", "verdicts.jsonl"],
        config=digest(ctx.cfg),
        n=len(predictions),
    )
    return len(predictions)


def _check(ctx):
    root = ctx.root
    _require(root / "lock", "locked.json", files=LOCK)
    if read(root / "lock/config.json") != ctx.cfg:
        raise ValueError("Protocol changed in memory")
    _require(root / "index", "index.json", key=ctx.cfg["keys"]["index"])
    _require(root / "replay", "predictions_lock.json", config=digest(ctx.cfg))
    for name, batch in _chunks(ctx):
        src = root / "shards" / name
        _require(src, "shard_done.json", files=EVIDENCE, **_evidence_key(ctx, batch))
        _require(
            root / "replay" / name, "shard_done.json", files=OUTPUTS, **_replay_key(ctx, batch, src)
        )


def _join(ctx):
    root, cfg = ctx.root, ctx.cfg
    gallery = read(root / "index/gallery_ids.json")
    pools = {k: set(v) for k, v in read(root / "lock/pools.json").items()}
    labels = {r["id"]: r for r in lines(root / "lock/labels.jsonl")}
    evidence = {r["id"]: r for r in lines(root / "replay/candidates.jsonl")}
    rows = []
    for name, batch in _chunks(ctx):
        qs = {q["id"]: q for q in batch}
        folder = root / "replay" / name
        expected = {(qid, m, seed) for qid in qs for m, seed in variants(cfg)}
        with np.load(folder / "rankings.npz", allow_pickle=False) as arrays:
            last_id, cache = None, {}
            for row in lines(folder / "predictions.jsonl"):
                i = row["id"]
                expected.remove((i, row["method"], row["seed"]))
                q, info = qs[i], evidence[i]
                if last_id != i:
                    last_id, cache = i, {}
                    pool = pools[i if cfg["dataset"] == "genecis" else q["group"]] - {q["reference"]}
                key = row["ranking"]
                if key not in cache:
                    order = [gallery[j] for j in arrays[key].tolist()]
                    if len(order) != len(pool) or set(order) != pool:
                        raise ValueError("Invalid ranking during evaluation")
                    cache[key] = (order[0], metrics(cfg["dataset"], order, labels[i]))
                top, scores = cache[key]
                if row["top"] != top:
                    raise ValueError("Inconsistent top image")
                targets = set(labels[i]["targets"])
                if row["method"] == "P-noFB":
                    info = dict(info, **info["nofb"])
                rows.append(
                    dict(
                        row,
                        reference=q["reference"],
                        group=q["group"],
                        metrics=scores,
                        dataset=cfg["dataset"],
                        split=cfg["split"],
                        protocol=cfg["protocol"],
                        A_hit=info["A"] in targets,
                        F_hit=info["F"] in targets,
                        endpoint_hit=bool({info["A"], info["F"]} & targets),
                        target_in_M=any(v["id"] in targets for v in info["intervals"]),
                        M_hit=row["M"] in targets,
                    )
                )
        if expected:
            raise ValueError("Incomplete method matrix")
    return rows


def _checked(ctx):
    try:
        _check(ctx)
    except (ValueError, OSError, KeyError) as exc:
        # Keep previously exported artifacts out of the active report if any shard is lost.
        previous = ctx.root / "report"
        if (previous / "report_done.json").exists():
            import time

            previous.rename(ctx.root / f"incomplete-{time.time_ns()}")
        archive = ctx.root / "results.zip"
        if archive.exists():
            import time

            archive.rename(ctx.root / f"incomplete-{time.time_ns()}.zip")
        save(ctx.root / "report/checks.json", dict(complete=False, error=str(exc)))
        raise


def evaluate(ctx):
    if isinstance(getattr(ctx, "data", None), data.InferenceDataset) or ctx.cfg.get("split") == "test1" or ctx.cfg.get("mode") == "test1":
        raise ValueError("Local evaluation is disabled for CIRR test1.")
    _checked(ctx)
    root = ctx.root
    if ctx.live:
        if ctx.model is None:
            ctx.model = (
                demo.DemoModels()
                if ctx.cfg["mode"] == "demo"
                else Models(ctx.cfg["model"], ctx.cfg["prompts"])
            )
        cost.measure(ctx, _skip_sets(ctx))
    rows = _join(ctx)
    save_lines(root / "replay/scored.jsonl", rows)
    seal(
        root / "replay",
        "scores_lock.json",
        ["scored.jsonl"],
        prediction_lock=file_hash(root / "replay/predictions_lock.json"),
    )
    h2 = human.evaluate(
        root,
        ctx.cfg,
        list(lines(root / "lock/queries.jsonl")),
        rows,
        ctx.data.gallery if ctx.data else {},
    )
    save(root / "report/human.json", h2)
    return h2


def _scored(ctx):
    _checked(ctx)
    folder = ctx.root / "replay"
    _require(
        folder,
        "scores_lock.json",
        files=["scored.jsonl"],
        prediction_lock=file_hash(folder / "predictions_lock.json"),
    )
    return list(lines(folder / "scored.jsonl")), list(lines(folder / "candidates.jsonl"))


def verify_export(ctx):
    root = ctx.root
    rows, candidates = _scored(ctx)
    report = root / "report"
    summary = reports.export(
        root,
        ctx.cfg,
        rows,
        candidates,
        list(lines(root / "replay/verdicts.jsonl")),
        read(report / "human.json"),
        cost.summary(root, ctx.cfg, rows),
    )
    save(
        report / "checks.json",
        dict(
            complete=True,
            queries=len(candidates),
            predictions=len(rows),
            methods=ctx.cfg["methods"],
            full_permutations=True,
            paired=True,
            stop_equivalent="P-stop" in ctx.cfg["methods"],
            simulated=ctx.cfg["mode"] == "demo",
        ),
    )
    save(report / "summary.json", summary)
    files = [
        "checks.json",
        "summary.json",
        "summary.md",
        "human.json",
        "../lock/locked.json",
        "../replay/scores_lock.json",
    ]
    if ctx.cfg["mode"] == "pilot":
        files.append("../pilot_decision.json")
    files.extend(str(p.relative_to(report)) for p in sorted(report.glob("tables/*.csv")))
    seal(report, "report_done.json", files)
    package(ctx)
    return summary


def package(ctx):
    root = ctx.root
    with (
        atomic(root / "results.zip", binary=True) as stream,
        zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_DEFLATED) as z,
    ):
        for glob in (
            "lock/*.json",
            "lock/manifest.csv",
            "lock/queries.jsonl",
            "index/*.json",
            "shards/*/shard_done.json",
            "replay/*.csv",
            "replay/*.json*",
            "replay/*/shard_done.json",
            "live/*.csv",
            "live/*.json",
            "report/*.md",
            "report/*.json",
            "report/tables/*.csv",
            "report/figures/*.png",
            "posthoc/*.csv",
            "pilot_decision.json",
        ):
            for p in sorted(root.glob(glob)):
                z.write(p, p.relative_to(root))


def posthoc(ctx):
    rows, candidates = _scored(ctx)
    reports.posthoc(ctx.root, ctx.cfg, rows, candidates)
    package(ctx)
    return ctx.root / "posthoc"
