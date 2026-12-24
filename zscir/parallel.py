"""Spawn isolated single-GPU worker subprocesses for multi-GPU Kaggle/Colab nodes."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from .common import PROJECT, atomic, read, save

TIME_LIMIT_EXIT = 42


def gpu_indices() -> list[int]:
    """Return homogeneous CUDA GPU indices, optionally capped by ZSCIR_MAX_GPUS."""
    cap = None
    raw_cap = os.environ.get("ZSCIR_MAX_GPUS", "").strip()
    if raw_cap:
        try:
            parsed = int(raw_cap)
            if parsed > 0:
                cap = parsed
        except ValueError:
            pass
    try:
        import torch

        if not torch.cuda.is_available():
            return [0]
        count = torch.cuda.device_count()
        if not isinstance(count, int) or count <= 1:
            return [0]
        primary_name = torch.cuda.get_device_name(0)
        indices = [i for i in range(count) if torch.cuda.get_device_name(i) == primary_name]
        if not indices:
            return [0]
        return indices[:cap] if cap is not None else indices
    except Exception:
        return [0]


def _worker_env(gpu_id: int) -> dict[str, str]:
    env = dict(os.environ)
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    project_str = str(PROJECT)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{project_str}{os.pathsep}{existing}" if existing else project_str
    return env


def run_workers(
    task: str,
    run_dir: Path,
    data_dir: Path,
    items: list,
    gpus: list[int],
    *,
    deadline: float | None = None,
    extra_args: list[str] | None = None,
    contiguous: bool = False,
) -> bool:
    """Distribute items across isolated GPU subprocesses.

    Returns True if any worker exited with TIME_LIMIT_EXIT (42).
    """
    if not items:
        return False
    run_dir = Path(run_dir)
    tmp_dir = run_dir / ".parallel"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if contiguous:
        n = len(gpus)
        step = (len(items) + n - 1) // n
        slices = [
            (gpus[r], items[r * step : (r + 1) * step])
            for r in range(n)
            if items[r * step : (r + 1) * step]
        ]
    else:
        slices = [(gpu, items[r :: len(gpus)]) for r, gpu in enumerate(gpus) if items[r :: len(gpus)]]
    procs: list[tuple[int, int, subprocess.Popen]] = []
    chunk_files: list[Path] = []
    try:
        for rank, (gpu, chunk) in enumerate(slices):
            chunk_file = tmp_dir / f"{task}_{rank}.json"
            save(chunk_file, chunk)
            chunk_files.append(chunk_file)
            cmd = [
                sys.executable,
                "-m",
                "zscir.parallel",
                "--task",
                task,
                "--run-dir",
                str(run_dir),
                "--data-dir",
                str(data_dir),
                "--rank",
                str(rank),
                "--items-file",
                str(chunk_file),
            ]
            if deadline is not None:
                cmd.extend(["--deadline", str(deadline)])
            if extra_args:
                cmd.extend(extra_args)
            print(f"[parallel:{task}] Worker {rank} -> GPU {gpu} ({len(chunk)} items)", flush=True)
            procs.append((rank, gpu, subprocess.Popen(cmd, env=_worker_env(gpu))))

        codes: list[int] = []
        failed: tuple[int, int, int] | None = None
        for rank, gpu, proc in procs:
            code = proc.wait()
            codes.append(code)
            if code not in (0, TIME_LIMIT_EXIT) and failed is None:
                failed = (rank, gpu, code)
                for _, _, other in procs:
                    if other.poll() is None:
                        other.terminate()
        if failed is not None:
            for _, _, other in procs:
                if other.poll() is None:
                    try:
                        other.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        other.kill()
            rank, gpu, code = failed
            raise RuntimeError(f"Parallel {task} worker {rank} (GPU {gpu}) failed with exit code {code}")
        return any(code == TIME_LIMIT_EXIT for code in codes)
    finally:
        for chunk_file in chunk_files:
            chunk_file.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


def _load_worker_ctx(run_dir: Path, data_dir: Path, deadline: float | None):
    from . import data, proposal_pipeline as pipeline
    from .models import Models

    cfg = read(run_dir / "lock/config.json")
    ds = data.load_dataset(cfg["dataset"], data_dir, cfg["mode"], cfg["seed"])
    ids = read(run_dir / "index/gallery_ids.json")
    vectors = np.load(run_dir / "index/embeddings.npy", allow_pickle=False)
    lookup = {i: j for j, i in enumerate(ids)}
    model = Models(cfg["model"], cfg["prompts"])
    return pipeline.Context(
        root=run_dir,
        cfg=cfg,
        source=data_dir,
        data=ds,
        model=model,
        vectors=vectors,
        lookup=lookup,
        deadline=deadline,
    )


def _check_worker_deadline(deadline: float | None) -> None:
    if deadline is not None and time.time() >= deadline:
        sys.exit(TIME_LIMIT_EXIT)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=("index", "evidence", "replay", "live"))
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--items-file", required=True)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--cache-dir")
    parser.add_argument("--spec-file")
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    data_dir = Path(args.data_dir)
    items = read(args.items_file)
    if not items:
        return

    if args.task == "index":
        from . import data
        from .models import Models

        if not args.cache_dir:
            raise ValueError("--cache-dir required for index task")
        cfg = read(run_dir / "lock/config.json")
        ds = data.load_dataset(cfg["dataset"], data_dir, cfg["mode"], cfg["seed"])
        model = Models(cfg["model"], cfg["prompts"])
        batch_size = cfg["model"]["clip_batch"]
        blocks = []
        for offset in range(0, len(items), batch_size):
            batch_ids = items[offset : offset + batch_size]
            blocks.append(model.encode_images([ds.gallery[i].open() for i in batch_ids]))
        out_path = Path(args.cache_dir) / f"part_{args.rank}.npy"
        with atomic(out_path, binary=True) as f:
            np.save(f, np.concatenate(blocks, axis=0))
        print(f"Index worker {args.rank} · {len(items)}", flush=True)
        return

    ctx = _load_worker_ctx(run_dir, data_dir, args.deadline)
    if args.task == "evidence":
        from . import proposal_pipeline as pipeline

        chunks = dict(pipeline._chunks(ctx))
        for name in items:
            _check_worker_deadline(args.deadline)
            pipeline._run_evidence_shard(ctx, name, chunks[name])
    elif args.task == "replay":
        from . import proposal_pipeline as pipeline

        skips = pipeline._skip_sets(ctx)
        chunks = dict(pipeline._chunks(ctx))
        for name in items:
            _check_worker_deadline(args.deadline)
            pipeline._run_replay_shard(ctx, name, chunks[name], skips)
    elif args.task == "live":
        from . import cost

        if not args.spec_file:
            raise ValueError("--spec-file required for live task")
        spec = read(args.spec_file)
        skips = {int(k): set(v) for k, v in spec["skips"].items()}
        blocks = spec["blocks"]
        q_by_id = {q["id"]: q for q in ctx.data.queries}
        _check_worker_deadline(args.deadline)
        ctx.model.load()
        for q in spec["warmup_queries"]:
            ctx.session(q).run("P", ctx.cfg["seed"], live=True)
        for name in items:
            _check_worker_deadline(args.deadline)
            meta = blocks[name]
            batch = [q_by_id[qid] for qid in meta["query_ids"]]
            cost._run_live_block(
                ctx,
                ctx.root / "live" / name,
                batch,
                meta["order"],
                meta["repeat"],
                spec["gpu"],
                spec["key"],
                skips,
            )
        save(ctx.root / "live" / f"load_{args.rank}.json", ctx.model.load_seconds)


if __name__ == "__main__":
    main()
