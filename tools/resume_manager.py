"""Safe checkpoint staging, compatibility verification, and pre-live resume runner.

Lives under tools/ so adding or updating it never alters zscir/baseline
source_versions() hashes and stays 100% compatible with frozen v3.1 runs.
"""

from __future__ import annotations

import shutil
import time
import zipfile
from pathlib import Path

from tools.resume_audit import (
    _classify_zip,
    audit_run,
    format_audit_table,
    write_audit_artifacts,
)
from zscir import proposal_pipeline as pipeline
from zscir.common import PROJECT, digest, read, save, source_versions


def _dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def stage_checkpoint(source_path: Path | str, work_runs_dir: Path | str) -> Path:
    """Copy a run folder or extract a full checkpoint ZIP into a writable directory.

    Rejects log-only ZIPs, results.zip, and config-only archives with an explicit error.
    """
    src = Path(source_path).resolve()
    dest_root = Path(work_runs_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {src}")

    if src.is_file():
        if src.suffix.lower() != ".zip" or not zipfile.is_zipfile(src):
            raise ValueError(f"Not a valid checkpoint directory or ZIP archive: {src}")
        info = _classify_zip(src)
        if not info["resumable"]:
            raise ValueError(f"Cannot resume from {src.name} ({info['kind']}): {info['reason']}")
        with zipfile.ZipFile(src) as archive:
            cfg_members = [n for n in archive.namelist() if n.endswith("lock/config.json")]
            prefix = cfg_members[0][: -len("lock/config.json")]
            total_bytes = sum(x.file_size for x in archive.infolist() if x.filename.startswith(prefix))
            free_bytes = shutil.disk_usage(dest_root).free
            if total_bytes > free_bytes:
                raise OSError(
                    f"Insufficient disk space to extract checkpoint: need {total_bytes} bytes, free {free_bytes} bytes"
                )
            if prefix:
                run_name = Path(prefix.rstrip("/")).name
            else:
                run_name = src.stem
            target = (dest_root / run_name).resolve()
            if not target.is_relative_to(dest_root):
                raise ValueError(f"Unsafe target run name: {run_name}")
            target.mkdir(parents=True, exist_ok=True)
            for member in archive.infolist():
                if not member.filename.startswith(prefix) or member.is_dir():
                    continue
                rel = member.filename[len(prefix) :]
                out_path = (target / rel).resolve()
                if not out_path.is_relative_to(target):
                    raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as inp, out_path.open("wb") as out:
                    shutil.copyfileobj(inp, out)
        if not (target / "lock/config.json").is_file():
            raise ValueError(f"Extracted checkpoint missing lock/config.json: {target}")
        return target

    if not (src / "lock/config.json").is_file():
        raise ValueError(f"Directory is not a ZSCIR run checkpoint (missing lock/config.json): {src}")
    if not (src / "lock/locked.json").is_file():
        raise ValueError(f"Directory missing lock/locked.json (cannot resume): {src}")

    if src.parent == dest_root:
        return src

    needed = _dir_size(src)
    free_bytes = shutil.disk_usage(dest_root).free
    if needed > free_bytes:
        raise OSError(
            f"Insufficient disk space to stage checkpoint: need {needed} bytes, free {free_bytes} bytes"
        )
    target = dest_root / src.name
    shutil.copytree(src, target, dirs_exist_ok=True)
    return target


def verify_compatibility(
    run_dir: Path | str,
    *,
    strict_config: bool = True,
    expected_code: str | None = None,
    expected_prompts: dict | None = None,
    expected_gallery_hash: str | None = None,
) -> dict:
    """Audit run compatibility and raise a detailed error on mismatches."""
    audit = audit_run(
        run_dir,
        expected_code=expected_code,
        expected_prompts=expected_prompts,
        expected_gallery_hash=expected_gallery_hash,
    )
    if strict_config and not audit["compatible"]:
        raise RuntimeError(
            "Checkpoint is incompatible with current environment:\n"
            + "\n".join(f"  - {m}" for m in audit["mismatches"])
        )
    return audit


def infer_extended(cfg: dict, config_dir: Path | None = None) -> bool:
    """Infer whether a locked run was started with extended=True."""
    dataset = cfg.get("dataset")
    mode = cfg.get("mode")
    if mode != "full":
        return False
    folder = Path(config_dir or PROJECT / "config")
    matrix = cfg.get("experiments") or read(folder / "experiments.json")
    ext = matrix.get("extended", {}).get(dataset, [])
    return bool(ext) and all(m in cfg.get("methods", []) for m in ext)


def build_resume_context(
    run_dir: Path | str,
    data_dir: Path | str | None,
    output_dir: Path | str,
    *,
    measure_live: bool = True,
    core_only: bool = True,
    live_max_queries: int | None = 120,
    max_session_hours: float | None = 10.5,
    safety_minutes: float = 20.0,
    session_start: float | None = None,
    config_dir: Path | str | None = None,
    pilot_run: Path | str | None = None,
    strict_config: bool = True,
) -> pipeline.Context:
    """Recreate an exact Context matching run_dir and assert identical run hash."""
    run_path = Path(run_dir).resolve()
    verify_compatibility(run_path, strict_config=strict_config)
    cfg = read(run_path / "lock/config.json")
    extended = infer_extended(cfg, Path(config_dir) if config_dir else None)

    effective_hours = None
    if max_session_hours is not None and max_session_hours > 0:
        effective_hours = max(0.0, float(max_session_hours) - float(safety_minutes) / 60.0)
        if effective_hours == 0.0:
            effective_hours = 1e-6

    ctx = pipeline.setup_run(
        mode=cfg["mode"],
        dataset=cfg["dataset"],
        data_dir=None if cfg["mode"] == "demo" else data_dir,
        output_dir=output_dir,
        seed=cfg["seed"],
        bootstrap=cfg["bootstrap"],
        random_seeds=cfg["random_seeds"],
        resume=True,
        measure_live=False,  # Managed explicitly: metrics BEFORE live!
        core_only=core_only,
        pilot_run=pilot_run,
        extended=extended,
        config_dir=config_dir,
        live_max_queries=live_max_queries,
        max_session_hours=effective_hours,
        session_start=session_start if session_start is not None else time.time(),
    )
    if ctx.root.name != run_path.name:
        raise RuntimeError(
            f"Run hash mismatch! Expected existing checkpoint '{run_path.name}', "
            f"but setup_run computed '{ctx.root.name}'. Refusing to start a new run."
        )
    ctx._resume_measure_live = bool(measure_live)
    return ctx


def run_resume(
    ctx: pipeline.Context,
    *,
    run_mode: str = "auto",
    measure_live: bool | None = None,
    export_dir: Path | str | None = None,
) -> dict:
    """Resume a ZSCIR run with priority: lock -> evidence -> replay -> metrics -> live -> export."""
    valid_modes = {"auto", "audit", "evidence", "replay", "evaluation", "live", "export"}
    if run_mode not in valid_modes:
        raise ValueError(f"Unsupported run_mode {run_mode!r}; expected one of {sorted(valid_modes)}")

    do_live = getattr(ctx, "_resume_measure_live", False) if measure_live is None else bool(measure_live)
    out_dir = Path(export_dir) if export_dir else ctx.root
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "run_mode": run_mode,
        "stopped_for_time": False,
        "stopped_at": None,
        "pre_live_exported": False,
        "live_completed": False,
    }

    if run_mode == "audit":
        audit = audit_run(ctx.root)
        write_audit_artifacts(audit, out_dir)
        result["audit"] = audit
        return result

    pipeline.lock_data(ctx)

    try:
        if run_mode in ("auto", "evidence"):
            pipeline.build_evidence(ctx)
        if run_mode == "evidence":
            audit = audit_run(ctx.root)
            write_audit_artifacts(audit, out_dir)
            result["audit"] = audit
            return result

        if run_mode in ("auto", "replay"):
            pipeline.run_methods(ctx)
        if run_mode == "replay":
            audit = audit_run(ctx.root)
            write_audit_artifacts(audit, out_dir)
            result["audit"] = audit
            return result

        # Always compute and persist metrics BEFORE launching live GPU timing.
        if run_mode in ("auto", "evaluation"):
            ctx.live = False
            pipeline.evaluate(ctx)
            pipeline.verify_export(ctx)
            pipeline.posthoc(ctx)
            main_csv = ctx.root / "report/tables/table_main.csv"
            if main_csv.is_file():
                partial = out_dir / "partial_metrics.csv"
                if partial.resolve() != main_csv.resolve():
                    shutil.copyfile(main_csv, partial)
            result["pre_live_exported"] = True

        if run_mode == "live" or (run_mode == "auto" and do_live):
            ctx.live = True
            pipeline.evaluate(ctx)
            pipeline.verify_export(ctx)
            pipeline.posthoc(ctx)
            result["live_completed"] = True
        elif run_mode == "export":
            pipeline.verify_export(ctx)
            pipeline.posthoc(ctx)
    except pipeline.SessionTimeLimit as exc:
        result["stopped_for_time"] = True
        result["stopped_at"] = str(exc)

    audit = audit_run(ctx.root)
    write_audit_artifacts(audit, out_dir)
    result["audit"] = audit
    save(out_dir / "resume_result.json", {k: v for k, v in result.items() if k != "audit"})
    return result


__all__ = [
    "audit_run",
    "build_resume_context",
    "format_audit_table",
    "infer_extended",
    "run_resume",
    "stage_checkpoint",
    "verify_compatibility",
    "write_audit_artifacts",
]
