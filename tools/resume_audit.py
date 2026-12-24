"""Checkpoint discovery and SHA-256 integrity auditing for ZSCIR runs.

Lives under tools/ so adding or updating it never alters zscir/baseline
source_versions() hashes and stays 100% compatible with frozen v3.1 runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path

from zscir import proposal_pipeline as pipeline
from zscir.common import PROJECT, digest, file_hash, lines, read, save, source_versions, table, valid

EVIDENCE_FILES = pipeline.EVIDENCE
REPLAY_FILES = pipeline.OUTPUTS
LOCK_FILES = pipeline.LOCK


def normalized_posix_lf_digest() -> str:
    """Digest matching Linux/Kaggle checkouts (POSIX paths + LF line endings)."""
    hashes = {
        p.relative_to(PROJECT).as_posix(): hashlib.sha256(
            p.read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        for folder in ("zscir", "baseline")
        for p in sorted((PROJECT / folder).glob("*.py"))
    }
    return digest(hashes)


def expected_prediction_count(cfg: dict, n_queries: int) -> int:
    random_seeds = cfg.get("random_seeds", 10)
    per_query = sum(random_seeds if m in ("B3", "P-random") else 1 for m in cfg.get("methods", []))
    return n_queries * per_query


def _classify_zip(path: Path) -> dict:
    try:
        with zipfile.ZipFile(path) as z:
            names = set(z.namelist())
    except (OSError, zipfile.BadZipFile) as exc:
        return {"path": str(path), "kind": "invalid_zip", "resumable": False, "reason": str(exc)}

    has_lock = "lock/config.json" in names and "lock/locked.json" in names
    has_index = any(n.endswith("index/embeddings.npy") for n in names)
    has_shards = any("shards/" in n and n.endswith("scores.npz") for n in names)
    has_replay = any("replay/" in n and n.endswith("rankings.npz") for n in names)
    has_report = any(n.endswith("report/report_done.json") for n in names)
    has_log = "console.log" in names and "session.json" in names

    # Check if run dir is nested one or two levels deep inside the ZIP
    cfg_members = [n for n in names if n.endswith("lock/config.json")]
    nested_lock = False
    if cfg_members:
        prefix = cfg_members[0][: -len("lock/config.json")]
        nested_lock = (prefix + "lock/locked.json") in names

    if (has_lock or nested_lock) and (has_index or has_shards or has_replay):
        meta = {}
        try:
            with zipfile.ZipFile(path) as z:
                cfg = json.loads(z.read(cfg_members[0]))
                meta = {
                    "dataset": cfg.get("dataset"),
                    "mode": cfg.get("mode"),
                    "version": cfg.get("version"),
                    "code": (cfg.get("code") or "")[:12],
                }
        except (OSError, KeyError, ValueError):
            pass
        return {
            "path": str(path),
            "kind": "resumable_zip",
            "resumable": True,
            "reason": "Full checkpoint archive with lock and index/shards",
            **meta,
        }
    if has_log and not has_index and not has_shards:
        return {
            "path": str(path),
            "kind": "log_only_not_resumable",
            "resumable": False,
            "reason": "Log ZIP only (no index, evidence shards, or replay shards)",
        }
    if has_report and not has_index and not has_shards:
        return {
            "path": str(path),
            "kind": "results_only_not_resumable",
            "resumable": False,
            "reason": "results.zip contains reports/logs only (no embeddings or shards)",
        }
    if cfg_members:
        return {
            "path": str(path),
            "kind": "config_only_not_resumable",
            "resumable": False,
            "reason": "Archive contains lock/config.json only without index/shards",
        }
    return {
        "path": str(path),
        "kind": "other_zip",
        "resumable": False,
        "reason": "Not a ZSCIR checkpoint archive",
    }


def discover_runs(search_roots: list[Path | str]) -> list[dict]:
    """Scan directories for resumable run folders and flag non-resumable ZIPs."""
    found: list[dict] = []
    seen: set[Path] = set()
    skip_dirs = {".git", "__pycache__", "images", "unlabeled2017", "val2017", "vg", "VG_100K", "VG_100K_2"}
    for raw_root in search_roots:
        root = Path(raw_root)
        if not root.exists():
            continue
        if root.is_file() and root.suffix.lower() == ".zip":
            resolved = root.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(_classify_zip(resolved))
            continue
        if root.is_dir() and (root / "lock/config.json").is_file():
            resolved = root.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(_classify_dir(resolved))
            continue
        for current in sorted(root.rglob("*")):
            if any(part in skip_dirs for part in current.parts):
                continue
            try:
                if current.is_file() and current.suffix.lower() == ".zip":
                    resolved = current.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        info = _classify_zip(resolved)
                        if info["kind"] != "other_zip":
                            found.append(info)
                elif current.is_dir() and (current / "lock/config.json").is_file():
                    resolved = current.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(_classify_dir(resolved))
            except OSError:
                continue
    return found


def _classify_dir(run_dir: Path) -> dict:
    has_locked = (run_dir / "lock/locked.json").is_file()
    cfg = {}
    try:
        cfg = read(run_dir / "lock/config.json")
    except (OSError, ValueError):
        return {
            "path": str(run_dir),
            "run_name": run_dir.name,
            "kind": "config_only_not_resumable",
            "resumable": False,
            "reason": "Unreadable lock/config.json",
        }
    return {
        "path": str(run_dir),
        "run_name": run_dir.name,
        "kind": "resumable_dir" if has_locked else "config_only_not_resumable",
        "resumable": has_locked,
        "dataset": cfg.get("dataset"),
        "mode": cfg.get("mode"),
        "version": cfg.get("version"),
        "code": (cfg.get("code") or "")[:12],
        "protocol": (cfg.get("protocol") or "")[:12],
        "reason": "Locked run directory" if has_locked else "Missing lock/locked.json",
    }


def _check_evidence_shard(root: Path, cfg: dict, name: str, batch: list[dict], index_sha: str | None):
    folder = root / "shards" / name
    if not folder.exists():
        return "pending", "missing directory"
    if not (folder / "shard_done.json").is_file():
        return "corrupted", "missing shard_done.json"
    if index_sha is None:
        return "corrupted", "index/index.json missing"
    ids = [q["id"] for q in batch]
    ok = valid(
        folder,
        "shard_done.json",
        files=EVIDENCE_FILES,
        key=cfg["keys"]["generation"],
        ids=ids,
        n=len(batch),
        index=index_sha,
    )
    return ("complete", "") if ok else ("corrupted", "marker/hash/key mismatch")


def _check_replay_shard(root: Path, cfg: dict, name: str, batch: list[dict], ev_status: str):
    folder = root / "replay" / name
    src_marker = root / "shards" / name / "shard_done.json"
    if ev_status != "complete":
        if folder.exists():
            return "corrupted", f"upstream evidence shard {name} is {ev_status}"
        return "pending", f"waiting for evidence shard {name}"
    if not folder.exists():
        return "pending", "missing directory"
    if not (folder / "shard_done.json").is_file():
        return "corrupted", "missing shard_done.json"
    n_variants = sum(
        cfg["random_seeds"] if m in ("B3", "P-random") else 1 for m in cfg["methods"]
    )
    ok = valid(
        folder,
        "shard_done.json",
        files=REPLAY_FILES,
        n=len(batch) * n_variants,
        ids=[q["id"] for q in batch],
        config=digest(cfg),
        evidence=file_hash(src_marker),
    )
    return ("complete", "") if ok else ("corrupted", "marker/hash/config mismatch")


def audit_run(
    run_dir: Path | str,
    *,
    expected_code: str | None = None,
    expected_prompts: dict | None = None,
    expected_gallery_hash: str | None = None,
) -> dict:
    """Audit every stage and shard of a ZSCIR run directory using SHA-256 locks."""
    root = Path(run_dir).resolve()
    cfg_path = root / "lock/config.json"
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing lock/config.json in {root}")
    cfg = read(cfg_path)
    mismatches: list[str] = []
    shard_rows: list[dict] = []

    current_code = expected_code if expected_code is not None else digest(source_versions())
    posix_code = normalized_posix_lf_digest()
    code_match = cfg.get("code") == current_code
    if not code_match:
        if cfg.get("code") == posix_code:
            mismatches.append(
                f"code_eol_or_sep_mismatch: run={cfg.get('code', '')[:12]} local_raw={current_code[:12]} (matches POSIX+LF={posix_code[:12]})"
            )
        else:
            mismatches.append(
                f"code_mismatch: run={cfg.get('code', '')[:12]} expected={current_code[:12]}"
            )

    if expected_prompts is not None and digest(cfg.get("prompts")) != digest(expected_prompts):
        mismatches.append("prompts_mismatch")
    if expected_gallery_hash is not None and cfg.get("gallery_hash") != expected_gallery_hash:
        mismatches.append(
            f"gallery_hash_mismatch: run={str(cfg.get('gallery_hash'))[:12]} expected={expected_gallery_hash[:12]}"
        )

    # 1. Lock
    lock_ok = valid(root / "lock", "locked.json", files=LOCK_FILES)
    protocol_ok = False
    if (root / "lock/protocol_lock.json").is_file() and "keys" in cfg:
        protocol_ok = read(root / "lock/protocol_lock.json") == cfg["keys"]
    if not lock_ok:
        mismatches.append("lock_invalid")
    if not protocol_ok:
        mismatches.append("protocol_lock_mismatch")
    lock_stage = {
        "total": 1,
        "complete": int(lock_ok and protocol_ok),
        "pending": 0 if (root / "lock/locked.json").is_file() else 1,
        "corrupted": int((root / "lock/locked.json").is_file() and not (lock_ok and protocol_ok)),
    }
    shard_rows.append(
        {"stage": "lock", "id": "locked.json", "status": "complete" if lock_stage["complete"] else "corrupted", "detail": ""}
    )

    # 2. Index
    index_key = (cfg.get("keys") or {}).get("index")
    index_marker = root / "index/index.json"
    index_ok = bool(index_key) and valid(
        root / "index", "index.json", files=["gallery_ids.json", "embeddings.npy"], key=index_key
    )
    index_sha = file_hash(index_marker) if index_ok else None
    index_stage = {
        "total": 1,
        "complete": int(index_ok),
        "pending": int(not index_marker.exists()),
        "corrupted": int(index_marker.exists() and not index_ok),
    }
    shard_rows.append(
        {
            "stage": "index",
            "id": "index.json",
            "status": "complete" if index_ok else ("corrupted" if index_marker.exists() else "pending"),
            "detail": "" if index_ok else ("hash/key mismatch" if index_marker.exists() else "missing"),
        }
    )

    # 3. Evidence & Replay shards
    queries_path = root / "lock/queries.jsonl"
    queries = list(lines(queries_path)) if queries_path.is_file() else []
    shard_size = cfg.get("shard_size", 25)
    chunks = [
        (f"{i // shard_size:04d}", queries[i : i + shard_size])
        for i in range(0, len(queries), shard_size)
    ]
    ev_stage = {"total": len(chunks), "complete": 0, "pending": 0, "corrupted": 0}
    rp_stage = {"total": len(chunks), "complete": 0, "pending": 0, "corrupted": 0}
    for name, batch in chunks:
        ev_status, ev_detail = _check_evidence_shard(root, cfg, name, batch, index_sha)
        ev_stage[ev_status] += 1
        shard_rows.append({"stage": "evidence", "id": name, "status": ev_status, "detail": ev_detail})
        rp_status, rp_detail = _check_replay_shard(root, cfg, name, batch, ev_status)
        rp_stage[rp_status] += 1
        shard_rows.append({"stage": "replay", "id": name, "status": rp_status, "detail": rp_detail})

    pred_lock_ok = valid(
        root / "replay", "predictions_lock.json", config=digest(cfg)
    )
    if rp_stage["complete"] == rp_stage["total"] and rp_stage["total"] > 0 and not pred_lock_ok:
        shard_rows.append(
            {"stage": "replay", "id": "predictions_lock.json", "status": "pending", "detail": "run_methods needed to merge"}
        )

    # 4. Live blocks
    live_dir = root / "live"
    live_done = False
    live_blocks_complete = live_blocks_corrupted = 0
    if live_dir.is_dir():
        live_done = (live_dir / "done.json").is_file() and valid(live_dir, "done.json")
        for sub in sorted(live_dir.iterdir()):
            if sub.is_dir():
                if (sub / "block_done.json").is_file() and valid(
                    sub, "block_done.json", files=["times.jsonl"]
                ):
                    live_blocks_complete += 1
                    shard_rows.append({"stage": "live", "id": sub.name, "status": "complete", "detail": ""})
                else:
                    live_blocks_corrupted += 1
                    shard_rows.append(
                        {"stage": "live", "id": sub.name, "status": "corrupted", "detail": "incomplete block"}
                    )
    live_stage = {
        "total": max(1, live_blocks_complete + live_blocks_corrupted),
        "complete": live_blocks_complete if live_blocks_complete or live_done else 0,
        "pending": 0 if live_done else 1,
        "corrupted": live_blocks_corrupted,
        "done": live_done,
    }

    # 5. Evaluation & Report
    scores_ok = (root / "replay/predictions_lock.json").is_file() and valid(
        root / "replay",
        "scores_lock.json",
        files=["scored.jsonl"],
        prediction_lock=file_hash(root / "replay/predictions_lock.json"),
    )
    report_ok = (root / "report/report_done.json").is_file() and valid(root / "report", "report_done.json")
    eval_stage = {"total": 1, "complete": int(scores_ok), "pending": int(not scores_ok), "corrupted": 0}
    report_stage = {"total": 1, "complete": int(report_ok), "pending": int(not report_ok), "corrupted": 0}

    if not lock_stage["complete"]:
        next_stage = "lock_error"
    elif not index_stage["complete"]:
        next_stage = "evidence"
    elif ev_stage["pending"] or ev_stage["corrupted"]:
        next_stage = "evidence"
    elif rp_stage["pending"] or rp_stage["corrupted"] or not pred_lock_ok:
        next_stage = "replay"
    elif not scores_ok:
        next_stage = "evaluation"
    elif not live_done:
        next_stage = "live"
    elif not report_ok:
        next_stage = "export"
    else:
        next_stage = "done"

    return {
        "run_dir": str(root),
        "run_name": root.name,
        "dataset": cfg.get("dataset"),
        "mode": cfg.get("mode"),
        "split": cfg.get("split"),
        "version": cfg.get("version"),
        "code": cfg.get("code"),
        "protocol": cfg.get("protocol"),
        "n_queries": len(queries),
        "n_methods": len(cfg.get("methods", [])),
        "shard_size": shard_size,
        "expected_predictions": expected_prediction_count(cfg, len(queries)),
        "predictions_locked": pred_lock_ok,
        "compatible": len(mismatches) == 0,
        "mismatches": mismatches,
        "next_stage": next_stage,
        "stages": {
            "lock": lock_stage,
            "index": index_stage,
            "evidence": ev_stage,
            "replay": rp_stage,
            "live": live_stage,
            "evaluation": eval_stage,
            "report": report_stage,
        },
        "shards": shard_rows,
    }


def format_audit_table(audit_result: dict) -> str:
    lines_out = [
        f"Run: {audit_result['run_name']}",
        f"Dataset: {audit_result['dataset']} | Mode: {audit_result['mode']} | Version: {audit_result['version']}",
        f"Queries: {audit_result['n_queries']} | Methods: {audit_result['n_methods']} | Expected predictions: {audit_result['expected_predictions']}",
        f"Compatible: {audit_result['compatible']} | Next stage: {audit_result['next_stage']}",
    ]
    if audit_result["mismatches"]:
        lines_out.append("Mismatches:")
        for item in audit_result["mismatches"]:
            lines_out.append(f"  - {item}")
    lines_out.append("")
    lines_out.append(f"{'Stage':<12} {'Total':>6} {'Complete':>9} {'Pending':>8} {'Corrupted':>10}")
    lines_out.append("-" * 49)
    for stage_name in ("lock", "index", "evidence", "replay", "live", "evaluation", "report"):
        s = audit_result["stages"][stage_name]
        lines_out.append(
            f"{stage_name:<12} {s['total']:>6} {s['complete']:>9} {s['pending']:>8} {s['corrupted']:>10}"
        )
    return "\n".join(lines_out)


def write_audit_artifacts(audit_result: dict, out_dir: Path | str) -> tuple[Path, Path]:
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    status_data = {k: v for k, v in audit_result.items() if k != "shards"}
    status_path = dest / "resume_status.json"
    csv_path = dest / "resume_audit.csv"
    save(status_path, status_data)
    table(csv_path, audit_result["shards"], ["stage", "id", "status", "detail"])
    return status_path, csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_disc = sub.add_parser("discover")
    p_disc.add_argument("roots", nargs="+")
    p_aud = sub.add_parser("audit")
    p_aud.add_argument("run_dir")
    p_aud.add_argument("--out")
    args = parser.parse_args()
    if args.cmd == "discover":
        print(json.dumps(discover_runs(args.roots), ensure_ascii=False, indent=2))
    else:
        res = audit_run(args.run_dir)
        print(format_audit_table(res))
        if args.out:
            write_audit_artifacts(res, args.out)


if __name__ == "__main__":
    main()
