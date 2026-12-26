"""Read-only V6.1 cache loading, ID-keyed manifests, atomic shard merge, and rolling checkpoint ZIPs."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from zscir.common import atomic, digest, read, save


class ManifestMismatchError(ValueError):
    """Raised when attempting to resume or merge incompatible run artifacts."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def build_run_dir(out_root: Path | str, dataset: str, split: str, policy: str, run_id: str) -> Path:
    """Return canonical directory layout: `<out_root>/<dataset>/<split>/<policy>/<run_id>`."""
    return Path(out_root) / str(dataset) / str(split) / str(policy) / str(run_id)


def compute_query_ids_hash(queries: list[dict[str, Any]]) -> str:
    """Hash sorted `(id, reference)` pairs so overlapping IDs across splits (e.g. CIRCO val vs test) never collide."""
    pairs = sorted((str(q["id"]), str(q["reference"])) for q in queries)
    return digest(pairs)


def load_jsonl_by_id(path: Path | str) -> dict[str, dict[str, Any]]:
    """Read a JSONL file strictly keyed by `str(rec['id'])`, ignoring trailing truncated lines."""
    p = Path(path)
    if not p.is_file():
        return {}
    out: dict[str, dict[str, Any]] = {}
    with p.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if not isinstance(rec, dict) or "id" not in rec:
                continue
            out[str(rec["id"])] = rec
    return out


def append_jsonl_atomic_line(path: Path | str, rec: dict[str, Any]) -> None:
    """Append a single flushed JSONL line (safe per-query checkpoint inside a single worker)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"
    with p.open("a", encoding="utf-8", newline="\n") as f:
        f.write(line)
        f.flush()
        os.fsync(f.fileno())


def load_stage2_pools_npz(path: Path | str) -> tuple[dict[str, list[str]], dict[str, dict[str, float]]]:
    """Read-only loader for `stage2_pools.npz` keyed by `query_id`."""
    data = np.load(Path(path), allow_pickle=False)
    try:
        qids = [str(x) for x in data["qids"].tolist()]
        if len(set(qids)) != len(qids):
            raise ValueError(f"Duplicate query IDs in {path}")
        pools: dict[str, list[str]] = {}
        sr_maps: dict[str, dict[str, float]] = {}
        for qid in qids:
            pids = [str(x) for x in data[f"ids_{qid}"].tolist()]
            sr_vals = data[f"sr_{qid}"].astype(np.float64).tolist()
            if len(pids) != len(sr_vals):
                raise ValueError(f"Mismatched pool/score length for query {qid} in {path}")
            pools[qid] = pids
            sr_maps[qid] = {cid: float(s) for cid, s in zip(pids, sr_vals)}
        return pools, sr_maps
    finally:
        data.close()


def load_stage2_full_orders_npz(path: Path | str) -> dict[str, list[str]]:
    """Read-only loader for full reference-free Stage 2 orders (`full_<qid>`, falling back to `ids_<qid>`)."""
    data = np.load(Path(path), allow_pickle=False)
    try:
        qids = [str(x) for x in data["qids"].tolist()]
        if len(set(qids)) != len(qids):
            raise ValueError(f"Duplicate query IDs in {path}")
        orders: dict[str, list[str]] = {}
        files = set(data.files)
        for qid in qids:
            full_key = f"full_{qid}"
            if full_key in files:
                orders[qid] = [str(x) for x in data[full_key].tolist()]
            else:
                orders[qid] = [str(x) for x in data[f"ids_{qid}"].tolist()]
        return orders
    finally:
        data.close()


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"Corrupt ZIP member detected: {bad!r} in {zip_path}")
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts or ":" in Path(name).parts[0]:
                raise ValueError(f"Unsafe path in ZIP: {info.filename!r}")
            target = (dest_dir / name).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"ZIP slip path rejected: {info.filename!r}")
        for info in zf.infolist():
            if info.is_dir():
                continue
            target = dest_dir / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)


def _load_v61_cache_dir(
    root: Path,
    source_label: Path,
    *,
    expected_queries: int,
    expected_s3_scores: int,
    strict: bool,
) -> dict[str, Any]:
    stage2_path = root / "stage2_pools.npz"
    stage3_path = root / "stage3_global_logits.jsonl"
    l2_k50_path = root / "lever2_expansion_logits_k50.jsonl"
    l2_k80_path = root / "lever2_expansion_logits.jsonl"

    missing = [p.name for p in (stage2_path, stage3_path, l2_k50_path, l2_k80_path) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required V6.1 cache files in {source_label}: {', '.join(missing)}")

    pools, sr_maps = load_stage2_pools_npz(stage2_path)
    stage3_map = load_jsonl_by_id(stage3_path)
    lever2_k50_map = load_jsonl_by_id(l2_k50_path)
    lever2_k80_map = load_jsonl_by_id(l2_k80_path)
    stage1_map = load_jsonl_by_id(root / "stage1_hypotheses.jsonl")

    s3_total_scores = sum(len((rec.get("logits") or {})) for rec in stage3_map.values())
    if strict:
        if len(pools) != expected_queries:
            raise ValueError(f"Expected {expected_queries} unique Stage 2 query IDs, got {len(pools)}")
        if len(stage3_map) != expected_queries:
            raise ValueError(f"Expected {expected_queries} Stage 3 records, got {len(stage3_map)}")
        if s3_total_scores != expected_s3_scores:
            raise ValueError(f"Expected {expected_s3_scores} Stage 3 scores, got {s3_total_scores}")
        missing_k50 = sorted(set(pools) - set(lever2_k50_map))
        missing_k80 = sorted(set(pools) - set(lever2_k80_map))
        if missing_k50:
            raise ValueError(
                f"Missing {len(missing_k50)} K50 Lever 2 expansion records, e.g. {missing_k50[:5]}"
            )
        if missing_k80:
            raise ValueError(
                f"Missing {len(missing_k80)} K80 Lever 2 expansion records, e.g. {missing_k80[:5]}"
            )

    return {
        "cache_dir": source_label,
        "val_rows": read(root.parent / "circo/annotations/val.json")
        if (root.parent / "circo/annotations/val.json").is_file() else None,
        "pools": pools,
        "sr_maps": sr_maps,
        "stage1_map": stage1_map,
        "stage3_map": stage3_map,
        "lever2_k50_map": lever2_k50_map,
        "lever2_k80_map": lever2_k80_map,
        "stage3_score_count": s3_total_scores,
    }


def load_v61_cache(
    cache_dir: Path | str,
    *,
    expected_queries: int = 220,
    expected_s3_scores: int = 17600,
    strict: bool = True,
) -> dict[str, Any]:
    """Read-only loader for V6.1 cache directory OR `.zip` archive (`stage2_pools.npz` + JSONL logits)."""
    source = Path(cache_dir)
    if source.is_file() and source.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="vare_v7_cache_") as tmp:
            tmp_root = Path(tmp)
            _safe_extract_zip(source, tmp_root)
            candidates = sorted(tmp_root.rglob("stage2_pools.npz"))
            if not candidates:
                raise FileNotFoundError(f"stage2_pools.npz not found inside V6.1 cache ZIP: {source}")
            return _load_v61_cache_dir(
                candidates[0].parent,
                source,
                expected_queries=expected_queries,
                expected_s3_scores=expected_s3_scores,
                strict=strict,
            )
    if not source.is_dir():
        raise FileNotFoundError(f"V6.1 cache directory or ZIP not found: {source}")
    return _load_v61_cache_dir(
        source,
        source,
        expected_queries=expected_queries,
        expected_s3_scores=expected_s3_scores,
        strict=strict,
    )


def _merge_record(stage_name: str, existing: dict[str, Any] | None, incoming: dict[str, Any]) -> dict[str, Any]:
    if existing is None or stage_name != "stage3_global_logits":
        return incoming
    merged = dict(existing)
    for k, v in incoming.items():
        if k != "logits":
            merged[k] = v
    logits = dict(existing.get("logits") or {})
    logits.update(incoming.get("logits") or {})
    merged["logits"] = logits
    return merged


def merge_stage_shards(
    canonical: Path | str,
    shard_dir: Path | str,
    stage_name: str,
    *,
    expected_qids: list[str] | set[str] | None = None,
    require_complete: bool = False,
    remove_shards: bool = True,
) -> dict[str, dict[str, Any]]:
    """Atomically merge `stage_name_rank*.jsonl` shards into `canonical` with zero duplicate IDs."""
    canon_path = Path(canonical)
    s_dir = Path(shard_dir)
    merged = load_jsonl_by_id(canon_path)
    shard_files = sorted(s_dir.glob(f"{stage_name}_rank*.jsonl")) if s_dir.is_dir() else []
    for sf in shard_files:
        for qid, rec in load_jsonl_by_id(sf).items():
            merged[qid] = _merge_record(stage_name, merged.get(qid), rec)

    if merged:
        with atomic(canon_path) as f:
            for qid in sorted(merged):
                f.write(json.dumps(merged[qid], ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")

    if remove_shards:
        for sf in shard_files:
            sf.unlink(missing_ok=True)

    if expected_qids is not None:
        exp = {str(q) for q in expected_qids}
        if require_complete:
            missing = sorted(exp - set(merged))
            if missing:
                raise ValueError(
                    f"Incomplete shard merge for {stage_name}: missing {len(missing)} IDs, e.g. {missing[:5]}"
                )
    return merged


def build_manifest(
    dataset: str,
    split: str,
    policy: str,
    run_id: str,
    queries: list[dict[str, Any]],
    cfg: dict[str, Any],
    config_hash: str,
    prompt_hash: str,
    *,
    status: str = "running",
    done_count: int = 0,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    now = utc_now_iso()
    manifest: dict[str, Any] = {
        "schema": "vare-v7-manifest",
        "dataset": str(dataset),
        "split": str(split),
        "policy": str(policy),
        "run_id": str(run_id),
        "query_count": len(queries),
        "query_ids_hash": compute_query_ids_hash(queries),
        "clip_model": cfg.get("clip_model"),
        "clip_revision": cfg.get("clip_revision"),
        "vlm_model": cfg.get("vlm_model"),
        "vlm_revision": cfg.get("vlm_revision"),
        "prompt_hash": str(prompt_hash),
        "config_hash": str(config_hash),
        "status": str(status),
        "done_count": int(done_count),
        "created_at": now,
        "updated_at": now,
    }
    if extra:
        manifest.update(extra)
    return manifest


def write_manifest(run_dir: Path | str, manifest: dict[str, Any]) -> Path:
    manifest = dict(manifest)
    manifest["updated_at"] = utc_now_iso()
    path = Path(run_dir) / "manifest.json"
    save(path, manifest)
    return path


_MANIFEST_IDENTITY_FIELDS: tuple[str, ...] = (
    "dataset",
    "split",
    "query_ids_hash",
    "clip_revision",
    "vlm_revision",
    "prompt_hash",
    "config_hash",
)


def validate_manifest(
    run_dir: Path | str,
    expected_manifest: dict[str, Any],
    *,
    queries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate an existing run directory's manifest and optional per-query reference IDs."""
    m_path = Path(run_dir) / "manifest.json"
    if not m_path.is_file():
        raise ManifestMismatchError(f"Missing manifest.json in {run_dir}")
    actual = read(m_path)
    mismatches = []
    for field in _MANIFEST_IDENTITY_FIELDS:
        if actual.get(field) != expected_manifest.get(field):
            mismatches.append(f"{field}: found={actual.get(field)!r} expected={expected_manifest.get(field)!r}")
    if mismatches:
        raise ManifestMismatchError(
            "Manifest mismatch; refusing to resume/mix incompatible cache: " + "; ".join(mismatches)
        )
    if queries is not None:
        per_q_path = Path(run_dir) / "per_query.jsonl"
        if per_q_path.is_file():
            ref_by_id = {str(q["id"]): str(q["reference"]) for q in queries}
            for qid, rec in load_jsonl_by_id(per_q_path).items():
                if qid not in ref_by_id:
                    raise ManifestMismatchError(f"Unexpected query_id {qid!r} in {per_q_path}")
                rec_ref = rec.get("reference_id")
                if rec_ref is not None and str(rec_ref) != ref_by_id[qid]:
                    raise ManifestMismatchError(
                        f"Reference mismatch for query_id {qid!r}: found={rec_ref!r} expected={ref_by_id[qid]!r}"
                    )
    return actual


class CheckpointZipper:
    """Atomic rolling checkpoint ZIP writer and verified restorer for Kaggle 12h sessions."""

    def __init__(self, zip_dir: Path | str):
        self.zip_dir = Path(zip_dir)
        self.zip_dir.mkdir(parents=True, exist_ok=True)

    def pack_checkpoint_zip(
        self,
        run_dir: Path | str,
        filename: str,
        *,
        include_index: bool = False,
        extra_dirs: list[tuple[str, Path]] | None = None,
    ) -> Path:
        """Write `<zip_dir>/<filename>` atomically via `.tmp.zip` + `testzip()` + `os.replace()`."""
        src_dir = Path(run_dir)
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Run directory does not exist: {src_dir}")
        final_path = self.zip_dir / filename
        tmp_path = self.zip_dir / f"{filename}.tmp.zip"
        tmp_path.unlink(missing_ok=True)

        try:
            with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(src_dir.rglob("*")):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(src_dir)
                    if p.name.endswith(".tmp") or p.name.endswith(".tmp.zip"):
                        continue
                    if not include_index and rel.parts and rel.parts[0] == "index" and p.suffix == ".npy":
                        continue
                    if rel.parts[0] == ".shards" and p.suffix == ".jsonl":
                        # Snapshot a bounded prefix. An in-flight final line is retried on resume.
                        with p.open("rb") as stream:
                            buf = stream.read(os.fstat(stream.fileno()).st_size)
                        zf.writestr(rel.as_posix(), buf[:buf.rfind(b"\n") + 1])
                    else:
                        zf.write(p, arcname=rel.as_posix())
                if extra_dirs:
                    for prefix, extra_root in extra_dirs:
                        er = Path(extra_root)
                        if not er.is_dir():
                            continue
                        for p in sorted(er.rglob("*")):
                            if not p.is_file():
                                continue
                            rel = p.relative_to(er)
                            if p.name.endswith(".tmp") or p.name.endswith(".tmp.zip"):
                                continue
                            if not include_index and rel.parts and rel.parts[0] == "index" and p.suffix == ".npy":
                                continue
                            zf.write(p, arcname=f"{prefix}/{rel.as_posix()}")

            with zipfile.ZipFile(tmp_path, mode="r") as check_zf:
                bad_member = check_zf.testzip()
                if bad_member is not None:
                    raise zipfile.BadZipFile(f"Corrupt ZIP member detected: {bad_member}")

            os.replace(tmp_path, final_path)
            return final_path
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    def pack_index_zip(self, index_dir: Path | str, dataset: str) -> Path:
        """Atomically archive `<dataset>_clip_index.zip` (`gallery_ids.json` + `embeddings.npy`)."""
        idx_dir = Path(index_dir)
        final_path = self.zip_dir / f"{dataset}_clip_index.zip"
        tmp_path = self.zip_dir / f"{dataset}_clip_index.zip.tmp.zip"
        tmp_path.unlink(missing_ok=True)

        files = [fn for fn in ("gallery_ids.json", "embeddings.npy", "hubness.npy") if (idx_dir / fn).is_file()]
        if "gallery_ids.json" not in files or "embeddings.npy" not in files:
            raise FileNotFoundError(f"Index directory missing gallery_ids.json or embeddings.npy: {idx_dir}")
        try:
            with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
                for fn in files:
                    zf.write(idx_dir / fn, arcname=fn)
            with zipfile.ZipFile(tmp_path, mode="r") as check_zf:
                bad_member = check_zf.testzip()
                if bad_member is not None:
                    raise zipfile.BadZipFile(f"Corrupt index ZIP member detected: {bad_member}")
            os.replace(tmp_path, final_path)
            return final_path
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


def restore_from_checkpoint_zip(
    zip_path: Path | str,
    target_run_dir: Path | str,
    expected_manifest: dict[str, Any] | None = None,
    *,
    queries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Safely extract a checkpoint ZIP into `target_run_dir` and validate its manifest."""
    zp = Path(zip_path)
    if not zp.is_file():
        raise FileNotFoundError(f"Checkpoint ZIP not found: {zp}")
    dest = Path(target_run_dir)
    dest.mkdir(parents=True, exist_ok=True)
    dest_resolved = dest.resolve()

    with zipfile.ZipFile(zp, mode="r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise zipfile.BadZipFile(f"Checkpoint ZIP is corrupt at member {bad!r}: {zp}")
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts or ":" in Path(name).parts[0]:
                raise ValueError(f"Unsafe path in checkpoint ZIP: {info.filename!r}")
            target = (dest / name).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"ZIP slip path rejected: {info.filename!r}")

        # Validate manifest BEFORE overwriting existing files in target_run_dir.
        if expected_manifest is not None:
            if "manifest.json" not in zf.namelist():
                raise ManifestMismatchError(f"Checkpoint ZIP missing manifest.json: {zp}")
            actual = json.loads(zf.read("manifest.json").decode("utf-8"))
            mismatches = [
                f"{field}: found={actual.get(field)!r} expected={expected_manifest.get(field)!r}"
                for field in _MANIFEST_IDENTITY_FIELDS
                if actual.get(field) != expected_manifest.get(field)
            ]
            if mismatches:
                raise ManifestMismatchError(
                    "Checkpoint ZIP manifest mismatch; refusing to restore: " + "; ".join(mismatches)
                )

        for info in zf.infolist():
            if info.is_dir():
                continue
            target = dest / info.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as out:
                shutil.copyfileobj(src, out)

    if expected_manifest is not None:
        return validate_manifest(dest, expected_manifest, queries=queries)
    m_path = dest / "manifest.json"
    return read(m_path) if m_path.is_file() else {}
