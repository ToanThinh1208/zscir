"""Stage 2 retrieval wrapper preserving V6.1 3-branch CLIP + SLERP + RRF order and tie-breaking."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

from cer.index import compute_i2i_hubness, resolve_or_build_index
from cer.retrieval import retrieve_role_multivector
from zscir.common import atomic

from .cache import CheckpointZipper


def _augment_fashioniq_hyp(hyp: dict[str, Any], instruction: str | None) -> dict[str, Any]:
    """Optional opt-in: append split FashionIQ captions as positive phrases for LogSumExp/SLERP."""
    if not instruction or " and " not in instruction:
        return hyp
    parts = [p.strip() for p in instruction.split(" and ") if p.strip()]
    if len(parts) < 2:
        return hyp
    out = dict(hyp)
    positives = list(hyp.get("positives") or [hyp["q_core"]])
    for p in parts:
        if p not in positives:
            positives.append(p)
    out["positives"] = positives
    return out


def retrieve_query(
    pool_ids: list[str],
    vectors: np.ndarray,
    lookup: dict[str, int],
    ref_id: str,
    hyp: dict[str, Any],
    encode_texts: Callable[[list[str]], np.ndarray],
    cfg: dict[str, Any],
    *,
    hubness: np.ndarray | None = None,
    instruction: str | None = None,
    group: str | None = None,
    full_order_max_len: int = 10000,
) -> dict[str, Any]:
    """Wrap `cer.retrieval.retrieve_role_multivector` keeping exact Top-200 parity with V6.1."""
    pool_save_k = int(cfg.get("pool_save_k", 200))
    use_fiq_split = bool(cfg.get("fashioniq_multi_caption_r1", False)) and group in (
        "dress",
        "shirt",
        "toptee",
    )
    eff_hyp = _augment_fashioniq_hyp(hyp, instruction) if use_fiq_split else hyp

    preserve_full = bool(cfg.get("preserve_full_ranking", True))
    cand_count = sum(1 for cid in pool_ids if cid != ref_id)
    want_full = preserve_full and pool_save_k < cand_count <= full_order_max_len

    eff_cfg = dict(cfg)
    if want_full:
        eff_cfg["pool_save_k"] = cand_count

    res = retrieve_role_multivector(
        pool_ids,
        vectors,
        lookup,
        ref_id,
        eff_hyp,
        encode_texts,
        eff_cfg,
        hubness=hubness,
        instruction=instruction,
    )

    if want_full:
        full_order = list(res["pool_ids"])
        top_ids = full_order[:pool_save_k]
        res["full_order"] = full_order
        res["pool_ids"] = top_ids
        res["s_r"] = {cid: res["s_r"][cid] for cid in top_ids}
        res["s_global"] = {cid: res["s_global"][cid] for cid in top_ids}
        res["s_slerp"] = {cid: res["s_slerp"][cid] for cid in top_ids}
        if res.get("s_role"):
            res["s_role"] = {cid: res["s_role"][cid] for cid in top_ids if cid in res["s_role"]}
        if "s_r1" in res:
            res["s_r1"] = {cid: res["s_r1"][cid] for cid in top_ids}
    else:
        res["full_order"] = list(res["pool_ids"])
    return res


def resolve_or_build_v7_index(
    ds,
    data_dir: Path | str,
    index_dir: Path | str,
    cfg: dict[str, Any],
    *,
    prev_index_dirs: list[Path] | None = None,
    gpus: list[int] | None = None,
    zip_dir: Path | str | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray | None]:
    """Reuse or build the OpenCLIP ViT-B/32 index and optionally archive `<dataset>_clip_index.zip`."""
    idx_dir = Path(index_dir)
    gallery_ids, vectors = resolve_or_build_index(
        ds,
        Path(data_dir),
        idx_dir,
        cfg,
        prev_index_dirs=prev_index_dirs,
        gpus=gpus,
    )
    hubness: np.ndarray | None = None
    if float(cfg.get("hubness_gamma", 0.0)) > 0.0:
        hubness = compute_i2i_hubness(
            vectors,
            k=int(cfg.get("hubness_k", 20)),
            cache_path=idx_dir / "hubness.npy",
            sample_size=int(cfg.get("hubness_sample_size", 4096)),
            seed=int(cfg.get("seed", 17)),
        )
    if zip_dir is not None:
        zipper = CheckpointZipper(zip_dir)
        # CIRR train, dev and test1 have different galleries.
        tag = f"{ds.name}_{ds.split}" if ds.name == "cirr" else ds.name
        idx_zip = zipper.zip_dir / f"{tag}_clip_index.zip"
        if not idx_zip.is_file() or any(
            (idx_dir / name).stat().st_mtime_ns > idx_zip.stat().st_mtime_ns
            for name in ("gallery_ids.json", "embeddings.npy")
        ):
            zipper.pack_index_zip(idx_dir, tag)
    return gallery_ids, vectors, hubness


def run_stage2_v7(
    ds,
    queries: list[dict[str, Any]],
    gallery_ids: list[str],
    vectors: np.ndarray,
    hubness: np.ndarray | None,
    stage1_map: dict[str, dict[str, Any]],
    out_npz: Path | str,
    cfg: dict[str, Any],
    *,
    encode_texts: Callable[[list[str]], np.ndarray] | None = None,
) -> tuple[dict[str, list[str]], dict[str, dict[str, float]], dict[str, list[str]]]:
    """Compute and atomically save Stage 2 Top-200 pools (plus `full_<qid>` when enabled for small/mid galleries)."""
    if encode_texts is None:
        from cer.run import _make_clip_text_encoder

        encode_texts = _make_clip_text_encoder(cfg)

    lookup = {iid: idx for idx, iid in enumerate(gallery_ids)}
    t0 = perf_counter()
    save_dict: dict[str, np.ndarray] = {}
    pools: dict[str, list[str]] = {}
    sr_maps: dict[str, dict[str, float]] = {}
    full_orders: dict[str, list[str]] = {}
    valid_qids: list[str] = []

    for idx, q in enumerate(queries, start=1):
        qid = str(q["id"])
        if qid not in stage1_map:
            continue
        hyp = stage1_map[qid]
        q_pool = ds.pool(q)
        res = retrieve_query(
            q_pool,
            vectors,
            lookup,
            q["reference"],
            hyp,
            encode_texts,
            cfg,
            hubness=hubness,
            instruction=q["instruction"],
            group=q.get("group"),
        )
        valid_qids.append(qid)
        pools[qid] = res["pool_ids"]
        sr_maps[qid] = res["s_r"]
        save_dict[f"ids_{qid}"] = np.asarray(res["pool_ids"])
        save_dict[f"sr_{qid}"] = np.asarray([res["s_r"][c] for c in res["pool_ids"]], dtype=np.float32)
        if len(res["full_order"]) > len(res["pool_ids"]):
            full_orders[qid] = res["full_order"]
            save_dict[f"full_{qid}"] = np.asarray(res["full_order"])
        if idx % 50 == 0 or idx == len(queries):
            print(f"[vare_v7:stage2] {idx}/{len(queries)} ({perf_counter() - t0:.1f}s)", flush=True)

    save_dict["qids"] = np.asarray(valid_qids)
    out_p = Path(out_npz)
    with atomic(out_p, binary=True) as f:
        np.savez_compressed(f, **save_dict)
    print(f"[vare_v7:stage2] Saved {len(valid_qids)} pools -> {out_p} ({perf_counter() - t0:.1f}s)", flush=True)
    return pools, sr_maps, full_orders
