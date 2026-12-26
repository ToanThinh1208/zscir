"""Fast, leak-free OpenCLIP index reuse, DataLoader builder, and gallery hubness norm.

Avoids `zscir.data.validate_images()` (which decoded 123k COCO images serially for 3.26h).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from zscir.common import atomic, read, save


def fast_validate_queries(ds) -> None:
    """Verify every query reference image path exists (<0.1s vs 3.26h full decode)."""
    missing = [q["reference"] for q in ds.queries if not ds.gallery[q["reference"]].path.is_file()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing reference images, e.g. {missing[:5]}")


def find_existing_index(gallery_ids: list[str], search_dirs: list[Path]) -> tuple[Path, Path] | None:
    """Find a matching `gallery_ids.json` + `embeddings.npy` pair in `search_dirs`."""
    target_set = set(gallery_ids)
    target_len = len(gallery_ids)
    visited: set[Path] = set()

    def _check_pair(ids_path: Path, emb_path: Path) -> bool:
        if not ids_path.is_file() or not emb_path.is_file():
            return False
        try:
            saved_ids = read(ids_path)
            if not isinstance(saved_ids, list) or len(saved_ids) != target_len:
                return False
            if saved_ids != gallery_ids and set(saved_ids) != target_set:
                return False
            arr = np.load(emb_path, mmap_mode="r", allow_pickle=False)
            return arr.ndim == 2 and arr.shape[0] == target_len
        except Exception:
            return False

    for base in search_dirs:
        if not base:
            continue
        base_p = Path(base)
        if not base_p.exists():
            continue
        # Check direct folder first, then common ZSCIR run layouts, then bounded walk
        candidates = [
            (base_p / "gallery_ids.json", base_p / "embeddings.npy"),
            (base_p / "index" / "gallery_ids.json", base_p / "index" / "embeddings.npy"),
        ]
        for ids_p, emb_p in candidates:
            if _check_pair(ids_p, emb_p):
                return ids_p, emb_p
        for ids_p in base_p.rglob("gallery_ids.json"):
            resolved = ids_p.resolve()
            if resolved in visited:
                continue
            visited.add(resolved)
            emb_p = ids_p.parent / "embeddings.npy"
            if _check_pair(ids_p, emb_p):
                return ids_p, emb_p
    return None


def _load_aligned_index(ids_path: Path, emb_path: Path, gallery_ids: list[str]) -> np.ndarray:
    saved_ids = read(ids_path)
    arr = np.load(emb_path, allow_pickle=False)
    if saved_ids == gallery_ids:
        return np.asarray(arr, dtype=np.float32)
    pos = {iid: idx for idx, iid in enumerate(saved_ids)}
    perm = np.fromiter((pos[iid] for iid in gallery_ids), dtype=np.int64, count=len(gallery_ids))
    return np.asarray(arr[perm], dtype=np.float32)


def compute_i2i_hubness(
    vectors: np.ndarray,
    k: int = 20,
    cache_path: Path | None = None,
    sample_size: int = 4096,
    seed: int = 17,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Compute centered, leak-free gallery-to-gallery kNN hubness scores.

    For each gallery vector x, computes the mean of its top-k cosine similarities
    against a deterministic random anchor sample of gallery vectors, then subtracts
    the global mean so the adjustment has zero net bias.
    """
    n = vectors.shape[0]
    if cache_path is not None and Path(cache_path).is_file():
        cached = np.load(cache_path, allow_pickle=False)
        if cached.shape == (n,):
            return np.asarray(cached, dtype=np.float32)

    if n <= 1:
        hub = np.zeros(n, dtype=np.float32)
        if cache_path is not None:
            with atomic(cache_path, binary=True) as f:
                np.save(f, hub)
        return hub

    vecs = np.asarray(vectors, dtype=np.float32)
    m = min(int(sample_size), n)
    rng = np.random.default_rng(seed)
    if m == n:
        anchors = vecs
        self_mask_indices = None
    else:
        anchor_idx = np.sort(rng.choice(n, size=m, replace=False))
        anchors = vecs[anchor_idx]
        self_mask_indices = {int(gid): col for col, gid in enumerate(anchor_idx)}

    k_eff = max(1, min(int(k), m - (1 if m == n else 0)))
    raw = np.empty(n, dtype=np.float32)
    for start in range(0, n, chunk_size):
        end = min(n, start + chunk_size)
        sim = vecs[start:end] @ anchors.T  # (b, m)
        if self_mask_indices is None:
            rows = np.arange(end - start)
            cols = np.arange(start, end)
            sim[rows, cols] = -2.0
        else:
            for r in range(end - start):
                col = self_mask_indices.get(start + r)
                if col is not None:
                    sim[r, col] = -2.0
        if k_eff < m:
            topk = np.partition(sim, m - k_eff, axis=1)[:, -k_eff:]
        else:
            topk = sim
        raw[start:end] = topk.mean(axis=1)

    hub = (raw - float(raw.mean())).astype(np.float32)
    if cache_path is not None:
        with atomic(cache_path, binary=True) as f:
            np.save(f, hub)
    return hub


def _load_openclip(cfg: dict, device: str):
    import open_clip
    from huggingface_hub import hf_hub_download

    tag = open_clip.get_pretrained_cfg(cfg["clip_model"], cfg["clip_pretrained"])
    checkpoint = hf_hub_download(
        cfg["clip_repo"], "open_clip_model.safetensors", revision=cfg["clip_revision"]
    )
    model, _, transform = open_clip.create_model_and_transforms(
        cfg["clip_model"],
        pretrained=checkpoint,
        device=device,
        image_mean=tag["mean"],
        image_std=tag["std"],
        image_interpolation=tag["interpolation"],
        image_resize_mode=tag["resize_mode"],
    )
    model = model.eval().requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(cfg["clip_model"])
    return model, transform, tokenizer


def build_index_worker(
    items_file: Path,
    data_dir: Path,
    dataset: str,
    mode: str,
    seed: int,
    cfg_file: Path,
    out_npy: Path,
) -> None:
    """Encode a contiguous slice of gallery images using parallel DataLoader workers."""
    import torch
    from torch.utils.data import DataLoader, Dataset
    from zscir import data

    cfg = read(cfg_file)
    items = read(items_file)
    ds = data.load_dataset(dataset, data_dir, mode, seed)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    model, transform, _ = _load_openclip(cfg, device)

    class _GalleryDataset(Dataset):
        def __init__(self, ids):
            self.ids = ids

        def __len__(self):
            return len(self.ids)

        def __getitem__(self, idx):
            spec = ds.gallery[self.ids[idx]]
            return transform(spec.open())

    batch_size = int(cfg.get("clip_index_batch", 256))
    num_workers = min(4, max(2, (os.cpu_count() or 2) // 2))
    loader = DataLoader(
        _GalleryDataset(items),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        prefetch_factor=2,
        pin_memory=(device.startswith("cuda")),
    )

    blocks = []
    start = perf_counter()
    done = 0
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            if device.startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    feats = model.encode_image(batch)
            else:
                feats = model.encode_image(batch)
            feats = feats.float()
            feats = feats / feats.norm(dim=-1, keepdim=True).clamp_min(1e-12)
            blocks.append(feats.cpu().numpy())
            done += len(batch)
            if done % (batch_size * 20) == 0 or done == len(items):
                dt = max(1e-6, perf_counter() - start)
                print(f"[cer:index] {done}/{len(items)} ({done / dt:.0f} img/s)", flush=True)

    arr = np.concatenate(blocks, axis=0).astype(np.float32)
    with atomic(out_npy, binary=True) as f:
        np.save(f, arr)


def resolve_or_build_index(
    ds,
    data_dir: Path,
    cache_dir: Path,
    cfg: dict,
    *,
    prev_index_dirs: list[Path] | None = None,
    gpus: list[int] | None = None,
) -> tuple[list[str], np.ndarray]:
    """Reuse an existing matching OpenCLIP index or build one in parallel with DataLoader."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    gallery_ids = sorted(ds.gallery)

    search_dirs: list[Path] = [cache_dir]
    if prev_index_dirs:
        search_dirs.extend(Path(p) for p in prev_index_dirs if p)

    found = find_existing_index(gallery_ids, search_dirs)
    if found is not None:
        ids_p, emb_p = found
        print(f"[cer:index] Reusing existing index: {emb_p}", flush=True)
        vectors = _load_aligned_index(ids_p, emb_p, gallery_ids)
        # Workers reopen the local index, so publish the aligned pair before dispatch.
        if ids_p.parent.resolve() != cache_dir.resolve() or read(ids_p) != gallery_ids:
            local_ids = cache_dir / "gallery_ids.json"
            local_ids.unlink(missing_ok=True)
            with atomic(cache_dir / "embeddings.npy", binary=True) as stream:
                np.save(stream, vectors, allow_pickle=False)
            save(local_ids, gallery_ids)
        return gallery_ids, vectors

    if gpus is None:
        from zscir import parallel

        gpus = parallel.gpu_indices()

    tmp_dir = cache_dir / ".tmp_index"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    cfg_file = tmp_dir / "cfg.json"
    save(cfg_file, cfg)

    n = len(gallery_ids)
    n_gpu = max(1, len(gpus))
    step = (n + n_gpu - 1) // n_gpu
    procs = []
    part_files: list[Path] = []
    item_files: list[Path] = []
    t0 = perf_counter()

    try:
        for rank, gpu in enumerate(gpus):
            chunk = gallery_ids[rank * step : (rank + 1) * step]
            if not chunk:
                continue
            items_f = tmp_dir / f"items_{rank}.json"
            out_f = tmp_dir / f"part_{rank}.npy"
            save(items_f, chunk)
            item_files.append(items_f)
            part_files.append(out_f)
            env = dict(os.environ)
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            cmd = [
                sys.executable,
                "-m",
                "cer.index",
                "--items-file",
                str(items_f),
                "--data-dir",
                str(data_dir),
                "--dataset",
                ds.name,
                "--mode",
                ds.split if ds.name == "cirr" and ds.split in ("dev", "pilot", "test1") else ("smoke" if ds.split == "smoke" else "full"),
                "--seed",
                str(cfg.get("seed", 17)),
                "--cfg-file",
                str(cfg_file),
                "--out-npy",
                str(out_f),
            ]
            print(f"[cer:index] Spawning worker {rank} -> GPU {gpu} ({len(chunk)} images)", flush=True)
            procs.append((rank, subprocess.Popen(cmd, env=env)))

        for rank, proc in procs:
            code = proc.wait()
            if code != 0:
                raise RuntimeError(f"cer.index worker {rank} exited with code {code}")

        parts = [np.load(p, allow_pickle=False) for p in part_files]
        vectors = np.concatenate(parts, axis=0).astype(np.float32)
        save(cache_dir / "gallery_ids.json", gallery_ids)
        with atomic(cache_dir / "embeddings.npy", binary=True) as f:
            np.save(f, vectors)
        print(f"[cer:index] Built index {vectors.shape} in {perf_counter() - t0:.1f}s -> {cache_dir}", flush=True)
        return gallery_ids, vectors
    finally:
        for p in [*item_files, *part_files, cfg_file]:
            p.unlink(missing_ok=True)
        try:
            tmp_dir.rmdir()
        except OSError:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="CER-CIR fast OpenCLIP index worker")
    parser.add_argument("--items-file", required=True)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--cfg-file", required=True)
    parser.add_argument("--out-npy", required=True)
    args = parser.parse_args()
    build_index_worker(
        Path(args.items_file),
        Path(args.data_dir),
        args.dataset,
        args.mode,
        args.seed,
        Path(args.cfg_file),
        Path(args.out_npy),
    )


if __name__ == "__main__":
    main()
