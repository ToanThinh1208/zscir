"""Segmented Qwen2.5-VL verification with prompt routing, prefetch, aspect bucketing, and telemetry."""

from __future__ import annotations

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
from typing import Any

from PIL import Image

from cer.vlm import resize_to_pixel_budget

_GENECIS_GROUPS = ("focus_attribute", "change_attribute", "focus_object", "change_object")
_FASHIONIQ_GROUPS = ("dress", "shirt", "toptee")


def _split_fashioniq_captions(instruction: str) -> tuple[str, str] | None:
    if " and " not in instruction:
        return None
    parts = [p.strip() for p in instruction.split(" and ", 1)]
    if len(parts) == 2 and parts[0] and parts[1]:
        return parts[0], parts[1]
    return None


def format_initial_prompt(cfg: dict[str, Any], query: dict[str, Any]) -> str:
    """Format Stage 1 initial q_core generation prompt (with optional FashionIQ structured 2-caption view)."""
    prompts = cfg["prompts"]
    instr = str(query["instruction"])
    if bool(cfg.get("fashioniq_structured_prompt", False)) and query.get("group") in _FASHIONIQ_GROUPS:
        split_caps = _split_fashioniq_captions(instr)
        if split_caps is not None:
            cap1, cap2 = split_caps
            prefix = prompts["fashioniq_initial_prefix"].format(cap1=cap1, cap2=cap2)
            return f"{prefix}\n{prompts['cer_initial']}"
    return f"Requested visual edit: {json.dumps(instr, ensure_ascii=False)}\n{prompts['cer_initial']}"


def format_verify_prompt(
    cfg: dict[str, Any],
    query: dict[str, Any],
    hyp: dict[str, Any],
    *,
    prompt_mode: str | None = None,
) -> tuple[bool, str]:
    """Return `(use_reference_image, prompt_text)` with optional GeneCIS task-aware / FashionIQ routing."""
    mode = str(prompt_mode or cfg.get("verify_prompt_mode", "ref_cand"))
    prompts = cfg["prompts"]
    if mode == "cand_qcore":
        return False, prompts["verify_global_cand_qcore"].format(q_core=hyp["q_core"])

    group = query.get("group")
    instr = str(query["instruction"])
    if str(cfg.get("genecis_prompt_mode", "generic")) == "task_aware" and group in _GENECIS_GROUPS:
        templates = cfg.get("genecis_task_prompts") or {}
        if group in templates:
            return True, str(templates[group]).format(instruction=instr)

    if bool(cfg.get("fashioniq_structured_prompt", False)) and group in _FASHIONIQ_GROUPS:
        split_caps = _split_fashioniq_captions(instr)
        if split_caps is not None:
            cap1, cap2 = split_caps
            return True, prompts["fashioniq_verify_ref_cand"].format(cap1=cap1, cap2=cap2)

    return True, prompts["verify_global_ref_cand"].format(instruction=instr)


def _peak_vram_mb() -> float | None:
    try:
        import torch

        if torch.cuda.is_available():
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
    except Exception:
        pass
    return None


def _reset_peak_vram() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass


class SegmentedVerifier:
    """Scores only uncached `(query_id, image_id)` pairs so K50 -> K80 adds strictly 30 new VLM calls."""

    def __init__(self, vlm: Any, cfg: dict[str, Any]):
        self.vlm = vlm
        self.cfg = dict(cfg)

    def _load_and_resize(self, spec: Any, max_pixels: int) -> Image.Image:
        # Always go through ImageSpec.open() so GeneCIS crop_attribute is preserved.
        img = spec.open()
        return resize_to_pixel_budget(img, max_pixels)

    def score_candidates(
        self,
        ds: Any,
        query: dict[str, Any],
        hyp: dict[str, Any],
        cand_ids: list[str],
        existing_logits: dict[str, float] | None = None,
        *,
        prompt_mode: str | None = None,
    ) -> tuple[dict[str, float], dict[str, Any]]:
        """Score missing candidates in `cand_ids`, preserving exact ID mapping and returning telemetry."""
        merged: dict[str, float] = {str(k): float(v) for k, v in (existing_logits or {}).items()}
        dedup_cands = list(dict.fromkeys(str(c) for c in cand_ids))
        missing = [cid for cid in dedup_cands if cid not in merged]
        cache_hits = len(dedup_cands) - len(missing)

        if not missing:
            return merged, {
                "logical_checks": len(dedup_cands),
                "actual_vlm_calls": 0,
                "cache_hits": cache_hits,
                "batches": 0,
                "elapsed_s": 0.0,
                "peak_vram_mb": _peak_vram_mb(),
            }

        max_pixels = int(self.cfg.get("verify_max_pixels", 150528))
        batch_size = max(1, int(self.cfg.get("verify_batch_size", 4)))
        prefetch_workers = max(1, int(self.cfg.get("prefetch_workers", 4)))
        bucket_by_aspect = bool(self.cfg.get("bucket_by_aspect", True))

        use_ref, prompt = format_verify_prompt(self.cfg, query, hyp, prompt_mode=prompt_mode)
        _reset_peak_vram()
        t0 = perf_counter()

        # Pre-resize reference image strictly once per query.
        ref_resized = self._load_and_resize(ds.gallery[query["reference"]], max_pixels) if use_ref else None

        # Prefetch & decode candidate images in parallel (preserving GeneCIS crops via spec.open()).
        if prefetch_workers > 1 and len(missing) > 1:
            workers = min(prefetch_workers, len(missing))
            with ThreadPoolExecutor(max_workers=workers) as ex:
                resized_cands = list(
                    ex.map(lambda cid: self._load_and_resize(ds.gallery[cid], max_pixels), missing)
                )
        else:
            resized_cands = [self._load_and_resize(ds.gallery[cid], max_pixels) for cid in missing]

        batches_run = 0
        new_scores: dict[str, float] = {}
        if bucket_by_aspect and len(missing) > batch_size:
            buckets: dict[tuple[int, int], list[tuple[str, Image.Image]]] = defaultdict(list)
            for cid, img in zip(missing, resized_cands):
                buckets[img.size].append((cid, img))
            # Process largest pixel buckets first for predictable peak VRAM.
            for _size, group_items in sorted(buckets.items(), key=lambda kv: (-(kv[0][0] * kv[0][1]), kv[0])):
                for start in range(0, len(group_items), batch_size):
                    chunk = group_items[start : start + batch_size]
                    items = [
                        ([ref_resized, im] if use_ref else [im], prompt)
                        for _cid, im in chunk
                    ]
                    scores = self.vlm.score_yesno_batch(
                        items, max_pixels=max_pixels, batch_size=len(chunk)
                    )
                    batches_run += 1
                    for (cid, _im), s in zip(chunk, scores):
                        new_scores[cid] = float(s)
        else:
            items = [
                ([ref_resized, im] if use_ref else [im], prompt)
                for im in resized_cands
            ]
            scores = self.vlm.score_yesno_batch(items, max_pixels=max_pixels, batch_size=batch_size)
            batches_run = (len(items) + batch_size - 1) // batch_size
            for cid, s in zip(missing, scores):
                new_scores[cid] = float(s)

        for cid in missing:
            merged[cid] = new_scores[cid]

        elapsed = perf_counter() - t0
        return merged, {
            "logical_checks": len(dedup_cands),
            "actual_vlm_calls": len(missing),
            "cache_hits": cache_hits,
            "batches": batches_run,
            "elapsed_s": elapsed,
            "peak_vram_mb": _peak_vram_mb(),
        }
