"""Run real multimodal requests without downloading an evaluation dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from . import schema
from .common import PROJECT, read, save
from .models import Models


def probe(generate, log, *, reference=None, instruction=None, clip=None):
    """Validate the exact 1/4/2 image requests used by the experiment, with no fallback."""
    if reference is None:
        reference = Image.new("RGB", (224, 224), "red")
        instruction = "Change the red background to blue."
    if not instruction:
        raise ValueError("Provide the edit instruction when using a custom reference")
    candidates = [Image.new("RGB", (224, 224), c) for c in ("blue", "green", "yellow")]
    log.update(instruction=instruction, raw={})
    raw = log["raw"]
    raw["initial"] = generate("initial", [reference], instruction=instruction)
    q0, conditions = schema.parse_initial(raw["initial"], instruction)
    if not conditions:
        raise ValueError("No grounded conditions returned. Review initial output.")
    log.update(
        q0=q0,
        conditions=conditions,
        valid_pairs=sum(bool(c.get("positive") and c.get("negative")) for c in conditions),
    )
    if clip is not None:
        vectors = clip.encode_images(candidates)
        text = clip.encode_texts([q0])
        a = vectors @ text[0]
        if a.shape != (3,) or not np.isfinite(a).all():
            raise ValueError("Invalid CLIP output")
        candidates = [candidates[j] for j in np.argsort(-a, kind="stable")]
        log["clip_cosines"] = a.tolist()
    raw["rewrite"] = generate(
        "rewrite", [reference, *candidates], instruction=instruction, q0=q0, conditions=conditions
    )
    log["q1"] = schema.parse_rewrite(raw["rewrite"])
    raw["verify"] = generate(
        "verify", [reference, candidates[0]], instruction=instruction, conditions=conditions
    )
    log["verdict"] = schema.parse_verdict(raw["verify"], conditions)
    log["image_counts"] = [1, 4, 2]


def check_gpu(output_dir="zscir_runs", config_dir=None):
    """Do not count a synthetic run, cached generation or fallback as a GPU check."""
    folder = Path(config_dir or PROJECT / "config")
    cfg = read(folder / "default.json")["model"]
    out = Path(output_dir) / "gpu_check.json"
    log = {"backend": "transformers", "model": cfg, "benchmark": False, "ok": False}
    try:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError(
                "Cần GPU CUDA cho MODE=check. Trên Kaggle/Colab, bật GPU và chạy lại Cell 0."
            )
        device = torch.cuda.get_device_properties(0)
        log.update(
            gpu=device.name,
            total_vram_mib=device.total_memory / 2**20,
            cuda=torch.version.cuda,
            torch=str(torch.__version__),
        )
        print(device.name, cfg["vlm_model"], cfg["vlm_revision"], flush=True)
        torch.cuda.reset_peak_memory_stats(0)
        model = Models(cfg, read(folder / "prompts.json")).load()
        log["load_seconds"] = model.load_seconds
        log["stats"] = model.stats
        probe(model.generate, log, clip=model)
        torch.cuda.synchronize(0)
        log["peak_vram_mib"] = torch.cuda.max_memory_allocated(0) / 2**20
        if model.stats["calls"] != 3 or model.stats["images"] != 7 or model.stats["image_tokens"] <= 0:
            raise RuntimeError("Multimodal processor did not account for the expected images")
        log["ok"] = True
    except Exception as exc:
        log["error"] = type(exc).__name__
        raise
    finally:
        save(out, log)
    return log
