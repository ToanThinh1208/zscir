"""CUDA GPU discovery helper shared by V6.1 (`cer/`) and V7 (`zscir/vare_v7/`)."""

from __future__ import annotations

import os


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
