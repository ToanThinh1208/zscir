"""VARE-CIR / CER-CIR (ZSCIR v6.1): Verified-Anchor Retrieval Expansion package.

Minimal-load Qwen2.5-VL-7B architecture (1 target sentence + 1-token binary
Yes/No log-odds) centered on Lever 2 (Per-Anchor Real-I2I + Contrastive Rocchio).
Isolated from `zscir/` and `baseline/` so existing v4.2 source digests and
resume checkpoints remain completely untouched.
"""

__version__ = "cer-v6.1-vare"

__all__ = ["__version__"]
