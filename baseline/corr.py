"""One-round CoRR history fusion on the same t0 and t1 as P (R3)."""

from .clip_slerp import slerp


def compose(t0, t1):
    if t0 is None or t1 is None:
        raise ValueError("R3 requires both query embeddings from the feedback run")
    return slerp(t1, t0, 0.8)
