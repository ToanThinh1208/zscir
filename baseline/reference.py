"""Label-free dispatch for the adjusted R-series comparison methods."""

import numpy as np

from zscir.path import order
from zscir.schema import parse_gmixer

from . import cirevl, clip_slerp, corr, gmixer


def run(method, dataset, ids, vectors, image, instruction, model, *, t0=None, t1=None):
    """Rank a query on its eligible gallery, already excluding the reference.

    R3 consumes the calling pipeline's shared t0 and t1. Its call counts
    include generating both descriptions, even in replay mode.
    """
    vectors = np.asarray(vectors)
    if not ids or vectors.ndim != 2 or len(ids) != len(vectors):
        raise ValueError("An aligned, nonempty gallery is required")
    if not np.issubdtype(vectors.dtype, np.floating):
        vectors = vectors.astype(np.float32)
    extra = {}
    calls = images_seen = 0
    reason = ""

    def generate(task, images, **fields):
        nonlocal calls, images_seen
        calls += 1
        images_seen += len(images)
        raw = model.generate(task, images, **fields)
        extra[task + "_raw"] = raw
        return raw

    def retrieve(query):
        return order(ids, vectors @ np.asarray(query, dtype=vectors.dtype))

    if method == "R3":
        ranking = retrieve(corr.compose(t0, t1))
        calls, images_seen = 2, 5
    elif method in {"R2", "R4"}:
        try:
            if method == "R2":
                caption, edited = cirevl.compose(generate, image, instruction)
            else:
                raw = generate("gmixer", [image], instruction=instruction)
                description, include, exclude = parse_gmixer(raw)
        except (ValueError, RuntimeError) as exc:
            stage = "gmixer" if method == "R4" else ("caption" if calls == 1 else "edit")
            reason = f"{stage}_{type(exc).__name__}_fallback_instruction"
            ranking = retrieve(model.encode_texts([instruction])[0])
        else:
            if method == "R2":
                extra.update(caption=caption, edited=edited)
                ranking = retrieve(model.encode_texts([edited])[0])
            else:
                ranking, size = gmixer.rank(
                    ids, vectors, image, instruction, model, description, include, exclude
                )
                extra.update(description=description, include=include, exclude=exclude, candidates=size)
    elif method in {"R0-image", "R0-text", "R0-sum", "R1"}:
        ranking = retrieve(clip_slerp.compose(method, dataset, image, instruction, model))
    else:
        raise ValueError(f"Unknown reference method {method}")
    return dict(
        ranking=ranking, top=ranking[0], calls=calls, images=images_seen, reason=reason, extra=extra
    )
