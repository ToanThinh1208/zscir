"""CLIP anchors and training-free spherical interpolation (R0, R1)."""

import numpy as np


def unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    length = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(length) or length == 0:
        raise ValueError("Expected a finite nonzero embedding")
    return vector / length


def slerp(start, end, weight):
    """Interpolate towards end, with weight=0 at start and weight=1 at end."""
    if not 0 <= weight <= 1:
        raise ValueError("Interpolation weight outside [0, 1]")
    left, right = unit(start), unit(end)
    if weight == 0:
        return left
    if weight == 1:
        return right
    cosine = np.clip(left @ right, -1.0, 1.0)
    # youngkyunJang/SLERP-TAT, slerp.py. Keep the deterministic fallback
    # below only when the original normalized interpolation is undefined.
    if abs(cosine) > 0.9995:
        linear = left + weight * (right - left)
        if np.linalg.norm(linear) > 0:
            return unit(linear)
    else:
        theta = np.arccos(cosine)
        return unit(
            (np.sin((1 - weight) * theta) * left + np.sin(weight * theta) * right) / np.sin(theta)
        )

    # Parameterize the arc in an orthonormal basis. Opposite embeddings
    # admit infinitely many arcs, so pick a deterministic tangent in that case.
    tangent = right - cosine * left
    if np.linalg.norm(tangent) < 1e-12:
        axis = np.zeros_like(left)
        axis[np.argmin(np.abs(left))] = 1
        tangent = axis - (axis @ left) * left
    angle = weight * np.arccos(cosine)
    return unit(np.cos(angle) * left + np.sin(angle) * unit(tangent))


def compose(method, dataset, image, instruction, model):
    """Encode only the modalities consumed by this specific method."""
    if method == "R0-text":
        return model.encode_texts([instruction])[0]
    reference = model.encode_images([image])[0]
    if method == "R0-image":
        return reference
    text = model.encode_texts([instruction])[0]
    if method == "R0-sum":
        total = unit(reference) + unit(text)
        # For a zero sum every candidate ties, so the caller orders by ID.
        return total if not total.any() else unit(total)
    if method == "R1":
        weight = {"cirr": 0.9, "circo": 0.8, "fashioniq": 0.8}[dataset]
        return slerp(reference, text, weight)
    raise ValueError(f"Unknown CLIP method {method}")
