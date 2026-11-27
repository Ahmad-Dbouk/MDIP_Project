"""Image-quality and perturbation metrics."""

from __future__ import annotations

import math

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from .imaging import check_rgb


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    check_rgb(a), check_rgb(b)
    if np.array_equal(a, b):
        return math.inf
    return float(peak_signal_noise_ratio(a, b, data_range=255))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    check_rgb(a), check_rgb(b)
    return float(structural_similarity(a, b, channel_axis=2, data_range=255))


def perturbation_stats(clean: np.ndarray, poisoned: np.ndarray) -> dict:
    """Norms of the perturbation and a saturation check.

    ``saturated_added`` counts pixels that are at 0 or 255 in the poisoned
    image but not in the clean one: a non-zero value would mean the attack
    pushed values against the dynamic-range limits (visible saturation)."""
    if clean.shape != poisoned.shape:
        raise ValueError("images must have the same shape")
    d = poisoned.astype(np.int16) - clean.astype(np.int16)
    sat_clean = (clean == 0) | (clean == 255)
    sat_pois = (poisoned == 0) | (poisoned == 255)
    return {
        "linf_255": int(np.abs(d).max()),
        "l2_per_pixel": round(float(np.sqrt((d.astype(np.float64) ** 2).mean())), 4),
        "changed_fraction": round(float((d != 0).mean()), 4),
        "saturated_added": int((sat_pois & ~sat_clean).sum()),
        "dtype": str(poisoned.dtype),
        "min": int(poisoned.min()),
        "max": int(poisoned.max()),
    }


def quality(clean: np.ndarray, other: np.ndarray) -> dict:
    p = psnr(clean, other)
    return {"psnr": None if math.isinf(p) else round(p, 3), "ssim": round(ssim(clean, other), 5)}
