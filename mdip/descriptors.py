"""Global visual descriptors for content-based image retrieval.

* ``hsv``   HSV colour histogram, 256 bins, L1-normalised: 15 (H) x 4 (S) x 4 (V)
            = 240 bins for chromatic pixels plus 16 brightness bins for
            achromatic pixels (S < 40 or V < 40, where hue is meaningless).
            Hue gets most bins because it carries the colour identity; S and
            V are coarse so that lighting changes move few counts.
* ``cld``   MPEG-7 Color Layout: image reduced to 8x8 blocks, YCbCr, 2-D DCT,
            first coefficients in zig-zag order (6 Y + 3 Cb + 3 Cr = 12).
* ``ehd``   MPEG-7 Edge Histogram: 4x4 sub-images x 5 edge types (vertical,
            horizontal, 45, 135, non-directional) = 80 bins.
* ``dcd``   Dominant Color: 3 k-means colours in RGB with their proportions
            (12 values). Shown to the user; not used in the distance.

Similarity
----------
Histogram intersection for ``hsv`` (Swain and Ballard 1991): it is bounded in
[0, 1], it is not dominated by large empty bins like Euclidean distance, and it
tolerates background clutter because a bin only counts the mass shared by both
images. The MPEG-7 recommended distances are used for CLD (weighted Euclidean)
and EHD (L1). The final similarity is
    S = 0.5 * HI(hsv) + 0.25 * (1 - d_cld / 255) + 0.25 * (1 - d_ehd / 32)
so that each term lies in [0, 1] (32 is the largest possible L1 distance
between two EHDs: 16 sub-image histograms, each summing to at most 1). Chi-square and Bhattacharyya are also
provided for the comparison in the report.
"""

from __future__ import annotations

import cv2
import numpy as np

from .imaging import check_rgb

H_BINS, S_BINS, V_BINS = 15, 4, 4
GREY_BINS = 16
ACHROMATIC_S, ACHROMATIC_V = 40, 40
WEIGHTS = {"hsv": 0.5, "cld": 0.25, "ehd": 0.25}
DIMS = {"hsv": H_BINS * S_BINS * V_BINS + GREY_BINS, "cld": 12, "ehd": 80, "dcd": 12}

_ZIGZAG = [(0, 0), (0, 1), (1, 0), (2, 0), (1, 1), (0, 2), (0, 3), (1, 2), (2, 1), (3, 0)]


def _prep(image: np.ndarray, long_side: int = 256) -> np.ndarray:
    check_rgb(image)
    h, w = image.shape[:2]
    s = long_side / max(h, w)
    return cv2.resize(image, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA)


def hsv_histogram(image: np.ndarray) -> np.ndarray:
    """240 chromatic bins (15 H x 4 S x 4 V) + 16 achromatic bins (V only).

    Hue is undefined for greys and nearly black pixels, and tiny perturbations
    make it jump between hue bins. Pixels with S < 40 or V < 40 are therefore
    counted in 16 brightness-only bins."""
    hsv = cv2.cvtColor(_prep(image), cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.int32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    grey = (s < ACHROMATIC_S) | (v < ACHROMATIC_V)
    chroma_idx = (np.minimum(h * H_BINS // 180, H_BINS - 1) * S_BINS * V_BINS
                  + np.minimum(s * S_BINS // 256, S_BINS - 1) * V_BINS + np.minimum(v * V_BINS // 256, V_BINS - 1))
    grey_idx = H_BINS * S_BINS * V_BINS + np.minimum(v * GREY_BINS // 256, GREY_BINS - 1)
    idx = np.where(grey, grey_idx, chroma_idx)
    hist = np.bincount(idx, minlength=DIMS["hsv"]).astype(np.float32)
    return hist / max(hist.sum(), 1e-9)


def color_layout(image: np.ndarray) -> np.ndarray:
    small = cv2.resize(_prep(image), (8, 8), interpolation=cv2.INTER_AREA)
    ycc = cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    y, cr, cb = ycc[..., 0], ycc[..., 1], ycc[..., 2]
    coeffs = []
    for channel, n in ((y, 6), (cb, 3), (cr, 3)):
        d = cv2.dct(channel - 128.0)
        coeffs += [d[i, j] / 8.0 for i, j in _ZIGZAG[:n]]
    return np.asarray(coeffs, dtype=np.float32)


def edge_histogram(image: np.ndarray, threshold: float = 11.0) -> np.ndarray:
    g = cv2.cvtColor(_prep(image, 320), cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    filters = np.array([
        [[1, -1], [1, -1]],                      # vertical
        [[1, 1], [-1, -1]],                      # horizontal
        [[np.sqrt(2), 0], [0, -np.sqrt(2)]],     # 45 degrees
        [[0, np.sqrt(2)], [-np.sqrt(2), 0]],     # 135 degrees
        [[2, -2], [-2, 2]],                      # non-directional
    ], dtype=np.float32)
    hist = np.zeros((4, 4, 5), dtype=np.float32)
    bs = max(2, int(np.sqrt(h * w / 1100)) // 2 * 2)  # ~1100 image blocks, even size
    half = bs // 2
    for by in range(0, h - bs + 1, bs):
        for bx in range(0, w - bs + 1, bs):
            blk = g[by:by + bs, bx:bx + bs]
            m = np.array([[blk[:half, :half].mean(), blk[:half, half:].mean()],
                          [blk[half:, :half].mean(), blk[half:, half:].mean()]], dtype=np.float32)
            resp = np.abs((filters * m).sum(axis=(1, 2)))
            k = int(resp.argmax())
            if resp[k] >= threshold:
                hist[min(3, by * 4 // h), min(3, bx * 4 // w), k] += 1
    counts = hist.sum(axis=2, keepdims=True)
    hist = np.where(counts > 0, hist / np.maximum(counts, 1), 0)
    return hist.flatten().astype(np.float32)


def dominant_colors(image: np.ndarray, k: int = 3, seed: int = 0) -> np.ndarray:
    px = _prep(image, 96).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    cv2.setRNGSeed(seed)
    _, labels, centers = cv2.kmeans(px, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    share = np.bincount(labels.flatten(), minlength=k).astype(np.float32) / len(labels)
    order = np.argsort(-share)
    return np.concatenate([np.c_[centers[order], share[order]].flatten()]).astype(np.float32)


def compute_all(image: np.ndarray) -> dict[str, np.ndarray]:
    return {"hsv": hsv_histogram(image), "cld": color_layout(image),
            "ehd": edge_histogram(image), "dcd": dominant_colors(image)}


# ---------------------------------------------------------------- distances
def histogram_intersection(a, b) -> float:
    return float(np.minimum(a, b).sum())


def chi_square(a, b) -> float:
    s = a + b
    m = s > 0
    return float(0.5 * (((a - b) ** 2)[m] / s[m]).sum())


def bhattacharyya(a, b) -> float:
    bc = float(np.sqrt(a * b).sum())
    return float(np.sqrt(max(0.0, 1 - bc)))


def cld_distance(a, b) -> float:
    # MPEG-7 weights: DC terms count most, then low frequencies.
    wy = np.array([2, 2, 2, 1, 1, 1], np.float32)
    wc = np.array([2, 1, 1], np.float32)
    dy = np.sqrt((wy * (a[:6] - b[:6]) ** 2).sum())
    dcb = np.sqrt((wc * (a[6:9] - b[6:9]) ** 2).sum())
    dcr = np.sqrt((wc * (a[9:12] - b[9:12]) ** 2).sum())
    return float(dy + dcb + dcr)


def ehd_distance(a, b) -> float:
    return float(np.abs(a - b).sum())


def similarity(da: dict, db: dict) -> dict:
    hi = histogram_intersection(da["hsv"], db["hsv"])
    c = min(1.0, cld_distance(da["cld"], db["cld"]) / 255.0)
    e = min(1.0, ehd_distance(da["ehd"], db["ehd"]) / 32.0)
    score = WEIGHTS["hsv"] * hi + WEIGHTS["cld"] * (1 - c) + WEIGHTS["ehd"] * (1 - e)
    return {"score": round(float(score), 5), "hsv_intersection": round(hi, 5),
            "cld_distance": round(c * 255, 3), "ehd_distance": round(e * 32, 4)}
