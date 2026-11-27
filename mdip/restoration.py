"""Defensive filtering.

A pipeline is an ordered list of steps such as
``[{"op": "median", "ksize": 5}, {"op": "jpeg", "quality": 75}]``.
``run_pipeline`` applies them in order and returns the output image together
with a filter log (operation, resolved parameters, order, duration) that is
stored in the database next to the restored image.
"""

from __future__ import annotations

import time
from typing import Callable

import cv2
import numpy as np

from .imaging import check_rgb


def _odd(k: int, name: str = "ksize", lo: int = 1, hi: int = 31) -> int:
    k = int(k)
    if k % 2 == 0 or not lo <= k <= hi:
        raise ValueError(f"{name} must be odd and in [{lo}, {hi}]")
    return k


def _gray3(g: np.ndarray) -> np.ndarray:
    return np.repeat(g[..., None], 3, axis=2)


# --------------------------------------------------------------------------- ops
def gaussian(img, ksize=5, sigma=1.0):
    ksize = _odd(ksize)
    if not 0 < float(sigma) <= 20:
        raise ValueError("sigma must be in (0, 20]")
    return cv2.GaussianBlur(img, (ksize, ksize), float(sigma), borderType=cv2.BORDER_REFLECT_101)


def median(img, ksize=5):
    return cv2.medianBlur(img, _odd(ksize, hi=15))


def bilateral(img, d=9, sigma_color=50.0, sigma_space=50.0):
    return cv2.bilateralFilter(img, int(d), float(sigma_color), float(sigma_space))


def nlm(img, h=6.0, template=7, search=21):
    bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
    out = cv2.fastNlMeansDenoisingColored(bgr, None, float(h), float(h), _odd(template, "template"),
                                          _odd(search, "search", hi=41))
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def jpeg(img, quality=75):
    q = int(quality)
    if not 5 <= q <= 100:
        raise ValueError("quality must be in [5, 100]")
    ok, enc = cv2.imencode(".jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, q])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    return cv2.cvtColor(cv2.imdecode(enc, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def sobel(img, ksize=3):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=_odd(ksize, hi=7))
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=_odd(ksize, hi=7))
    mag = cv2.magnitude(gx, gy)
    mag = mag / (mag.max() + 1e-6) * 255
    return _gray3(mag.astype(np.uint8))


def laplacian(img, ksize=3):
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    lap = np.abs(cv2.Laplacian(g, cv2.CV_32F, ksize=_odd(ksize, hi=7)))
    lap = lap / (lap.max() + 1e-6) * 255
    return _gray3(lap.astype(np.uint8))


def threshold(img, value=0):
    """Binarise (Otsu when value == 0)."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    flag = cv2.THRESH_BINARY | (cv2.THRESH_OTSU if int(value) == 0 else 0)
    _, b = cv2.threshold(g, int(value), 255, flag)
    return _gray3(b)


def _kernel(ksize, shape="ellipse"):
    shapes = {"ellipse": cv2.MORPH_ELLIPSE, "rect": cv2.MORPH_RECT, "cross": cv2.MORPH_CROSS}
    return cv2.getStructuringElement(shapes[shape], (_odd(ksize, hi=21),) * 2)


def opening(img, ksize=3, shape="ellipse"):
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, _kernel(ksize, shape))


def closing(img, ksize=5, shape="ellipse"):
    return cv2.morphologyEx(img, cv2.MORPH_CLOSE, _kernel(ksize, shape))


def edge_guided(img, strong=7, mild=3, edge_dilate=5):
    """Contour-aware smoothing: a strong median removes the perturbation in flat
    regions, a mild one is kept on the object's contours (Sobel + Otsu +
    closing), so the silhouette survives while the noise does not."""
    strong_img = cv2.medianBlur(img, _odd(strong, "strong", hi=15))
    mild_img = cv2.medianBlur(img, _odd(mild, "mild", hi=15))
    edges = threshold(sobel(mild_img))[..., 0]
    edges = cv2.morphologyEx(edges, cv2.MORPH_OPEN, _kernel(3))
    edges = cv2.dilate(edges, _kernel(_odd(edge_dilate, "edge_dilate", hi=21)))
    w = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (0, 0), 2.0)[..., None]
    return np.clip(w * mild_img + (1 - w) * strong_img, 0, 255).astype(np.uint8)


OPS: dict[str, tuple[Callable, dict, str]] = {
    # name: (function, defaults, kind of output)
    "gaussian": (gaussian, {"ksize": 5, "sigma": 1.0}, "image"),
    "median": (median, {"ksize": 5}, "image"),
    "bilateral": (bilateral, {"d": 9, "sigma_color": 50.0, "sigma_space": 50.0}, "image"),
    "nlm": (nlm, {"h": 6.0, "template": 7, "search": 21}, "image"),
    "jpeg": (jpeg, {"quality": 75}, "image"),
    "edge_guided": (edge_guided, {"strong": 7, "mild": 3, "edge_dilate": 5}, "image"),
    "sobel": (sobel, {"ksize": 3}, "edge map"),
    "laplacian": (laplacian, {"ksize": 3}, "edge map"),
    "threshold": (threshold, {"value": 0}, "mask"),
    "opening": (opening, {"ksize": 3, "shape": "ellipse"}, "morphology"),
    "closing": (closing, {"ksize": 5, "shape": "ellipse"}, "morphology"),
}
DENOISERS = ("gaussian", "median", "bilateral", "nlm", "jpeg", "edge_guided")


def resolve_step(step: dict) -> dict:
    if "op" not in step or step["op"] not in OPS:
        raise ValueError(f"unknown operation: {step.get('op')!r}; choose from {sorted(OPS)}")
    _, defaults, _ = OPS[step["op"]]
    unknown = set(step) - {"op"} - set(defaults)
    if unknown:
        raise ValueError(f"unknown parameter(s) for {step['op']}: {sorted(unknown)}")
    return {"op": step["op"], **defaults, **{k: v for k, v in step.items() if k != "op"}}


def run_pipeline(image: np.ndarray, steps: list[dict]) -> tuple[np.ndarray, list[dict]]:
    check_rgb(image)
    out, log = image.copy(), []
    for order, step in enumerate(steps, 1):
        step = resolve_step(step)
        fn, _, kind = OPS[step["op"]]
        params = {k: v for k, v in step.items() if k != "op"}
        t = time.perf_counter()
        out = fn(out, **params)
        log.append({"order": order, "operation": step["op"], "params": params, "output": kind,
                    "duration_ms": round((time.perf_counter() - t) * 1000, 2)})
    return out, log


def describe(steps: list[dict]) -> str:
    parts = []
    for s in steps:
        s = resolve_step(s)
        args = ", ".join(f"{k}={v}" for k, v in s.items() if k != "op")
        parts.append(f"{s['op']}({args})")
    return " -> ".join(parts) if parts else "identity"


# --------------------------------------------------------- contour reconstruction
def contour_reconstruction(image: np.ndarray, bbox=None, denoise: dict | None = None,
                           open_k: int = 3, close_k: int = 7) -> dict:
    """Recover the object's silhouette from a (possibly poisoned) image.

    denoise -> Sobel and Laplacian edge maps -> combined, Otsu threshold ->
    opening (removes residual speckle) -> closing (seals broken contours) ->
    filled largest external contour (inside ``bbox`` when given).
    Returns every intermediate image plus the ordered log.
    """
    steps = [denoise or {"op": "median", "ksize": 5}]
    smooth, log = run_pipeline(image, steps)
    sob = sobel(smooth)[..., 0].astype(np.float32)
    lap = laplacian(smooth)[..., 0].astype(np.float32)
    combined = np.clip(0.7 * sob + 0.3 * lap, 0, 255).astype(np.uint8)
    # One-pixel edge lines would not survive the opening: spread them slightly.
    combined = cv2.GaussianBlur(combined, (5, 5), 1.5)
    _, binary = cv2.threshold(combined, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, _kernel(open_k))
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, _kernel(close_k))

    h, w = closed.shape
    if bbox is not None:
        x1, y1, x2, y2 = (int(round(v)) for v in bbox)
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    else:
        x1, y1, x2, y2 = 0, 0, w, h
    crop = closed[y1:y2, x1:x2]
    # Seal the remaining gaps with a closing proportional to the object size,
    # then fill everything not reachable from the box border.
    seal_k = max(close_k, int(round(0.04 * max(crop.shape))) // 2 * 2 + 1)
    sealed = cv2.morphologyEx(crop, cv2.MORPH_CLOSE, _kernel(min(seal_k, 21)))
    padded = cv2.copyMakeBorder(sealed, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    ff_mask = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(padded, ff_mask, (0, 0), 128)
    filled = np.where(padded[1:-1, 1:-1] == 128, 0, 255).astype(np.uint8)
    filled = cv2.morphologyEx(filled, cv2.MORPH_OPEN, _kernel(close_k))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(filled, connectivity=8)
    region = np.zeros_like(crop)
    if n > 1:
        region[labels == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))] = 255
    fill_method = "enclosed region"
    if region.mean() / 255 < 0.15 and crop.any():
        # Contour still open: fall back to the convex hull of the edge pixels.
        pts = cv2.findNonZero(cv2.morphologyEx(crop, cv2.MORPH_OPEN, _kernel(3)) if crop.any() else crop)
        if pts is not None and len(pts) >= 3:
            region[:] = 0
            cv2.drawContours(region, [cv2.convexHull(pts)], -1, 255, thickness=cv2.FILLED)
            fill_method = "convex hull (open contour)"
    silhouette = np.zeros_like(closed)
    silhouette[y1:y2, x1:x2] = region
    m = silhouette > 0

    overlay = image.copy()
    tint = np.zeros_like(image)
    tint[..., 0] = 230
    overlay[m] = (0.55 * overlay[m] + 0.45 * tint[m]).astype(np.uint8)
    cnts, _ = cv2.findContours(silhouette, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, cnts, -1, (255, 220, 0), max(2, image.shape[1] // 320))

    log += [
        {"order": 2, "operation": "sobel", "params": {"ksize": 3}, "output": "edge map"},
        {"order": 3, "operation": "laplacian", "params": {"ksize": 3}, "output": "edge map"},
        {"order": 4, "operation": "combine", "params": {"sobel": 0.7, "laplacian": 0.3, "blur": "gaussian 5x5 sigma 1.5"}, "output": "edge map"},
        {"order": 5, "operation": "threshold", "params": {"value": 0, "method": "otsu"}, "output": "mask"},
        {"order": 6, "operation": "opening", "params": {"ksize": open_k, "shape": "ellipse"}, "output": "mask"},
        {"order": 7, "operation": "closing", "params": {"ksize": close_k, "shape": "ellipse"}, "output": "mask"},
        {"order": 8, "operation": "seal_and_fill", "params": {"closing": min(seal_k, 21), "roi": bool(bbox is not None),
                                                               "method": fill_method}, "output": "mask"},
        {"order": 9, "operation": "largest_component", "params": {"opening": close_k}, "output": "mask"},
    ]
    return {
        "smoothed": smooth, "sobel": _gray3(sob.astype(np.uint8)), "laplacian": _gray3(lap.astype(np.uint8)),
        "edges": _gray3(binary), "opened": _gray3(opened), "closed": _gray3(closed),
        "silhouette": _gray3(silhouette), "overlay": overlay, "log": log,
        "silhouette_fraction": round(float(m.mean()), 4),
    }
