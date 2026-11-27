"""Poisoning diagnosis from three independent signals.

S1  CBIR conflict. The k = 5 most similar *trusted* records (status clean or
    restored) vote with weight exp(-(1 - s) / 0.05), where s is the
    similarity, for the label (main object) of the cluster the
    image's visual signature falls into. The signal fires when that cluster
    label differs from the detector's label, the cluster vote is a majority
    (>= 0.5 of the weight) and the nearest neighbour is genuinely similar
    (score >= CBIR_MIN_SIMILARITY).
S2  High-frequency energy. sigma_n, the robust (median absolute deviation)
    estimate of the finest diagonal wavelet sub-band, measured on the 15 %
    flattest blocks of the image. Natural texture is concentrated in
    high-gradient areas, while L-infinity attacks add dense pixel-level noise
    everywhere, including flat areas, so sigma_n rises. Fires when
    sigma_n >= HF_THRESHOLD.
S3  Prediction instability. The image is re-detected after three mild,
    label-preserving transformations (Gaussian 5x5 sigma 1, median 3x3, JPEG
    quality 75). Fires when the label on the main object changes in at least
    two of the three, or its confidence drops by more than half: a genuine
    image keeps its label under mild blurring, a poisoned one flips back.

Decision rule: POISONED if at least two of S1, S2, S3 fire. The score
reported to the user is the weighted sum 0.35*S1 + 0.25*S2 + 0.40*S3 (S3 is
the most specific signal in our evaluation, report section 3.4).
Thresholds were calibrated on the clean half of the evaluation set.
"""

from __future__ import annotations

import numpy as np

from . import descriptors as D
from .detector import Detection, Detector, main_object, object_at
from .restoration import run_pipeline

K_NEIGHBOURS = 5
CBIR_MIN_SIMILARITY = 0.80
VOTE_TAU = 0.05
HF_THRESHOLD = 2.5
FLAT_FRACTION = 0.15
CONF_DROP = 0.5
PROBES = [
    [{"op": "gaussian", "ksize": 5, "sigma": 1.0}],
    [{"op": "median", "ksize": 3}],
    [{"op": "jpeg", "quality": 75}],
]
WEIGHTS = {"cbir_conflict": 0.35, "high_frequency": 0.25, "instability": 0.40}
RULE = ("POISONED if at least 2 of 3 signals fire: S1 CBIR cluster label != detected label "
        f"(k={K_NEIGHBOURS} soft vote, weight exp(-(1-s)/{VOTE_TAU}), majority, nearest similarity >= {CBIR_MIN_SIMILARITY}); "
        f"S2 flat-region wavelet noise sigma >= {HF_THRESHOLD}; S3 main-object label flips (or confidence "
        f"drops > {int(CONF_DROP * 100)}%) under >= 2 of 3 mild filters "
        "(gaussian 5/1.0, median 3, JPEG 75).")


def _haar_hh(g: np.ndarray) -> np.ndarray:
    g = g[: g.shape[0] // 2 * 2, : g.shape[1] // 2 * 2]
    # Haar (db1) diagonal detail coefficients of the first decomposition level.
    return (g[0::2, 0::2] - g[0::2, 1::2] - g[1::2, 0::2] + g[1::2, 1::2]) / 2


def noise_sigma(image: np.ndarray, flat_fraction: float = FLAT_FRACTION) -> float:
    """Donoho's MAD noise estimate, median(|HH|) / 0.6745, measured only on the
    flattest ``flat_fraction`` of the image (lowest Sobel gradient after a 5x5
    median). Natural texture (grass, fur, stripes) lives in high-gradient
    areas; an L-infinity perturbation covers flat areas too, so restricting the
    estimate to flat areas separates the two much better than a global one."""
    import cv2

    w = np.array([0.299, 0.587, 0.114], np.float32)
    g = image.astype(np.float32) @ w
    smooth = cv2.medianBlur(image, 5).astype(np.float32) @ w
    mag = cv2.magnitude(cv2.Sobel(smooth, cv2.CV_32F, 1, 0), cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    mag = mag[: mag.shape[0] // 2 * 2, : mag.shape[1] // 2 * 2]
    mag = (mag[0::2, 0::2] + mag[0::2, 1::2] + mag[1::2, 0::2] + mag[1::2, 1::2]) / 4
    hh = np.abs(_haar_hh(g))
    flat = mag <= np.percentile(mag, 100 * flat_fraction)
    return float(np.median(hh[flat]) / 0.6745)


def high_frequency_ratio(image: np.ndarray) -> float:
    """Share of spectral energy above half the Nyquist frequency (reported, not thresholded)."""
    g = image.astype(np.float32).mean(axis=2)
    f = np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) ** 2
    h, w = g.shape
    yy, xx = np.ogrid[-(h // 2):h - h // 2, -(w // 2):w - w // 2]
    r = np.sqrt((yy / (h / 2)) ** 2 + (xx / (w / 2)) ** 2)
    return float(f[r > 0.5].sum() / max(f.sum(), 1e-9))


def cbir_signal(desc: dict, detected_label: str | None, neighbours: list[dict]) -> dict:
    """``neighbours``: [{'score', 'label', 'id'}] sorted by decreasing score."""
    top = [n for n in neighbours if n.get("label")][:K_NEIGHBOURS]
    if not top:
        return {"fired": False, "available": False, "reason": "no trusted records to compare with"}
    votes: dict[str, float] = {}
    for n in top:
        # Soft vote: weight exp(-(1 - s) / tau) lets a near-duplicate dominate
        # several loosely similar images.
        w = float(np.exp(-(1.0 - n["score"]) / VOTE_TAU))
        votes[n["label"]] = votes.get(n["label"], 0.0) + w
    cluster, weight = max(votes.items(), key=lambda kv: kv[1])
    support = weight / sum(votes.values())
    nearest = top[0]["score"]
    fired = bool(detected_label and cluster != detected_label and support >= 0.5
                 and nearest >= CBIR_MIN_SIMILARITY)
    return {"fired": fired, "available": True, "cluster_label": cluster,
            "support": round(support, 3), "nearest_similarity": round(nearest, 4),
            "detected_label": detected_label,
            "neighbours": [{"id": n["id"], "label": n["label"], "score": n["score"]} for n in top]}


def hf_signal(image: np.ndarray) -> dict:
    s = noise_sigma(image)
    return {"fired": bool(s >= HF_THRESHOLD), "noise_sigma": round(s, 3), "threshold": HF_THRESHOLD,
            "hf_energy_ratio": round(high_frequency_ratio(image), 5)}


def stability_signal(det: Detector, image: np.ndarray, main: Detection | None) -> dict:
    if main is None:
        return {"fired": False, "available": False, "reason": "no detection to test", "probes": []}
    probes, flips = [], 0
    for steps in PROBES:
        out, _ = run_pipeline(image, steps)
        claim = object_at(det.detect(out), main.bbox)
        flipped = claim is None or claim.class_id != main.class_id or claim.confidence < CONF_DROP * main.confidence
        flips += flipped
        probes.append({"filter": steps[0], "label": claim.label if claim else None,
                       "confidence": round(claim.confidence, 4) if claim else None, "flipped": bool(flipped)})
    return {"fired": flips >= 2, "available": True, "flips": flips, "probes": probes,
            "label": main.label, "confidence": round(main.confidence, 4)}


def diagnose(det: Detector, image: np.ndarray, detections: list[Detection], desc: dict,
             neighbours: list[dict]) -> dict:
    main = main_object(detections)
    s1 = cbir_signal(desc, main.label if main else None, neighbours)
    s2 = hf_signal(image)
    s3 = stability_signal(det, image, main)
    fired = {"cbir_conflict": s1["fired"], "high_frequency": s2["fired"], "instability": s3["fired"]}
    n = sum(fired.values())
    score = sum(WEIGHTS[k] for k, v in fired.items() if v)
    verdict = "poisoned" if n >= 2 else "clean"
    return {"verdict": verdict, "score": round(score, 3), "signals_fired": n,
            "main_object": main.as_dict() if main else None,
            "signals": {"cbir_conflict": s1, "high_frequency": s2, "instability": s3},
            "rule": RULE}
