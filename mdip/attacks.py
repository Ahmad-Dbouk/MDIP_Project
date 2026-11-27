"""Targeted attacks on YOLOv8.

All three attacks minimise the same targeted objective, computed over the
detector anchors that cover the attacked object:

    L(x) = BCE(p_target, 1) + BCE(max_{c != target} p_c, 0)
           [+ lambda * (1 - cos(f(x), f(reference)))]

* ``noise``  black-box random search: Gaussian noise, drawn on a coarse grid
             and upsampled, is accepted only when it lowers L. The noise is
             therefore "shaped" towards the target class, but no gradient is
             used. Initialised from the reference image's high-frequency
             texture when a reference is supplied.
* ``fgsm``   one targeted step: x' = x - eps * sign(grad L).
* ``pgd``    iterative FGSM with random start, step alpha and projection on
             the L-infinity ball after every step (Madry et al. 2018), with
             early stopping once the quantised image is validated.

Every attack works on the attack-size image (see ``imaging.attack_geometry``),
returns uint8 RGB pixels with |poisoned - clean| <= round(eps * 255). The
projection is applied to the integer image and also keeps every pixel that is
not already 0 or 255 inside [1, 254], so the attack creates no saturated
pixels and nothing is clipped after the fact.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .config import (DEFAULT_EPSILON, DEFAULT_NOISE_QUERIES, DEFAULT_PGD_STEPS, MATCH_IOU,
                     SEED, SUCCESS_CONFIDENCE)
from .detector import Detection, Detector, main_object, object_at
from .imaging import check_rgb, to_attack_size

METHODS = ("noise", "fgsm", "pgd")


@dataclass
class AttackResult:
    poisoned: np.ndarray
    clean: np.ndarray                 # attack-size clean image
    method: str
    target_class_id: int
    target_label: str
    source: Detection                 # attacked object on the clean image
    params: dict
    before: Detection | None          # detector's claim on the object, clean
    after: Detection | None           # detector's claim on the object, poisoned
    detections: list[Detection] = field(default_factory=list)
    success: bool = False
    history: list[dict] = field(default_factory=list)
    seconds: float = 0.0

    def summary(self) -> dict:
        return {
            "method": self.method,
            "target_label": self.target_label,
            "source_label": self.source.label,
            "source_confidence": round(self.source.confidence, 4),
            "after_label": self.after.label if self.after else None,
            "after_confidence": round(self.after.confidence, 4) if self.after else None,
            "success": self.success,
            "seconds": round(self.seconds, 2),
            **{k: v for k, v in self.params.items() if k != "reference"},
        }


def validate(detections: list[Detection], source_box, target_id: int,
             threshold: float = SUCCESS_CONFIDENCE) -> tuple[bool, Detection | None]:
    """Success: the most confident detection on the attacked object (IoU >=
    MATCH_IOU with the clean box) carries the target label with confidence
    >= threshold."""
    claim = object_at(detections, source_box)
    return bool(claim and claim.class_id == target_id and claim.confidence >= threshold), claim


class _Objective:
    def __init__(self, det: Detector, clean_t, source_box, target_id, reference=None,
                 feature_weight=1.0):
        import torch

        self.det, self.target = det, target_id
        with torch.no_grad():
            boxes, _ = det.raw_scores(clean_t)
        cx, cy = boxes[:, 0], boxes[:, 1]
        x1, y1, x2, y2 = source_box
        inside = (cx >= x1) & (cx <= x2) & (cy >= y1) & (cy <= y2)
        # Anchors predicting a box close to the object; fall back to centres.
        b = boxes
        bx1, by1, bx2, by2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
        ix = (torch.minimum(bx2, torch.tensor(x2, device=b.device)) - torch.maximum(bx1, torch.tensor(x1, device=b.device))).clamp(min=0)
        iy = (torch.minimum(by2, torch.tensor(y2, device=b.device)) - torch.maximum(by1, torch.tensor(y1, device=b.device))).clamp(min=0)
        inter = ix * iy
        union = (bx2 - bx1) * (by2 - by1) + (x2 - x1) * (y2 - y1) - inter
        overlap = inter / union.clamp(min=1e-6)
        mask = inside & (overlap > 0.3)
        if int(mask.sum()) < 4:
            mask = inside
        if int(mask.sum()) == 0:
            raise ValueError("no detector anchor covers the attacked object")
        self.idx = torch.nonzero(mask).flatten()
        self.ref_feat = None
        self.feature_weight = float(feature_weight)
        if reference is not None:
            with torch.no_grad():
                self.ref_feat = det.features(det.to_tensor(to_attack_size(reference)))

    def __call__(self, x):
        import torch
        import torch.nn.functional as F

        _, scores = self.det.raw_scores(x)
        s = scores[:, self.idx].clamp(1e-6, 1 - 1e-6)
        t = s[self.target]
        others = torch.cat([s[: self.target], s[self.target + 1:]], 0).max(0).values
        loss = F.binary_cross_entropy(t, torch.ones_like(t)) + F.binary_cross_entropy(others, torch.zeros_like(others))
        if self.ref_feat is not None and self.feature_weight > 0:
            f = self.det.features(x)
            loss = loss + self.feature_weight * (1 - F.cosine_similarity(f, self.ref_feat, dim=0))
        return loss, float(t.max().detach())


def range_bounds(clean_u8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per-pixel admissible range [lo, hi] of the poisoned value. A pixel that
    is not already at 0 or 255 must stay in [1, 254]: the attack never creates
    new saturated pixels (no clipping artefacts, no visible saturation)."""
    lo = np.where(clean_u8 == 0, 0, 1).astype(np.float32)
    hi = np.where(clean_u8 == 255, 255, 254).astype(np.float32)
    return lo, hi


def _project(clean_u8: np.ndarray, adv_255: np.ndarray, eps255: int) -> np.ndarray:
    """Round, project on the L-infinity ball and on the admissible range."""
    c = clean_u8.astype(np.float32)
    lo, hi = range_bounds(clean_u8)
    lo, hi = np.maximum(lo, c - eps255), np.minimum(hi, c + eps255)
    return np.clip(np.rint(adv_255), lo, hi).astype(np.uint8)


def _quantise(clean_u8: np.ndarray, adv01, eps255: int) -> np.ndarray:
    adv = adv01.detach().squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0
    return _project(clean_u8, adv, eps255)


def targeted_attack(det: Detector, image: np.ndarray, target: int | str, method: str = "pgd",
                    epsilon: float = DEFAULT_EPSILON, steps: int | None = None,
                    alpha: float | None = None, seed: int = SEED, reference: np.ndarray | None = None,
                    feature_weight: float = 1.0, source: Detection | None = None,
                    success_threshold: float = SUCCESS_CONFIDENCE, early_stop: bool = True) -> AttackResult:
    """Run one targeted attack and validate it on the quantised output."""
    import torch

    check_rgb(image)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if not 0 < epsilon <= 64 / 255:
        raise ValueError("epsilon must be in (0, 64/255]")
    target_id = det.class_id(target) if isinstance(target, str) else int(target)
    if target_id is None or not 0 <= target_id < det.num_classes:
        raise ValueError(f"unknown target class: {target!r}")

    t0 = time.perf_counter()
    clean = to_attack_size(image)
    clean_dets = det.detect(clean)
    if source is None:
        source = main_object(clean_dets)
    if source is None:
        raise ValueError("the detector finds no object to attack in this image")
    if source.class_id == target_id:
        raise ValueError("the target label is already the detected label")
    before = object_at(clean_dets, source.bbox)

    eps255 = int(round(epsilon * 255))
    eps = eps255 / 255.0
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    x0 = det.to_tensor(clean)
    lo_np, hi_np = range_bounds(clean)
    lo_t = torch.from_numpy(np.maximum(lo_np, clean.astype(np.float32) - eps255) / 255.0).permute(2, 0, 1)[None].to(x0)
    hi_t = torch.from_numpy(np.minimum(hi_np, clean.astype(np.float32) + eps255) / 255.0).permute(2, 0, 1)[None].to(x0)

    def proj(x):  # projection on the L-infinity ball intersected with the range
        return torch.maximum(torch.minimum(x, hi_t), lo_t)

    objective = _Objective(det, x0, source.bbox, target_id, reference, feature_weight)
    history: list[dict] = []
    best = None  # (target confidence, uint8 image, detections, claim)

    def check(adv_u8, step):
        nonlocal best
        dets = det.detect(adv_u8)
        ok, claim = validate(dets, source.bbox, target_id, success_threshold)
        conf = claim.confidence if ok else 0.0
        history.append({"step": step, "claim": claim.label if claim else None,
                        "confidence": round(claim.confidence, 4) if claim else None, "success": ok})
        # Rank: validated first, then target confidence, then the later step.
        tconf = claim.confidence if claim and claim.class_id == target_id else 0.0
        key = (ok, tconf, step)
        if best is None or key >= best[0]:
            best = (key, adv_u8, dets, claim)
        return ok, conf

    params = {"epsilon": round(eps, 6), "epsilon_255": eps255, "seed": seed,
              "reference_guided": reference is not None,
              "feature_weight": feature_weight if reference is not None else 0.0,
              "success_threshold": success_threshold, "anchors": int(objective.idx.numel())}

    with torch.inference_mode(False), torch.enable_grad():
        if method == "fgsm":
            x = x0.clone().requires_grad_(True)
            loss, _ = objective(x)
            (grad,) = torch.autograd.grad(loss, x)
            adv = proj(x0 - eps * grad.sign())
            check(_quantise(clean, adv, eps255), 1)
            params.update(steps=1, alpha=round(eps, 6))

        elif method == "pgd":
            steps = steps or DEFAULT_PGD_STEPS
            alpha = alpha or max(1 / 255, 2.5 * eps / steps)
            delta = (torch.rand_like(x0) * 2 - 1) * eps
            adv = proj(x0 + delta)
            for i in range(1, steps + 1):
                adv = adv.detach().requires_grad_(True)
                loss, _ = objective(adv)
                (grad,) = torch.autograd.grad(loss, adv)
                adv = adv.detach() - alpha * grad.sign()
                adv = proj(adv)
                if i % 5 == 0 or i == steps:
                    ok, conf = check(_quantise(clean, adv, eps255), i)
                    history[-1]["loss"] = round(float(loss.detach()), 4)
                    # Stop once the attack holds with a margin above the threshold.
                    if early_stop and ok and conf >= min(0.95, success_threshold + 0.15):
                        break
            params.update(steps=i, max_steps=steps, alpha=round(alpha, 6), random_start=True)

    if method == "noise":
        queries = steps or DEFAULT_NOISE_QUERIES
        h, w = clean.shape[:2]
        grid = 8  # noise is drawn on a 1/8-resolution grid, then upsampled
        gh, gw = max(1, h // grid), max(1, w // grid)
        import cv2

        def up(z):
            return cv2.resize(z, (w, h), interpolation=cv2.INTER_NEAREST)

        if reference is not None:
            ref = to_attack_size(reference).astype(np.float32)
            ref = cv2.resize(ref, (w, h))
            hf = ref - cv2.GaussianBlur(ref, (0, 0), 2.0)
            delta = np.sign(hf) * eps255
        else:
            delta = rng.uniform(-eps255, eps255, size=(h, w, 3)).astype(np.float32)

        def evaluate(d):
            adv_u8 = _project(clean, clean.astype(np.float32) + d, eps255)
            with torch.no_grad():
                loss, _ = objective(det.to_tensor(adv_u8))
            return float(loss), adv_u8

        cur_loss, cur_img = evaluate(delta)
        sigma = eps255 * 0.75
        accepted = 0
        for q in range(1, queries + 1):
            z = rng.normal(0, sigma, size=(gh, gw, 3)).astype(np.float32)
            cand = np.clip(delta + up(z), -eps255, eps255)
            loss, img = evaluate(cand)
            if loss < cur_loss:
                delta, cur_loss, cur_img = cand, loss, img
                accepted += 1
            if q % 50 == 0 or q == queries:
                ok, conf = check(cur_img, q)
                history[-1]["loss"] = round(cur_loss, 4)
                if early_stop and ok and conf >= min(0.95, success_threshold + 0.15):
                    break
        params.update(steps=q, max_queries=queries, noise="gaussian", noise_sigma=round(sigma, 3),
                      grid=grid, accepted=accepted,
                      init="reference high-pass sign" if reference is not None else "uniform")

    conf, poisoned, dets, claim = best
    ok, claim = validate(dets, source.bbox, target_id, success_threshold)
    return AttackResult(poisoned=poisoned, clean=clean, method=method, target_class_id=target_id,
                        target_label=det.names[target_id], source=source, params=params,
                        before=before, after=claim, detections=dets, success=ok, history=history,
                        seconds=time.perf_counter() - t0)
