"""YOLOv8 wrapper.

Two model instances are kept: Ultralytics' predictor fuses and freezes the
network it serves, so gradient-based attacks use a second, untouched copy.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from .config import DETECTION_CONFIDENCE, LABEL_SYNONYMS, MATCH_IOU, MODEL_PATH
from .imaging import check_rgb


@dataclass
class Detection:
    class_id: int
    label: str
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels

    def as_dict(self) -> dict:
        return {
            "class_id": self.class_id,
            "label": self.label,
            "confidence": round(float(self.confidence), 5),
            "bbox": [round(float(v), 2) for v in self.bbox],
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Detection":
        return cls(int(d["class_id"]), d["label"], float(d["confidence"]), tuple(d["bbox"]))


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def scale_box(box, from_shape, to_shape):
    sy, sx = to_shape[0] / from_shape[0], to_shape[1] / from_shape[1]
    return (box[0] * sx, box[1] * sy, box[2] * sx, box[3] * sy)


def object_at(detections: list[Detection], box, min_iou: float = MATCH_IOU) -> Detection | None:
    """The detector's claim about the object in ``box``: the most confident
    detection overlapping it. NMS keeps one box per class, so if two classes
    compete for the same object the stronger one is what a user would read."""
    hits = [d for d in detections if iou(d.bbox, box) >= min_iou]
    return max(hits, key=lambda d: d.confidence, default=None)


class Detector:
    def __init__(self, weights=MODEL_PATH, device: str | None = None):
        import torch
        from ultralytics import YOLO

        self.weights = str(weights)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._infer = YOLO(self.weights)
        self._grad = YOLO(self.weights)
        self.net = self._grad.model.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.names: dict[int, str] = dict(self._infer.names)
        self.lock = threading.RLock()
        self.model_name = f"YOLOv8n ({self.weights.split('/')[-1].split(chr(92))[-1]})"

    # ------------------------------------------------------------------ labels
    @property
    def num_classes(self) -> int:
        return len(self.names)

    def class_id(self, label: str) -> int | None:
        label = resolve_label(label)
        for k, v in self.names.items():
            if v == label:
                return k
        return None

    # --------------------------------------------------------------- inference
    def detect(self, image: np.ndarray, conf: float = DETECTION_CONFIDENCE) -> list[Detection]:
        """Standard Ultralytics inference on RGB pixels (passed as PIL so that
        Ultralytics does not reinterpret the array as BGR)."""
        check_rgb(image)
        with self.lock:
            results = self._infer.predict(Image.fromarray(image), conf=conf, verbose=False,
                                          device=self.device)
        out = []
        for r in results:
            if r.boxes is None:
                continue
            for cls, cf, xyxy in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                out.append(Detection(int(cls), self.names[int(cls)], float(cf), tuple(xyxy)))
        out.sort(key=lambda d: d.confidence, reverse=True)
        return out

    # ------------------------------------------------- differentiable forward
    def to_tensor(self, image: np.ndarray):
        import torch

        t = torch.from_numpy(np.ascontiguousarray(image)).to(self.device, torch.float32) / 255.0
        return t.permute(2, 0, 1).unsqueeze(0)

    def raw_scores(self, x):
        """Return (boxes_xywh [N,4], class_scores [nc,N]) for a (1,3,H,W) input
        in [0,1]. Class scores are the sigmoid outputs Ultralytics thresholds."""
        out = self.net(x)
        pred = out[0] if isinstance(out, (list, tuple)) else out
        pred = pred[0]
        return pred[:4].T, pred[4:]

    def features(self, x, layer: int = 9):
        """Global-average-pooled activations of one backbone layer (default:
        SPPF, the end of the backbone). Used to steer attacks towards a
        reference image."""
        feats = {}

        def hook(_m, _i, o):
            feats["f"] = o

        handle = self.net.model[layer].register_forward_hook(hook)
        try:
            self.net(x)
        finally:
            handle.remove()
        return feats["f"].mean(dim=(2, 3)).flatten()


def main_object(detections: list[Detection]) -> Detection | None:
    """"The object in the image": the largest confident detection (area x
    confidence among detections >= 0.4, else among all). Used everywhere a
    single label per image is needed (attack source, record label, CBIR)."""
    strong = [d for d in detections if d.confidence >= 0.4] or detections
    if not strong:
        return None
    return max(strong, key=lambda d: (d.bbox[2] - d.bbox[0]) * (d.bbox[3] - d.bbox[1]) * d.confidence)


def resolve_label(text: str) -> str:
    t = (text or "").strip().lower()
    return LABEL_SYNONYMS.get(t, t)


def draw_detections(image: np.ndarray, detections: list[Detection], highlight: str | None = None) -> np.ndarray:
    """Annotate a copy of the image with plain boxes and labels."""
    out = image.copy()
    h, w = out.shape[:2]
    thick = max(2, int(round(max(h, w) / 320)))
    scale = max(0.45, max(h, w) / 1100)
    for d in detections:
        x1, y1, x2, y2 = (int(round(v)) for v in d.bbox)
        color = (215, 38, 38) if highlight and d.label == highlight else (20, 110, 190)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thick)
        text = f"{d.label} {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        ty = max(th + base + 2, y1)
        cv2.rectangle(out, (x1, ty - th - base - 2), (x1 + tw + 6, ty), color, -1)
        cv2.putText(out, text, (x1 + 3, ty - base - 1), cv2.FONT_HERSHEY_SIMPLEX, scale,
                    (255, 255, 255), 1, cv2.LINE_AA)
    return out
