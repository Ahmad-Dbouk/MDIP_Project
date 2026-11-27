"""Image I/O. Every function works on RGB uint8 arrays of shape (H, W, 3)."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .config import ATTACK_LONG_SIDE, STRIDE


def check_rgb(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("image must have shape (H, W, 3)")
    if image.dtype != np.uint8:
        raise ValueError("image must be uint8 RGB in [0, 255]")
    return image


def load_image(source) -> np.ndarray:
    """Decode bytes, a path or a file object; apply EXIF orientation; return RGB."""
    if isinstance(source, (bytes, bytearray)):
        source = io.BytesIO(source)
    try:
        with Image.open(source) as img:
            img = ImageOps.exif_transpose(img)
            return np.array(img.convert("RGB"), dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"cannot decode image: {exc}") from exc


def png_bytes(image: np.ndarray) -> bytes:
    check_rgb(image)
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    return buf.getvalue()


def jpeg_bytes(image: np.ndarray, quality: int = 90) -> bytes:
    check_rgb(image)
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="JPEG", quality=int(quality))
    return buf.getvalue()


def save_png(image: np.ndarray, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(png_bytes(image))
    return path


def pixel_hash(image: np.ndarray) -> str:
    """SHA-256 of the raw pixels plus shape (independent of the file format)."""
    check_rgb(image)
    h = hashlib.sha256()
    h.update(np.asarray(image.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(image).tobytes())
    return h.hexdigest()


def attack_geometry(height: int, width: int) -> tuple[int, int]:
    """Size (h, w) used by attacks: long side 640, both sides multiples of 32."""
    scale = ATTACK_LONG_SIDE / max(height, width)
    h = max(STRIDE, int(round(height * scale / STRIDE)) * STRIDE)
    w = max(STRIDE, int(round(width * scale / STRIDE)) * STRIDE)
    return h, w


def to_attack_size(image: np.ndarray) -> np.ndarray:
    """Resize to the attack geometry. A no-op when the image already has it."""
    check_rgb(image)
    h, w = attack_geometry(*image.shape[:2])
    if image.shape[:2] == (h, w):
        return image.copy()
    interp = cv2.INTER_AREA if h < image.shape[0] else cv2.INTER_LINEAR
    return cv2.resize(image, (w, h), interpolation=interp)


def amplified_difference(clean: np.ndarray, other: np.ndarray, k: float = 10.0) -> np.ndarray:
    """|other - clean| * k, clipped to [0, 255], for visualising perturbations."""
    check_rgb(clean)
    check_rgb(other)
    if clean.shape != other.shape:
        raise ValueError("images must have the same shape")
    diff = np.abs(other.astype(np.int16) - clean.astype(np.int16)).astype(np.float32)
    return np.clip(diff * k, 0, 255).astype(np.uint8)


def signed_difference(clean: np.ndarray, other: np.ndarray, k: float = 10.0) -> np.ndarray:
    """128 + (other - clean) * k: grey means no change, keeps the sign visible."""
    diff = other.astype(np.float32) - clean.astype(np.float32)
    return np.clip(128 + diff * k, 0, 255).astype(np.uint8)


def thumbnail(image: np.ndarray, long_side: int = 320) -> np.ndarray:
    h, w = image.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return image
    return cv2.resize(image, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
