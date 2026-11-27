"""Image I/O and presentation helpers shared by the MDIP interface."""

from io import BytesIO
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from PIL.Image import open as open_image


def validate_rgb_image(image: np.ndarray) -> np.ndarray:
    """Check the common image contract without changing pixel values."""
    if not isinstance(image, np.ndarray):
        raise TypeError("Image must be a NumPy array.")
    if image.ndim != 3 or image.shape[2] != 3 or min(image.shape[:2]) == 0:
        raise ValueError("Image must have non-empty height, width, and three RGB channels.")
    if image.dtype != np.uint8:
        raise ValueError("Image must contain uint8 RGB values in the range 0–255.")
    return image


def load_image(source: bytes | BinaryIO | str | Path) -> np.ndarray:
    """Decode an image, apply its camera orientation, and return RGB pixels."""
    if isinstance(source, bytes):
        source = BytesIO(source)
    elif not isinstance(source, (str, Path)) and not hasattr(source, "read"):
        raise TypeError("Image source must be bytes, a file object, or a file path.")

    try:
        # Keep Pillow's decoder: YOLO patches Image.open with an optional HEIF
        # auto-installer, which should not run when an ordinary upload is corrupt.
        with open_image(source) as opened:
            # Decode while the source is open; a copy owns its pixel storage.
            oriented = ImageOps.exif_transpose(opened)
            return np.array(oriented.convert("RGB"), dtype=np.uint8, copy=True)
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError(f"Unable to load image: {exc}") from exc


def save_image(image: np.ndarray, path: str | Path) -> Path:
    """Save RGB pixels using the requested extension (.png is lossless)."""
    validate_rgb_image(image)
    destination = Path(path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(image).save(destination)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Unable to save image to {destination}: {exc}") from exc
    return destination


def format_yolo_predictions(results) -> list[dict]:
    """Convert Ultralytics Results into plain, confidence-sorted records."""
    predictions = []
    for result in results:
        boxes = result.boxes
        if boxes is None:
            continue
        names = result.names
        for box in boxes:
            class_id = int(box.cls[0])
            if isinstance(names, dict):
                label = names.get(class_id, str(class_id))
            else:
                label = names[class_id]
            predictions.append(
                {
                    "class_id": class_id,
                    "label": str(label),
                    "confidence": float(box.conf[0]),
                    "bbox": [float(coordinate) for coordinate in box.xyxy[0]],
                }
            )
    return sorted(predictions, key=lambda item: item["confidence"], reverse=True)


def difference_map(
    original: np.ndarray, poisoned: np.ndarray, amplification: float = 10
) -> np.ndarray:
    """Visualize absolute RGB changes, amplified for visibility (black = none)."""
    validate_rgb_image(original)
    validate_rgb_image(poisoned)
    if original.shape != poisoned.shape:
        raise ValueError("Difference map images must have the same dimensions.")
    if not np.isfinite(amplification) or amplification <= 0:
        raise ValueError("Difference amplification must be a positive finite number.")
    # uint8 subtraction wraps around; signed arithmetic preserves small changes.
    difference = np.abs(poisoned.astype(np.int16) - original.astype(np.int16))
    return np.clip(difference * amplification, 0, 255).astype(np.uint8)
