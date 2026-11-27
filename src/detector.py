"""YOLO detection with the same RGB image contract as the upload helpers."""

from pathlib import Path

from PIL import Image

if __package__:
    from .utils import validate_rgb_image
else:
    from utils import validate_rgb_image

# Load our Pillow helpers before Ultralytics installs its optional decoder hooks.
from ultralytics import YOLO


MODEL_PATH = Path(__file__).resolve().parents[1] / "yolov8n.pt"


def load_detector():
    """Load the project model independently of the working directory."""
    return YOLO(str(MODEL_PATH))


def detect_image(image, model, confidence=0.25):
    """Detect objects in a uint8 RGB array; keep native image dimensions.

    Ultralytics interprets NumPy inputs as BGR, but PIL inputs as RGB. Pass
    a PIL image so uploads and saved poisoned PNGs retain their real colors.
    YOLO performs its usual aspect-preserving preprocessing internally.
    """
    validate_rgb_image(image)
    return model(Image.fromarray(image), conf=confidence)
