"""Paths and default parameters. Every stage reads its defaults from here so
that experiment logs can record exactly which values were used."""

from pathlib import Path
import os
import random

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = Path(os.environ.get("MDIP_MODEL", ROOT / "yolov8n.pt"))
DATA_DIR = Path(os.environ.get("MDIP_DATA", ROOT / "database"))
DB_PATH = DATA_DIR / "mdip.sqlite"
STORE_DIR = DATA_DIR / "store"
RESULTS_DIR = ROOT / "results" / "final"

SEED = 0

# Detector
DETECTION_CONFIDENCE = 0.25      # Ultralytics default; anything below is not reported
MATCH_IOU = 0.45                 # box overlap needed to say "same object"

# Attack geometry: the long side is 640 and both sides are multiples of 32, so
# Ultralytics' rectangular letterbox adds no padding and the attack sees exactly
# the tensor the detector will see at inference time.
ATTACK_LONG_SIDE = 640
STRIDE = 32

# Attack defaults
DEFAULT_EPSILON = 8 / 255
DEFAULT_PGD_STEPS = 40
DEFAULT_NOISE_QUERIES = 400
SUCCESS_CONFIDENCE = 0.50        # see report section 1.5 for the justification

# Restoration operating point (chosen from the parameter study, report section 2.4)
DEFAULT_RESTORATION = [{"op": "bilateral", "d": 9, "sigma_color": 50.0, "sigma_space": 50.0}]

# Synonyms for text queries. COCO has no "tree" class; the closest vegetation
# class the detector knows is "potted plant".
LABEL_SYNONYMS = {
    "tree": "potted plant",
    "plant": "potted plant",
    "flower": "potted plant",
    "automobile": "car",
    "vehicle": "car",
    "lorry": "truck",
    "puppy": "dog",
    "kitten": "cat",
    "plane": "airplane",
    "aeroplane": "airplane",
    "motorbike": "motorcycle",
    "bike": "bicycle",
    "human": "person",
    "people": "person",
    "man": "person",
    "woman": "person",
    "television": "tv",
    "sofa": "couch",
    "ship": "boat",
}


def seed_everything(seed: int = SEED) -> None:
    """Fix every random source used by the project."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # torch is only needed for attacks
        pass
