"""Reusable PSNR/SSIM evaluation and the original command-line report."""

import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

if __package__:
    from .utils import validate_rgb_image
else:
    from utils import validate_rgb_image


def calculate_attack_metrics(original: np.ndarray, poisoned: np.ndarray) -> dict:
    """Measure matching uint8 RGB images using the original metric settings."""
    validate_rgb_image(original)
    validate_rgb_image(poisoned)
    if original.shape != poisoned.shape:
        raise ValueError("Metric images must have the same dimensions.")
    if min(original.shape[:2]) < 7:
        raise ValueError("SSIM requires images at least 7 × 7 pixels.")

    # Identical images legitimately have infinite PSNR; suppress only that warning.
    with np.errstate(divide="ignore"):
        psnr = peak_signal_noise_ratio(original, poisoned, data_range=255)
    ssim = structural_similarity(original, poisoned, channel_axis=2, data_range=255)
    return {"psnr": float(psnr), "ssim": float(ssim)}


def main() -> None:
    """Retain the existing baseline report when invoked as a script."""
    import cv2

    clean_path = "data/clean/car.jpg"
    poisoned_path = "data/poisoned/car_targeted_poisoned.jpg"
    clean = cv2.imread(clean_path)
    poisoned = cv2.imread(poisoned_path)
    if clean is None or poisoned is None:
        raise FileNotFoundError(f"Unable to read {clean_path} or {poisoned_path}.")

    clean = cv2.resize(clean, (640, 640))
    clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
    poisoned = cv2.cvtColor(poisoned, cv2.COLOR_BGR2RGB)
    metrics = calculate_attack_metrics(clean, poisoned)

    print("-------------------------")
    print("Attack Metrics")
    print("-------------------------")
    print("PSNR:", round(metrics["psnr"], 3))
    print("SSIM:", round(metrics["ssim"], 4))
    print("Epsilon:", "8/255")


if __name__ == "__main__":
    main()
