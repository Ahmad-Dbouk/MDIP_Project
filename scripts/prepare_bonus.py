"""Prepare the image set for the cross-testing bonus (docs/bonus_cross_testing.md).

For two clean images, generate a subtle (eps 4/255) and a strong (eps 16/255)
PGD attack, validate both against YOLOv8 and write them, with a manifest, to
results/final/bonus/.

    python scripts/prepare_bonus.py
"""

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdip.attacks import targeted_attack  # noqa: E402
from mdip.config import RESULTS_DIR, seed_everything  # noqa: E402
from mdip.detector import Detector  # noqa: E402
from mdip.imaging import load_image, save_png  # noqa: E402
from mdip.metrics import quality  # noqa: E402

CASES = [("A", ROOT / "data/clean/car.jpg", "potted plant"),
         ("B", ROOT / "data/clean/coco/000000000471.jpg", "potted plant")]


def main():
    seed_everything()
    det = Detector()
    out = RESULTS_DIR / "bonus"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path, target in CASES:
        img = load_image(path)
        for variant, eps in (("subtle_pgd_e4", 4), ("strong_pgd_e16", 16)):
            r = targeted_attack(det, img, target, method="pgd", epsilon=eps / 255, steps=80)
            if variant.startswith("subtle"):
                save_png(r.clean, out / f"{name}_clean.png")
                rows.append({"file": f"{name}_clean.png", "yolo_label": r.source.label,
                             "yolo_conf": round(r.source.confidence, 3), "target": "", "eps_255": 0,
                             "psnr": "", "ssim": 1.0, "attack_success": ""})
            save_png(r.poisoned, out / f"{name}_{variant}.png")
            q = quality(r.clean, r.poisoned)
            rows.append({"file": f"{name}_{variant}.png", "yolo_label": r.after.label if r.after else "none",
                         "yolo_conf": round(r.after.confidence, 3) if r.after else "", "target": target,
                         "eps_255": eps, "psnr": q["psnr"], "ssim": q["ssim"], "attack_success": r.success})
            print(rows[-1])
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
