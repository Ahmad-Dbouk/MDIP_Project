# Technical context for future sessions

## Environment
- Windows 11, GTX 1650 (4 GB). The internet is slow (~300 KB/s), so the CPU build of torch is used. CUDA would work on this GPU, but its 2.5 GB download was not practical.
- Python 3.11 venv: `.venv\Scripts\python.exe`. The old broken venv (Python 3.14 from another PC) was moved to `.venv.old-broken`. It can be deleted.
- Only Java 8 is installed. The older Java Part 2 prototype (`java-restoration/`, needs JDK 17) does not run here and is not used by the new tool.

## Layout (new code)
```
mdip/                  main package (python -m mdip ...)
  config.py            paths, seed, thresholds, label synonyms (tree -> potted plant)
  imaging.py           RGB uint8 I/O, attack geometry (long side 640, multiples of 32), hashes
  detector.py          YOLOv8 wrapper: detect(), raw_scores() and features() for gradients, draw
  attacks.py           noise (random search), fgsm, pgd; shared targeted BCE loss on object anchors
  metrics.py           PSNR, SSIM, perturbation stats
  restoration.py       OPS registry, run_pipeline -> (img, ordered log), contour_reconstruction
  descriptors.py       HSV 15x4x4 chromatic + 16 achromatic bins (256), MPEG-7 CLD (12), EHD (80), DCD; combined similarity
  database.py          SQLite schema (images/attacks/detections/filter_logs/descriptors/diagnoses)
  diagnosis.py         S1 CBIR kNN conflict, S2 wavelet noise sigma, S3 blur instability; >= 2 of 3
  service.py           workflow: ingest/diagnose/poison/depoison/query/record
  cli.py               argparse CLI
  web/server.py        FastAPI API, web/static/ = hand-written HTML/CSS/JS UI
  experiments.py       report experiments -> results/final/
  figures.py           matplotlib figures
database/              mdip.sqlite + store/ (PNG files) for the demo collection
data/clean/coco/       27 COCO images (coco128 subset, public dataset) + data/clean/car.jpg
tests/test_mdip_*.py   pytest tests for the new package
```
The old code (`app.py`, Streamlit, `src/`, `tests/test_*.py`) was kept unchanged.

## Key design choices
- The attack works at the "attack geometry" size, so YOLO's letterbox adds no padding. What the attack optimises is exactly what inference sees.
- The perturbation is rounded and projected in integer space. Output is uint8, with |delta| <= eps*255 and no post-clipping. Pixels that are not already 0/255 are kept in [1, 254], so the attack creates no new saturated pixels.
- Success means the most confident detection with IoU >= 0.45 against the source box has the target label at conf >= 0.5.
- Reference-guided attack: the target label comes from the reference image's main detection, plus a cosine feature loss on the SPPF (layer 9) global-average-pooled features.
- Main object = largest area x confidence detection among those with conf >= 0.4 (`detector.main_object`). Used everywhere, including the DB `top_label` and the S1 vote.
- Similarity S = 0.5*HI(HSV) + 0.25*(1 - dCLD/255) + 0.25*(1 - dEHD/32).
- Diagnosis thresholds: S1 soft kNN (k=5) with nearest s >= 0.80; S2 flat-region (15% flattest blocks) Haar HH sigma >= 2.5; S3 label flip under >= 2 of {gaussian 5/1.0, median 3, JPEG 75}. See RESULTS.md for why.
- Default restoration (operating point) = bilateral d=9, sigma 50/50 (`config.DEFAULT_RESTORATION`).
- Docs are generated: edit `docs/report_*.md`, then run `scripts/build_report.py` and `scripts/build_pdf.py`. Do not hand-edit `docs/report.md`.

## Commands
- `python -m mdip init --seed-dir data/clean`, then `python -m mdip serve` and open http://127.0.0.1:8000
- `python -m mdip.experiments` writes the full report data to results/final
- `python -m pytest tests -q`
