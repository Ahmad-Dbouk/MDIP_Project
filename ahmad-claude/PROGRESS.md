# MDIP project: progress

Read this file first, then `CONTEXT.md` (technical map) and `RESULTS.md` (key numbers).

## Status: complete. Only user actions remain (see the end of this file).

- [x] Environment: `.venv` (Python 3.11, torch 2.15 CPU, ultralytics 8.4). The old broken venv was renamed to `.venv.old-broken`.
- [x] Dataset: `data/clean/` = car.jpg + webp car + 27 coco128 images (`data/clean/coco/`, with licence file)
- [x] Part 1: `mdip/attacks.py` (noise random search, FGSM, PGD; targeted BCE on object anchors; integer projection; no new saturated pixels; reference-guided feature loss)
- [x] Part 2: `mdip/restoration.py` (gaussian, median, bilateral, nlm, jpeg, edge_guided; sobel, laplacian, threshold, opening, closing; ordered logs; contour_reconstruction with seal/fill silhouette)
- [x] Part 3: `mdip/database.py` (SQLite + PNG store, lineage), `descriptors.py` (HSV 240+16 achromatic, CLD, EHD, DCD), `diagnosis.py` (S1 soft-kNN with s >= 0.80, S2 flat-region wavelet sigma >= 2.5, S3 blur instability; 2 of 3), `service.py`
- [x] CLI `python -m mdip ...` and web UI `python -m mdip serve` (FastAPI + hand-written HTML/CSS/JS), checked in Chrome end to end
- [x] Experiments: `python -m mdip.experiments`, results in `results/final/` (CSV, JSON logs, images, figures)
- [x] Tests: `python -m pytest tests -q` gives 33 passed (prototype Streamlit tests skipped when streamlit is absent)
- [x] Report: `docs/MDIP_Report.pdf` and `.docx`, built from `docs/report_intro.md`, `report_method.md`, `report_tail.md` + CSVs by `scripts/build_report.py`, then `scripts/build_pdf.py`
- [x] Slides: `docs/MDIP_Presentation.pptx` (`scripts/build_slides.py`): 6 main + 5 appendix
- [x] Video: `docs/video/MDIP_demo_vertical.mp4` (44.5 s, 1080x1920, H.264), made from real UI screenshots (`scripts/make_video.py`, `docs/video/shots.json`)
- [x] Bonus: protocol `docs/bonus_cross_testing.md`, images `results/final/bonus/`, preliminary Claude check `results/final/bonus/claude_check.md`
- [x] Demo DB: `python scripts/seed_demo.py --fresh` (35 records; reset to this state before a live demo)

## Things only the user can do
1. Bonus: run the protocol on ChatGPT, Gemini and claude.ai (new chat per image, take screenshots), then fill in the table in `docs/bonus_cross_testing.md` and report section 8.
2. Report section 11 (AI use): complete the paragraph marked *[Author: ...]*. Check the author line in `docs/report_intro.md`.
3. After editing the report sources: `python scripts/build_report.py` then `python scripts/build_pdf.py`.
4. Optional: re-record the video as a real screen recording (OBS, vertical crop) following the "Live demo script" in README.md. The current video is an animated sequence of real screenshots.
5. Optional: delete `.venv.old-broken` (the unusable copy of the original venv).

## Known limitations (also in report section 9)
- Small evaluation set (26 images). Thresholds were selected on the same set.
- S1 only works when the image's original (or a near-duplicate) is in the database.
- Non-adaptive attacker. Edge-based silhouettes fail on textured scenes.

## Decisions log
- New code is in `mdip/`. The earlier Streamlit prototype (`app.py`, `src/`) and the Java prototype (`java-restoration/`, needs JDK 17; the machine has Java 8) were kept untouched.
- No git commits were made.
- The UI shows dates only (no times) in its tables, for compactness.
