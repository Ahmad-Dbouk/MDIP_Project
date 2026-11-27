# MDIP: Adversarial Image Poisoning, Defensive Restoration and Multimedia Indexing

MDIP project 2026–2027. A tool that

1. **attacks** a pre-trained YOLOv8 detector with targeted, bounded perturbations (noise injection, FGSM, PGD),
2. **repairs** poisoned images with classical image processing (Gaussian, median, bilateral, non-local means, JPEG, edge detection plus morphology) and checks that the correct label comes back,
3. **indexes** every image in a SQLite multimedia database with CBIR descriptors, and **flags** poisoned images automatically by combining three independent signals.

It ships with a command-line interface and a web interface.

---

## 1. Installation (clean machine)

Requirements: Python 3.10–3.12 (tested with 3.11). No GPU needed. A CUDA GPU is used automatically if the installed torch supports it.

```powershell
# Windows PowerShell (from the project folder)
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
# CPU build of PyTorch (about 200 MB). For an NVIDIA GPU use the cu124 index instead.
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv && . .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

The detector weights `yolov8n.pt` are included in the repository. The sample images are in `data/clean/`: `car.jpg` plus 27 images from the public COCO dataset in `data/clean/coco/` (licence in `COCO_LICENSE.txt`).

The commands below use `python`. On Windows, use `.\.venv\Scripts\python.exe` or activate the venv first.

## 2. Quick start

```powershell
python scripts/seed_demo.py --fresh           # demo collection: trusted references + a few attacks, a restoration, flagged uploads
python -m mdip serve                          # open http://127.0.0.1:8000
```

Or start from an empty database with only the trusted references: `python -m mdip init --seed-dir data/clean`.

### Web interface

| Page | What it does |
|---|---|
| **Library** | All records with status filters (unchecked / clean / flagged / poisoned / restored) and a label filter |
| **Ingest** | Drag and drop images. The tool stores the file, runs the detector, computes descriptors and runs the diagnosis |
| **Record** | Image viewer (detections, difference map, Sobel edges, contours, silhouette), diagnosis with its 3 signals, the next workflow step, attack log, filter log, lineage tree, similar images |
| **Retrieval** | Query by text label or query by image |
| **Method** | The algorithms and parameters in use |

The workflow follows the subject:

* **Step 1, ingest.** Upload an image.
* **Step 2, diagnose.** This runs automatically. The verdict and every signal are shown.
* **Step 3.a, de-poison** (for a flagged or poisoned image). Edit the restoration pipeline if you want (the default is the operating point), then run it. The page shows the labels and confidences before and after. The restored image is stored as a child of the poisoned one, with its filter log.
* **Step 3.b, poison** (for a clean image). Type a target such as "truck", or "tree" (which maps to *potted plant*). The tool searches the database by text and shows reference images. Pick one, choose the method and ε, and run. The poisoned image is stored with its full metadata.
* **Step 4, browse and audit.** Use the library filters, the lineage tree, and the attack and filter logs on each record.

### Command line

```powershell
python -m mdip ingest my_photo.jpg                 # Step 1 + Step 2 (diagnosis)
python -m mdip diagnose 12                         # re-run the diagnosis, prints the 3 signals
python -m mdip search truck                        # query by text (trusted records)
python -m mdip poison 12 --reference 5 --method pgd --eps 8    # Step 3.b, the reference sets the target
python -m mdip poison 12 --target "tree" --eps 8               # target given as text
python -m mdip depoison 31                         # Step 3.a with the operating-point pipeline
python -m mdip depoison 31 --pipeline "gaussian:ksize=5;sigma=1,jpeg:quality=75"
python -m mdip query 12 -k 5                       # query by image (record id or --image file)
python -m mdip list --status flagged               # Step 4
python -m mdip show 31                             # full record: detections, attack log, filter log, diagnoses
python -m mdip lineage 31
python -m mdip export 31 out.png
```

## 3. Reproducing the report results

```powershell
python -m mdip.experiments            # all stages, about 1–2 h on a laptop CPU
python -m mdip.experiments --stage defense    # baseline | attack | defense | diagnosis | cbir | figures
```

Everything is written to `results/final/`:

| File | Content |
|---|---|
| `run_config.json` | Versions, seed and every parameter of the run |
| `baseline.csv` | Clean detections (reference) |
| `attacks.csv`, `attacks_summary.csv`, `attacks_log.json` | Part 1: one row per attack (labels, confidences, ε, PSNR, SSIM, L∞, saturation) and the per-step history |
| `defense_sweep.csv`, `defense_summary.csv`, `defense_operating_point.json` | Part 2: every filter × image, recovery rates, SSIM, the selected operating point |
| `diagnosis_signals.csv`, `diagnosis_eval.csv`, `diagnosis_by_eps.csv` | Part 3: signals per image, precision and recall of each decision rule |
| `cbir_eval.csv` | Retrieval precision of each similarity measure |
| `images/clean`, `images/poisoned` | Intermediate images (lossless PNG) |
| `figures/` | Report figures |

Seeds are fixed (`mdip/config.py`, `SEED = 0`). Every attack, filter run and diagnosis also logs its parameters in the database.

### Results at a glance (26 images, target "potted plant", YOLOv8n, CPU)

| | |
|---|---|
| PGD success | 81% at ε = 2/255 · 96% at ε = 4, 8 and 16/255 (SSIM 0.99 / 0.96 / 0.89 / 0.73) |
| FGSM / noise injection success | ≤ 4% / 0% |
| Saturation | 0 new saturated pixels in 260 attacks; uint8 with ‖δ‖∞ = ε exactly |
| Operating point | `bilateral(d=9, σc=50, σs=50)`: recovery 84% (ε = 4), 76% (ε = 8), SSIM 0.92, 100% of clean labels kept |
| Diagnosis (2 of 3 signals) | precision 1.00, no false positive, 95% of successful attacks flagged (original in DB) |

The full discussion is in `docs/MDIP_Report.pdf`.

## 4. Tests

```powershell
python -m pytest tests/test_mdip_core.py tests/test_mdip_workflow.py -q
```

The core tests run without the detector. The workflow tests use the real YOLOv8 weights: an attack bounded by ε that is validated on the decoded PNG, reproducibility, the full ingest → diagnose → poison → de-poison → lineage workflow, and the HTTP API.

## 5. Deliverables

| Deliverable | File |
|---|---|
| Written report | `docs/MDIP_Report.pdf` and `docs/MDIP_Report.docx` (editable). Source: `docs/report*.md`; rebuild with `python scripts/build_report.py && python scripts/build_pdf.py` |
| Presentation (3 min + appendix) | `docs/MDIP_Presentation.pptx` (`python scripts/build_slides.py`) |
| Video, 45 s vertical | `docs/video/MDIP_demo_vertical.mp4`, built from screenshots of the running tool (`python scripts/make_video.py`) |
| Bonus protocol and image set | `docs/bonus_cross_testing.md`, `results/final/bonus/` (`python scripts/prepare_bonus.py`) |
| Live demo | `python scripts/seed_demo.py --fresh` then `python -m mdip serve` |

### Live demo script (2 minutes)

1. **Library:** the collection with its statuses.
2. **Ingest** `results/final/bonus/B_clean.png` and `B_strong_pgd_e16.png` together: one comes out clean (0/3 signals), the other is flagged (3/3).
3. Open the flagged record: the diagnosis panel shows "visual cluster *bus*, detector says *potted plant*". Click **Restore image**: the label goes back to bus.
4. Open `car.jpg` (#1), type **tree**, pick the reference image, and run **PGD ε = 8**. The car becomes a potted plant. Open the poisoned record: comparison, difference map, attack log, lineage.
5. **Retrieval:** search "bus", or query by image.

## 6. Project structure

```
mdip/                 the tool (see mdip/__init__.py for a module map)
  web/static/         browser interface (plain HTML/CSS/JS, no build step)
database/             SQLite database and PNG file store (created by `init`)
data/clean/           clean images used for the experiments
results/final/        experiment outputs (tables, logs, figures)
docs/                 report (md/docx/pdf), slides, video, bonus protocol, figures for the docs
scripts/              seed_demo, prepare_bonus, build_report, build_pdf, build_slides, make_video, make_diagrams
tests/                pytest suites
app.py, src/          earlier Streamlit prototype of Part 1 (kept for reference)
java-restoration/     earlier Java prototype of the Part 2 filters (needs JDK 17; not used by the tool)
```

## 7. Ethics

Adversarial techniques are studied here to understand and defend against them. All experiments use our own images or the public COCO dataset, and only a local copy of YOLOv8. AI assistance was used during development. This is disclosed in the report, as the subject requires.
