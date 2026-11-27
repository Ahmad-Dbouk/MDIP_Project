# MDIP Part 2: Defensive Restoration

Part 2 is an addition to the existing Python/Streamlit application. All new pixel
processing runs in Java. Python handles image transport, UI, evaluation and calls
to the existing YOLO inference and PSNR/SSIM helpers. There are no new third-party
dependencies and no Part 3 database implementation.

## Use

1. Start the existing app with `.\.venv\Scripts\python.exe -m streamlit run app.py`.
2. Select **Defensive Restoration** in the existing workspace selector.
3. Upload a poisoned image and its matching clean original. Inspect the genuine
   clean YOLO baseline and confirm that this is the exact original and its label
   is correct. Prior filter logs are checked for matching RGB image hashes;
   mismatched originals are rejected before recovery/SSIM evaluation. For a new
   pair without prior hashes, verification is explicitly user confirmation only.
   Filtering also works without a clean reference, without recovery/SSIM claims.
4. Choose operations in execution order and their parameters, then apply them.
   For contours, try Gaussian or median → Sobel or Laplacian → opening → closing.
5. **Run parameter sweep** compares 22 denoising configurations. Download the CSV,
   ordered JSON logs, and individual filtered PNGs. Each run also saves a uniquely
   named PNG and JSON under `data/restored/`. Existing files are never overwritten.

Java JDK 17 or later is required, with both `java` and `javac` on PATH. The bridge
compiles the standalone module on first use into an ignored, content-addressed
`build/` directory. It uses argument lists, unique per-call directories, bounded
subprocess timeouts, and no network or shell calls. The original two workspaces
do not import or require the Java bridge.

## Processing definitions and defaults

All filters preserve image dimensions and leave input pixels unchanged. Borders
replicate the nearest image pixel. Output is lossless RGB PNG.

| Operation | Definition | Configurable parameters |
| --- | --- | --- |
| Gaussian | Normalized separable Gaussian convolution in RGB; rounding after both passes | Odd kernel 1–15 (default 3), sigma 0.1–10 (default 1) |
| Median | Independent median of each RGB channel in a square neighborhood | Odd window 1–15 (default 3) |
| Sobel | Standard 3×3 horizontal/vertical derivatives on BT.601 grayscale; gradient magnitude, clipped to 0–255 | Fixed 3×3 |
| Laplacian | Four-neighbor 3×3 grayscale Laplacian; absolute response, clipped to 0–255 | Fixed 3×3 |
| Opening | Square erosion followed by dilation, independently per channel | Odd kernel 1–9 in UI (default 3) |
| Closing | Square dilation followed by erosion, independently per channel | Odd kernel 1–9 in UI (default 3) |

On edge maps, all three RGB channels have the same grayscale value; opening
removes isolated bright speckle and closing seals small dark gaps. These operations
do not guarantee the true silhouette or successful YOLO recovery. Edge maps can
discard useful color/texture, so they are explicitly labeled diagnostic outputs.

The sweep evaluates Gaussian kernels {3,5,7,9} × sigma {0.5,1,1.5,2}, and median
windows {3,5,7,9,11,15}. It does not add the optional third baseline. Larger kernels or
sigma may remove adversarial detail but also destroy object detail.

## Recovery and parameter selection

The existing `app.predict` → `detect_image` service, weights, RGB input handling,
native detection preprocessing and 25% detector threshold are reused unchanged.
The highest-confidence clean detection is the reference object: the user must
confirm that its clean label is correct. Predictions from the same scene/crop
are associated with its box using a minimum IoU of 0.30. The strongest-confidence
overlapping detection represents the result; overlap breaks confidence ties.
This is a correspondence heuristic, not tracking.
When dimensions differ, reference-box x/y coordinates are scaled independently.

Recovery means that a spatially corresponding clean-class detection meets the
selected confidence and outranks every overlapping different-class detection.
A confidence tie is ambiguous. A weaker car box cannot override a stronger truck
box merely because its coordinates overlap slightly better. This affects only
Part 2 evaluation, not YOLO/NMS output. All raw detections remain visible, including
wrong labels. The confidence defaults to 25%, adjustable upward without changing
the detector threshold. Missing matches and wrong labels fail. Clean references
below the selected confidence and poisoned detections already meeting the clean
label/confidence are excluded from the recovery denominator. The full status,
before/after matches, thresholds and predictions remain in each log.

The UI evaluates one image pair at a time, so each eligible pipeline has recovery
rate 0% or 100%, with its denominator explicitly shown as one. These are not
dataset-wide rates. If no parameter recovers the object, no successful operating
point is reported. Otherwise the best point is the recovered configuration with
the highest SSIM to the clean original. Best-on-one-pair is not a general optimum.

SSIM and PSNR reuse `calculate_attack_metrics`. If clean/poisoned sizes differ,
Java bilinear resizing aligns the clean reference for metrics; its log is nested
in each filter log. A separate inference on this aligned clean reference exposes
resize-induced baseline changes. Native clean inference remains unchanged.
An unstable resized baseline produces a warning; recovery can still be measured
against the verified native label, but cannot establish that poisoning alone
caused the initial error. Inputs
must have the same scene and crop; resizing cannot align unrelated images. SSIM
is unavailable below 7×7 pixels. Infinite PSNR is represented by JSON null plus
an explicit `psnr_infinite` flag, keeping logs valid for future database import.

## Ordered logs

Each Java processing call returns schema-versioned JSON with UUID, UTC timestamp,
engine version, input/output PNG SHA-256, dimensions, border handling, ordered
operation/parameter objects, and processing duration. Hashes describe the exact
RGB PNG files exchanged with Java, rather than the original JPEG upload bytes.
The bridge adds clean-reference alignment, actual clean/poisoned/filtered YOLO
predictions, recovery assessment and metrics. JSON logs are flat run records with
nested operation records, ready for a future Part 3 importer; no database is used.
Updated runs include `evaluation_version: dominant-overlapping-label-v2`, explicit
clean verification, aligned-clean predictions, baseline stability and overlapping
candidate IoUs. Old logs are preserved with their original evaluations.
Exact clean, poisoned-input and aligned metric-reference RGB PNG snapshots are
saved under `data/restored/references/<sha256>.png`. Logs store their paths and
hashes for future lineage import. Existing reference files are verified and never
overwritten. Pair provenance is not automatically proven by user confirmation.

## Files and preservation

New implementation files:

- `java-restoration/src/mdip/restoration/DefensiveRestorationService.java`: all
  six filters, metric-reference resize, command-line PNG transport and Java logs.
- `src/java_restoration.py`: build and file-based Java IPC only.
- `src/restoration_ui.py`: separate workspace, existing detector/metric calls,
  recovery evaluation, parameter sweep, tables, previews, saving and downloads.
- `java-restoration/test/mdip/restoration/RestorationTests.java`: numerical tests.
- `tests/test_restoration.py`: bridge, recovery and real Streamlit integration tests.
- `java-restoration/.gitignore` and this README: ignored builds and documentation.

Only `app.py` was changed among pre-existing files: one additional radio option
and a six-line lazy route to the new workspace. Existing detector/attack modules,
model weights, dependencies, confidence thresholds and all original tests were
left unchanged. Do not confuse pre-existing uncommitted changes against Git HEAD
with the Part 2 changes: the starting working tree was already dirty.

The development branch is `part2-defensive-restoration-20261028-233655`.
`backups/before-part2-20261028-233655/` contains the pre-Part-2 project ZIP,
uncommitted tracked patch, Git status/HEAD/branch records, original `app.py`, and
the isolated `part2-ui.patch`. The ZIP excludes `.git`, `.venv` and `backups`.

## Validation performed

The updated 22-configuration sweep and verified-baseline UI passed **45 Python
tests**, including the original 32 tests, on October 29, 2026. Output is in
`results/part2_sweep_regression.log`. Added regressions cover stronger competing
labels, confidence ties, unrelated boxes, verification of prior clean-image
hashes, preservation of all predictions, saved reference snapshots and the
expanded Gaussian/median ranges. The existing Java algorithms were unchanged.

On the supplied environment, the Java numerical harness passed **37 checks** and
the Python suite passed **40 tests**, including all **32 original tests**. Tests
executed clean detection, actual targeted attack, saving/reuploading PNG pixels,
labels/confidences/boxes, corrupt uploads, six filters, ordered log/hash integrity,
parameter validation, no input mutation, reference resizing, real YOLO sweeps,
stale-result invalidation and returning to the two original workspaces.
`results/part2_checks.log` contains the executed Python test output. Python emits
an existing temporary-directory cleanup permission error at interpreter exit;
the test run reports OK and exit code 0. Existing Streamlit deprecation notices
also remain; no unrelated API refactor was performed.

A separate actual study on `data/clean/car.jpg` and a freshly generated targeted
PNG is saved in `results/part2_parameter_study.csv` and `.json`, with console
output in `results/part2_study_run.log`. Of 12 configurations, one recovered the
matching car: median 7×7, confidence 0.4065, SSIM 0.90866, PSNR 28.9143 dB at a
25% recovery confidence. The other configurations did not recover it. This is
one pair, not a 1/12 dataset recovery estimate. The JSON identifies the generated
poisoned PNG and all individual saved run IDs; compare the full predictions when
interpreting results.

Repeat checks from the project root (PowerShell):

```powershell
New-Item -ItemType Directory -Path java-restoration/build/test-classes -Force | Out-Null
javac --release 17 -d java-restoration/build/test-classes java-restoration/src/mdip/restoration/DefensiveRestorationService.java java-restoration/test/mdip/restoration/RestorationTests.java
java '-Djava.awt.headless=true' -cp java-restoration/build/test-classes mdip.restoration.RestorationTests
.\.venv\Scripts\python.exe -B -m unittest discover -s tests -v
```

## Disable/revert Part 2 without losing prior work

The UI-only reverse patch was checked against the completed application:

```powershell
git apply --reverse --check backups/before-part2-20261028-233655/part2-ui.patch
git apply --reverse backups/before-part2-20261028-233655/part2-ui.patch
```

Run the second command only if the first succeeds. It removes only the Part 2
workspace option and route, preserving the pre-existing uncommitted Part 1 work.
Keep new module files and generated outputs archived if desired; they are inert
without the route. If later edits conflict, stop and compare with the original
`app-before-integration.py`; do not overwrite later work. Switching branches alone
does not undo uncommitted changes. Do not use reset/clean/restore to Git HEAD.
