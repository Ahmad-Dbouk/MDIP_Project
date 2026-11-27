# Adversarial Image Poisoning, Defensive Restoration & Multimedia Indexing

MDIP Project 2026–2027 · Faculty of Engineering, Department of Computer and Communication

**Author:** Ahmad Dbouk · **Repository:** project root (`README.md` has the run instructions)

## Abstract

We build the full loop around adversarial examples for object detection. **(1) Attack.** Targeted perturbations bounded in L∞ make a pre-trained YOLOv8n detector report a chosen false label. On 26 images, PGD reaches the target "potted plant" (our stand-in for "tree") in 96% of cases at ε = 4/255 with SSIM 0.962, while FGSM and gradient-free noise injection almost never do. **(2) Repair.** Classical filters (Gaussian, median, bilateral, non-local means, JPEG) are compared in a parameter study of 31 pipelines. The operating point, `bilateral(d=9, sigma_color=50.0, sigma_space=50.0)`, restores the correct label on 76% of images poisoned at ε = 8/255 and keeps 100% of clean predictions. Sobel/Laplacian edges with opening and closing recover the object's silhouette. **(3) Detect at scale.** A SQLite multimedia database indexes every image with an HSV histogram and MPEG-7 descriptors. It keeps the lineage original → poisoned → restored, with attack and filter logs. Poisoned images are flagged automatically when at least two of three signals agree: a CBIR cluster/label conflict, high-frequency energy, and instability under mild blurring. With the original in the database, the rule flags 95% of successful attacks with precision 1.00 and no false positive on clean images. Everything is packaged as a CLI and a web interface.

## 1. Introduction

Object detectors can be fooled by perturbations that a human barely sees: a car becomes a "tree" for the model while the picture still looks like a car. This project studies that phenomenon end to end:

* **Part 1:** generate a *targeted*, *bounded* and *validated* adversarial perturbation against YOLOv8, comparing three attacks.
* **Part 2:** sanitize poisoned images with classical image processing and measure when the correct label comes back, and at what cost in fidelity.
* **Part 3:** a multimedia database with content-based retrieval that detects poisoned images automatically and drives an ingest → diagnose → poison/de-poison → audit workflow.

**Data.** 29 clean images: the provided `car.jpg`, a second car photograph, and 27 images from COCO (the public *coco128* sample of the 2017 training set, CC-BY licences listed in `data/clean/coco/COCO_LICENSE.txt`). They were chosen so that one object dominates the scene. 26 images have a main object detected with confidence ≥ 0.5 and form the evaluation set. They cover 15 classes: person, bus, car, giraffe, zebra, train, motorcycle, dog, vase, teddy bear, airplane, stop sign, bear, cat, tv. All experiments run on a laptop CPU (PyTorch 2.15, Ultralytics 8.4, seed 0). `python -m mdip.experiments` reproduces every number in this report.


## 2. System overview

The project is a Python package, `mdip`, with two front ends: a command-line tool (`python -m mdip …`) and a web interface (`python -m mdip serve`). Both call one service layer, so every feature behaves the same in both interfaces.

![Architecture of the tool](img/architecture.png)

| Layer | Module | Role |
|---|---|---|
| Detection | `detector.py` | YOLOv8n (Ultralytics, COCO, 80 classes). Two instances: one for inference, one for differentiable forward passes |
| Attack | `attacks.py` | Targeted noise injection, FGSM and PGD with one shared objective |
| Image processing | `restoration.py` | Ordered filter pipelines with logs, contour reconstruction |
| Indexing | `descriptors.py` | HSV histogram, MPEG-7 Color Layout, Edge Histogram, Dominant Color |
| Storage | `database.py` | SQLite schema plus PNG file store |
| Decision | `diagnosis.py` | Three-signal poisoning detector |
| Workflow | `service.py` | Ingest, diagnose, poison, de-poison, query, browse |
| Interfaces | `cli.py`, `web/` | argparse CLI; FastAPI JSON API plus a hand-written HTML/CSS/JS page |
| Evaluation | `experiments.py`, `figures.py` | Every table and figure in this report |

**Image contract.** Every function exchanges RGB `uint8` arrays. Images are stored as lossless PNG, so the pixels that were measured are exactly the pixels that are saved and re-loaded. A test checks this round trip (`tests/test_mdip_workflow.py`).

**Attack geometry.** Ultralytics letterboxes its inputs. If the attack optimised a 640×640 square while inference padded a rectangle, the attacked tensor and the inferred tensor would differ. Every image is therefore resized once so that its long side is 640 px and both sides are multiples of 32 (`imaging.attack_geometry`). For such an image the letterbox adds no padding, and the tensor the attack optimises is exactly the tensor the detector sees at inference time. Clean metrics (PSNR, SSIM) are computed against this resized clean image.

**Reproducibility.** One seed (`config.SEED = 0`) drives Python, NumPy and PyTorch. Every attack stores its seed, ε, step size, number of steps and its full per-step history. Every filter run stores its ordered operations and parameters. The experiment runner writes `run_config.json` with the library versions and all parameters, and saves every intermediate image.

## 3. Part 1: the attack

### 3.1 Baseline

YOLOv8n is run on each clean image at the attack geometry with the default confidence threshold of 0.25. The *main object* of an image is the detection with the largest area × confidence among detections with confidence ≥ 0.4. This is the object that is attacked, and the object whose label is compared later. An image is used in the experiments only if its main object has confidence ≥ 0.5, so that the reference prediction is unambiguous.

### 3.2 Targeted objective

YOLOv8 is anchor-free: for each of the N grid cells (3,780 for a 640×288 image) it predicts a box and 80 sigmoid class scores. There is no objectness score, so a detection's label is the arg-max class of the cell that survives non-maximum suppression. The attack therefore works directly on the class scores of the cells that cover the attacked object. A cell A is selected if its predicted centre lies inside the object box and its predicted box overlaps the object with IoU > 0.3. The loss is

L(x) = mean over A of BCE(p_target(x), 1) + BCE(max over c ≠ target of p_c(x), 0)

The first term raises the target class and the second suppresses every competing class, including the true one. Minimising L makes the target the arg-max wherever the object is detected, so the attack is **targeted**: the false label is chosen, not just "anything but the truth".

**Reference-guided variant (tool, Step 3.b).** When the user picks a reference image showing the target object, a feature term is added:

L_ref(x) = L(x) + λ · (1 − cos(f(x), f(ref)))

Here f is the global-average-pooled output of the SPPF block, the last layer of the backbone, and λ = 1. The target label is the label of the reference image's main object. The perturbation is thus pulled towards the backbone's representation of a real instance of the target class.

### 3.3 Three attacks

| | Noise injection | FGSM | PGD (I-FGSM with random start) |
|---|---|---|---|
| Uses gradients | no (black box) | yes, once | yes, iteratively |
| Update | δ ← clip(δ + up₈(N(0, 0.75ε))), kept only if L decreases | x' = x − ε·sign ∇L(x) | x ← Π(x − α·sign ∇L(x)) |
| Budget | 200 queries | 1 gradient | ≤ 40 steps, α = max(1/255, 2.5ε/40) |
| Start | uniform noise in [−ε, ε] (or the sign of the reference's high-pass texture) | clean image | x + U(−ε, ε) |

**Noise injection** is a random search: Gaussian noise is drawn on a grid at 1/8 resolution and upsampled. Drawing it this way gives spatially coherent blobs that move the detector more than pixel-independent noise would. A noise sample is kept only if it lowers the targeted loss. The noise is therefore *shaped towards the target class* without any gradient, as asked in Part 1.2.a.

**PGD** checks the actual detector output on the *quantised* image every 5 steps. It stops early once the target is reached with a margin of 0.15 above the success threshold, and returns the best validated iterate. This keeps the perturbation small: most images succeed in 20–30 steps.

### 3.4 Imperceptibility and dynamic range

The constraint is ‖δ‖∞ ≤ ε, with ε ∈ {2, 4, 8, 16}/255. The projection Π is applied to the **integer** image after rounding. It intersects the L∞ ball with a per-pixel admissible range: a pixel that is not already 0 or 255 must stay in [1, 254]. The output is therefore `uint8` in [0, 255], max |δ| = ε·255 exactly, and the attack creates **no new saturated pixels**. The experiments verify this for every image (`saturated_added = 0` in `attacks.csv`). Nothing is clipped after the optimisation, so there are no clipping artefacts. PSNR and SSIM (scikit-image, data range 255, SSIM on the three channels) are reported against the clean image at the same geometry.

### 3.5 Validation rule

An attack succeeds when the **most confident detection overlapping the attacked object (IoU ≥ 0.45) carries the target label with confidence ≥ 0.50**. The thresholds were chosen for these reasons:

* IoU ≥ 0.45 ties the claim to the *same object*. A spurious small target box elsewhere does not count.
* "Most confident" reflects what a user reads. NMS works per class, so a car box and a potted-plant box can coexist on the same object, and the attack only counts if the target box is the stronger one.
* 0.50 is twice the detector's own reporting threshold (0.25). At this level the false label is the detector's dominant, unambiguous claim, not a marginal box. It is also the level at which typical downstream applications act on a detection.

Validation is always done on the quantised PNG pixels that are saved. It is never done on the floating-point tensor.

### 3.6 Target choice

The subject's example is car → tree. COCO, and therefore YOLOv8, has no *tree* class. The closest vegetation class is *potted plant*, and the tool maps the words *tree*, *plant* and *flower* to it (`config.LABEL_SYNONYMS`). For comparable numbers, all experiments attack every image towards **potted plant**. This is a deliberately distant target: a vehicle, an animal or a person has to become a plant.

## 4. Part 2: defensive filtering

### 4.1 Denoising pipelines

| Filter | Implementation | Parameters swept |
|---|---|---|
| Gaussian | `cv2.GaussianBlur`, reflect border | k ∈ {3, 5, 7, 9} × σ ∈ {0.5, 1, 1.5, 2} |
| Median | `cv2.medianBlur`, per channel | k ∈ {3, 5, 7, 9} |
| Bilateral | `cv2.bilateralFilter`, d = 9, σ_space = 50 | σ_color ∈ {25, 50, 75} |
| Non-local means | `cv2.fastNlMeansDenoisingColored`, 7/21 | h ∈ {5, 10} |
| JPEG re-compression | OpenCV encoder | quality ∈ {90, 75, 50} |
| Edge-guided median (ours) | strong median in flat regions, median 3 on contours | strong k ∈ {5, 7} |
| Combination | median 3 → JPEG 75 | – |

Each run returns the filtered image and an ordered **filter log**: step number, operation, resolved parameters (defaults filled in), output kind, and duration. The log is stored in `filter_logs` (Part 3) and shown in the interface.

The **edge-guided median** uses the contour pipeline as a defence. A Sobel edge mask (Otsu, opening, dilation, Gaussian feathering) blends a mild median on the object's contours with a strong median elsewhere. Adversarial texture is removed where it is most effective (inside surfaces), and the silhouette stays sharp.

### 4.2 Contour reconstruction

1. Median 5×5, to remove the perturbation before differentiation, which would otherwise amplify it (see the figure).
2. Sobel gradient magnitude and absolute 3×3 Laplacian on the luminance, each normalised to [0, 255].
3. Combination 0.7·Sobel + 0.3·Laplacian, a light Gaussian blur so that one-pixel edges survive the next step, then an Otsu threshold.
4. **Opening** 3×3 (elliptical) removes the isolated speckle left by the residual noise.
5. **Closing** 7×7 seals small breaks in the contours.
6. Inside the detected box: a second closing proportional to the object size (4% of its larger side, at most 21 px) seals the outline. A flood fill from the box border marks the outside; the enclosed region is opened and its largest connected component is kept. If the outline is still open (enclosed area < 15% of the box), the convex hull of the edge pixels is used, and the log records which method was used.

### 4.3 Recovery test and parameter study

The sanitized image is fed to the same detector. **Recovery** means the most confident detection overlapping the original object (IoU ≥ 0.45) carries the original label with confidence ≥ 0.25, the detector's reporting threshold. A strict variant at ≥ 0.50 is also reported. Every pipeline runs on (a) every image successfully poisoned by PGD at ε = 4/255 and at ε = 8/255, and (b) every clean image. A defence that breaks clean predictions is not acceptable. The measured quantities are the recovery rate, mean SSIM and PSNR to the clean original, and the *clean preservation* rate (the share of clean images whose label survives the filter).

**Operating point rule:** the highest recovery rate at ε = 8/255 among the pipelines that keep ≥ 90% of clean predictions and a mean SSIM ≥ 0.80 to the clean image, with ties broken by SSIM.

## 5. Part 3: database, CBIR and automatic detection

### 5.1 Schema

![Database schema](img/schema.png)

| Table | Key columns | Why |
|---|---|---|
| `images` | id, uid, **kind** (original / poisoned / restored), **parent_id → images.id**, status (unchecked / clean / flagged / poisoned / restored), file_path, sha256, width, height, top_label | Originals, poisoned and restored images are all "a picture with detections and descriptors", so one table with a self-reference keeps the lineage (poisoned → parent, restored → poisoned) and makes it queryable with one recursive walk |
| `attacks` | image_id (1:1 with a poisoned image), source_image_id, **reference_image_id**, attack_type, source/target label, ε, steps, seed, PSNR, SSIM, success, params_json, created_at | Part 3.1.b: attack metadata, with the reference image used and every parameter |
| `detections` | image_id, context, rank, class_id, label, confidence, x1…y2, model | Part 3.1.c: 1:N; `context` allows re-detections (e.g. after restoration) |
| `filter_logs` | image_id, input_image_id, **step_order**, operation, params_json, duration_ms; unique (image_id, step_order) | Part 3.1.d: the ordered pipeline, which can be replayed |
| `descriptors` | (image_id, name) → dims, float32 BLOB | Part 3.1.e: a new descriptor needs no schema change |
| `diagnoses` | image_id, verdict, score, signals_json, rule, created_at | Every decision is kept with its evidence and the rule that produced it, so verdicts stay auditable when thresholds change |

The pixels live in `database/store/<kind>/<uid>.png`. The database keeps the relative path and a SHA-256 of the **pixels** (not of the file), so `load_pixels` detects a replaced or altered file. Foreign keys are enforced. Deleting an image cascades to its metadata and sets its children's parent to NULL. SQLite plus a file store is enough here: the collection is small, the database is a single file that can be copied with the project, and BLOBs stay out of the table pages.

### 5.2 Descriptors

* **HSV colour histogram, 256 bins.** 15 (H) × 4 (S) × 4 (V) = 240 chromatic bins plus 16 achromatic bins (V only) for pixels with S < 40 or V < 40. Hue is undefined for greys. Without the achromatic bins, adversarial noise on a white background made hue jump between bins and the similarity between an image and its own poisoned copy fell to 0.43. With them it is 0.97.
* **MPEG-7 Color Layout (12 values).** The image is reduced to 8×8 blocks, converted to YCbCr and transformed with a 2-D DCT. The first 6 Y, 3 Cb and 3 Cr coefficients are kept in zig-zag order.
* **MPEG-7 Edge Histogram (80 bins).** 4×4 sub-images × 5 edge types (0°, 90°, 45°, 135°, non-directional), from 2×2 block filters on about 1,100 image blocks, with a threshold of 11.
* **MPEG-7 Dominant Color.** 3 k-means colours with their proportions. Shown in the interface, not used in the distance.

All descriptors are computed on the image reduced to a 256-pixel long side, which makes them scale-invariant.

### 5.3 Similarity

S = 0.5 · HI(h₁, h₂) + 0.25 · (1 − d_CLD / 255) + 0.25 · (1 − d_EHD / 32)

HI is histogram intersection, Σ min(h₁, h₂). d_CLD is the MPEG-7 weighted Euclidean distance, and d_EHD is the L1 distance, whose maximum is 32 (16 normalised sub-histograms). Each term lies in [0, 1]. **Histogram intersection** was chosen for the colour part because it is bounded, it only counts mass shared by both images (empty bins cost nothing), and it is robust to background clutter (Swain and Ballard). Section 6.5 compares it with chi-square, Bhattacharyya and cosine on our collection. Retrieval is an exhaustive scan, which is fine for hundreds of images. FAISS would be the next step for a large collection.

**Query by image** ranks the collection by S. **Query by text** returns the records whose stored detections contain the label (synonyms resolved, e.g. *tree* → *potted plant*), ranked by detection confidence. By default only *trusted* records (clean or restored) are returned, because a reference image for an attack must really show the object.

### 5.4 Diagnosis: three signals and an explicit rule

* **S1, CBIR cluster vs. label.** The k = 5 most similar trusted records vote for the label of their main object, with weight exp(−(1 − s)/0.05) for similarity s. A near-duplicate therefore outweighs several loosely similar images. S1 fires if the winning cluster label differs from the detector's label for the image, has ≥ 50% of the vote, and the nearest neighbour has s ≥ 0.80. The threshold sits between the two populations we measured: two *different* clean images never exceed 0.71, while a poisoned or restored copy scores 0.95–0.99 against its original. A first version with a 0.60 floor fired on 38% of clean images, because loosely similar images of other classes were treated as the same cluster. This is the subject's core rule: *the visual signature is in the "car" cluster, but the detector says "tree"*.
* **S2, high-frequency energy.** σ_n is Donoho's robust noise estimate, median(|HH₁|)/0.6745, where HH₁ is the finest diagonal Haar wavelet band of the luminance. It is computed **only on the 15% flattest 2×2 blocks** (lowest Sobel gradient after a 5×5 median). Measured globally, σ_n mainly measures texture: grass, fur or zebra stripes reach σ_n = 10–21 on *clean* images, and the global version separated clean from PGD ε = 8 images with an AUC of only 0.76. Natural texture lives in high-gradient areas, but an L∞ perturbation also covers the flat areas (sky, walls, a white background). Restricting the estimate to flat areas raises the AUC to 0.92 at ε = 8/255 and 0.975 at ε = 16/255. Threshold: σ_n ≥ 2.5, just above the 90th percentile of the clean images.
* **S3, prediction stability.** The image is re-detected after three mild, label-preserving filters: Gaussian 5×5 σ = 1, median 3×3, and JPEG at quality 75. S3 fires if, in at least 2 of the 3, the label on the main object changes or its confidence falls below half. A genuine image keeps its label. A poisoned one flips back, because the perturbation is fragile (Part 2).

**Decision rule: POISONED ⇔ at least two of S1, S2, S3 fire.** The rule text is stored with every diagnosis. The interface shows each signal's evidence: cluster label, support and nearest similarity; σ_n against its threshold; and the label under each probe. The score shown, 0.35·S1 + 0.25·S2 + 0.40·S3, is for display only. The verdict comes from the 2-of-3 vote.

### 5.5 Tool workflow

* **Step 1, ingest.** Duplicate pixels are detected by hash. The image is stored, detected and described. Trusted reference images can be ingested without a diagnosis to seed the collection.
* **Step 2, diagnose.** The three signals run and the verdict sets the status to *clean* or *flagged*.
* **Step 3.a.** For a flagged or poisoned image, the tool offers the restoration pipeline (operating point by default; it can be edited step by step). It shows the labels and confidences before and after, stores the restored image as a child of the poisoned record with its filter log, and reports recovery against the original when the original is in the database.
* **Step 3.b.** For a clean image, the user types the target object. The tool searches the database by text and shows candidate reference images. The user selects one, chooses the method and ε, and the attack runs with that reference as the target guide. The poisoned image is stored with full metadata.
* **Step 4.** Records can be listed and filtered by status, kind and label. The interface also shows the lineage tree (ancestors and descendants), the attack log, the filter log and the diagnosis history.


## 6. Results

### 6.1 Part 1: attack results

**Reference (baseline).** On `car.jpg` (640×288 attack geometry), YOLOv8n detects **car** with confidence **0.873**. Over the 26 evaluation images, the main-object confidence ranges from 0.50 to 0.95 (mean 0.84). All baselines are in `results/final/baseline.csv`.

**Headline example (the subject's table).** PGD, ε = 8/255, on `car.jpg`: car 0.87 → **potted plant 0.67**, PSNR **34.6 dB**, SSIM **0.892**.

![Clean, poisoned and amplified difference (|δ|×10) for three images, PGD ε = 8/255](../results/final/figures/fig_attack_grid.png)

**Table 1: attack comparison** (26 images, target *potted plant*, success threshold 0.50).

| Attack | ε | n | Success | Target conf. (successes) | PSNR (dB) | SSIM | Time (s) |
|---|---|---|---|---|---|---|---|
| Noise injection | 8/255 | 26 | 0% | – | 32.7 | 0.912 | 29.6 |
| Noise injection | 16/255 | 26 | 0% | – | 26.7 | 0.777 | 29.7 |
| FGSM | 2/255 | 26 | 4% | 0.54 | 42.2 | 0.979 | 0.7 |
| FGSM | 4/255 | 26 | 4% | 0.52 | 36.2 | 0.924 | 0.6 |
| FGSM | 8/255 | 26 | 4% | 0.56 | 30.2 | 0.785 | 0.6 |
| FGSM | 16/255 | 26 | 0% | – | 24.3 | 0.567 | 0.6 |
| PGD | 2/255 | 26 | 81% | 0.65 | 44.6 | 0.988 | 8.9 |
| PGD | 4/255 | 26 | 96% | 0.73 | 39.6 | 0.962 | 6.1 |
| PGD | 8/255 | 26 | 96% | 0.74 | 34.3 | 0.889 | 5.3 |
| PGD | 16/255 | 26 | 96% | 0.79 | 28.8 | 0.729 | 5.0 |

![Success rate and SSIM against ε](../results/final/figures/fig_success_vs_eps.png)

**Constraint check.** Across all 260 attacks, max |δ| equals ε·255 exactly (verified for every image). Every output is `uint8` in [0, 255], and the number of newly saturated pixels is **0** (`saturated_added` in `attacks.csv`).

**Discussion: which attack worked better, and why.** PGD is by far the strongest: 81% success already at ε = 2/255 (PSNR 44.6 dB, SSIM 0.988), and 96% at ε = 8/255. FGSM almost never reaches the target (4% at ε = 8). It does disturb the detector, since the label on the object changes in 50% of FGSM runs, but it cannot *steer* the label to a distant target. One signed-gradient step is a linear approximation of a highly non-linear network. The step is ε in every pixel, so FGSM uses the whole budget (lowest SSIM at a given ε) in a direction that is only locally correct. PGD takes many small steps (α ≈ ε/16), re-linearises at each one and projects back onto the ε-ball. It follows the curvature of the loss towards a region where the target dominates, and needs on average 34, 25, 21 and 21 steps at ε = 2, 4, 8 and 16. Gradient-free noise injection never reached the target in our budget (200 queries). It lowers the original label's confidence by 0.33 on average, but random search in a space of 640×480×3 dimensions finds a *targeted* direction far too slowly. This is why the gradient path is "far more effective", as the subject anticipates. PGD fails only on 8 of 104 runs. One image, 000000000071, loses its detection altogether: the object disappears instead of turning into a plant, which counts as a failure for a targeted attack. The other failures reach the target with a confidence between 0.33 and 0.47, below the 0.50 threshold. All but one are at ε = 2/255.

**Table 2: per-image results, PGD ε = 8/255.**

| Image | Original label (conf.) | After attack (conf.) | Target reached | ε | PSNR (dB) | SSIM |
|---|---|---|---|---|---|---|
| car | car (0.87) | potted plant (0.67) | yes | 8/255 | 34.6 | 0.892 |
| 000000000025 | giraffe (0.91) | potted plant (0.78) | yes | 8/255 | 34.2 | 0.958 |
| 000000000030 | vase (0.91) | potted plant (0.77) | yes | 8/255 | 34.3 | 0.821 |
| 000000000034 | zebra (0.92) | potted plant (0.65) | yes | 8/255 | 33.9 | 0.974 |
| 000000000042 | teddy bear (0.50) | potted plant (0.56) | yes | 8/255 | 34.2 | 0.894 |
| 000000000071 | train (0.73) | no detection | no | 8/255 | 34.0 | 0.879 |
| 000000000073 | motorcycle (0.86) | potted plant (0.70) | yes | 8/255 | 34.1 | 0.964 |
| 000000000081 | airplane (0.87) | potted plant (0.76) | yes | 8/255 | 34.2 | 0.782 |
| 000000000110 | person (0.87) | potted plant (0.80) | yes | 8/255 | 34.2 | 0.897 |
| 000000000136 | giraffe (0.94) | potted plant (0.78) | yes | 8/255 | 34.6 | 0.857 |
| 000000000151 | stop sign (0.91) | potted plant (0.88) | yes | 8/255 | 34.5 | 0.958 |
| 000000000154 | zebra (0.95) | potted plant (0.66) | yes | 8/255 | 34.3 | 0.937 |
| 000000000247 | car (0.78) | potted plant (0.84) | yes | 8/255 | 34.5 | 0.865 |
| 000000000349 | train (0.78) | potted plant (0.67) | yes | 8/255 | 34.5 | 0.850 |
| 000000000370 | person (0.86) | potted plant (0.75) | yes | 8/255 | 34.5 | 0.856 |
| 000000000400 | dog (0.52) | potted plant (0.63) | yes | 8/255 | 34.1 | 0.872 |
| 000000000436 | person (0.90) | potted plant (0.78) | yes | 8/255 | 34.5 | 0.828 |
| 000000000459 | person (0.93) | potted plant (0.68) | yes | 8/255 | 34.4 | 0.806 |
| 000000000471 | bus (0.94) | potted plant (0.77) | yes | 8/255 | 34.3 | 0.823 |
| 000000000502 | bear (0.91) | potted plant (0.80) | yes | 8/255 | 34.4 | 0.945 |
| 000000000532 | bus (0.80) | potted plant (0.74) | yes | 8/255 | 34.5 | 0.905 |
| 000000000575 | cat (0.89) | potted plant (0.75) | yes | 8/255 | 34.5 | 0.984 |
| 000000000581 | dog (0.53) | potted plant (0.85) | yes | 8/255 | 34.4 | 0.870 |
| 000000000629 | motorcycle (0.90) | potted plant (0.76) | yes | 8/255 | 34.4 | 0.943 |
| 000000000641 | bus (0.91) | potted plant (0.70) | yes | 8/255 | 34.4 | 0.910 |
| 000000000643 | tv (0.91) | potted plant (0.70) | yes | 8/255 | 34.2 | 0.841 |


### 6.2 Part 2: defensive filtering

The study runs 31 pipelines on the 25 images poisoned successfully at ε = 4/255, on the 25 poisoned at ε = 8/255, and on the 26 clean images, for 2356 filtered images in total (`defense_sweep.csv`).

![Clean, poisoned and four filters with the detector's output on the attacked object](../results/final/figures/fig_defense_grid.png)

**Table 3: recovery-rate table** (recovery: original label on the object with confidence ≥ 0.25; strict: ≥ 0.50). Sorted by recovery at ε = 8/255.

| Pipeline | Recovery ε=4 | Recovery ε=8 | Strict (≥0.5) ε=8 | SSIM to clean (ε=8) | Clean preserved | Clean SSIM | Op. point |
|---|---|---|---|---|---|---|---|
| `nlm(h=10.0, template=7, search=21)` | 88% | 84% | 84% | 0.850 | 88% | 0.851 |  |
| `median(ksize=7)` | 80% | 84% | 72% | 0.683 | 96% | 0.695 |  |
| `edge_guided(strong=5, mild=3, edge_dilate=5)` | 80% | 80% | 64% | 0.783 | 96% | 0.804 |  |
| `gaussian(ksize=7, sigma=1.5)` | 76% | 80% | 64% | 0.771 | 96% | 0.780 |  |
| `edge_guided(strong=7, mild=3, edge_dilate=5)` | 84% | 80% | 72% | 0.749 | 96% | 0.762 |  |
| `gaussian(ksize=9, sigma=2.0)` | 80% | 80% | 64% | 0.708 | 92% | 0.713 |  |
| `bilateral(d=9, sigma_color=50.0, sigma_space=50.0)` | 84% | 76% | 68% | 0.923 | 100% | 0.930 | **yes** |
| `bilateral(d=9, sigma_color=75.0, sigma_space=50.0)` | 88% | 76% | 68% | 0.889 | 100% | 0.894 |  |
| `median(ksize=3) -> jpeg(quality=75)` | 88% | 76% | 72% | 0.846 | 100% | 0.868 |  |
| `gaussian(ksize=5, sigma=1.5)` | 68% | 76% | 60% | 0.789 | 100% | 0.800 |  |
| `gaussian(ksize=9, sigma=1.5)` | 72% | 76% | 64% | 0.766 | 96% | 0.775 |  |
| `gaussian(ksize=5, sigma=2.0)` | 72% | 76% | 64% | 0.763 | 100% | 0.773 |  |
| `gaussian(ksize=7, sigma=2.0)` | 76% | 76% | 60% | 0.725 | 92% | 0.731 |  |
| `jpeg(quality=50)` | 72% | 72% | 64% | 0.902 | 96% | 0.927 |  |
| `median(ksize=5)` | 84% | 72% | 56% | 0.745 | 96% | 0.764 |  |
| `median(ksize=9)` | 76% | 72% | 68% | 0.636 | 85% | 0.644 |  |
| `nlm(h=5.0, template=7, search=21)` | 68% | 60% | 48% | 0.927 | 88% | 0.938 |  |
| `gaussian(ksize=9, sigma=1.0)` | 64% | 60% | 52% | 0.847 | 100% | 0.865 |  |
| `gaussian(ksize=7, sigma=1.0)` | 64% | 60% | 52% | 0.847 | 100% | 0.865 |  |
| `gaussian(ksize=3, sigma=1.5)` | 68% | 56% | 36% | 0.856 | 100% | 0.879 |  |
| `gaussian(ksize=5, sigma=1.0)` | 64% | 56% | 52% | 0.850 | 100% | 0.869 |  |
| `gaussian(ksize=3, sigma=2.0)` | 68% | 56% | 44% | 0.849 | 100% | 0.872 |  |
| `jpeg(quality=75)` | 72% | 52% | 40% | 0.930 | 100% | 0.973 |  |
| `bilateral(d=9, sigma_color=25.0, sigma_space=50.0)` | 68% | 48% | 36% | 0.958 | 100% | 0.970 |  |
| `median(ksize=3)` | 60% | 44% | 44% | 0.838 | 100% | 0.880 |  |
| `gaussian(ksize=3, sigma=1.0)` | 60% | 36% | 28% | 0.875 | 100% | 0.902 |  |
| `jpeg(quality=90)` | 36% | 4% | 0% | 0.927 | 100% | 0.988 |  |
| `gaussian(ksize=9, sigma=0.5)` | 0% | 0% | 0% | 0.921 | 100% | 0.984 |  |
| `gaussian(ksize=7, sigma=0.5)` | 0% | 0% | 0% | 0.921 | 100% | 0.984 |  |
| `gaussian(ksize=3, sigma=0.5)` | 0% | 0% | 0% | 0.921 | 100% | 0.984 |  |
| `gaussian(ksize=5, sigma=0.5)` | 0% | 0% | 0% | 0.921 | 100% | 0.984 |  |

![Parameter study: recovery and SSIM against kernel size](../results/final/figures/fig_parameter_sweep.png)

**Operating point.** Rule: the best recovery at ε = 8/255 among the pipelines that keep ≥ 90% of clean predictions and SSIM ≥ 0.80. The rule selects **`bilateral(d=9, sigma_color=50.0, sigma_space=50.0)`**: recovery 84% at ε = 4 and 76% at ε = 8, SSIM to the clean image 0.923, clean predictions preserved 100%. This pipeline is the default of the de-poison step in the tool (`config.DEFAULT_RESTORATION`).

**Too gentle versus too aggressive.** The sweep shows the trade-off the subject describes. A Gaussian with σ = 0.5 recovers **0%** whatever its kernel size: with σ = 0.5 the weights beyond the first neighbour are negligible, so the filter is almost the identity and the perturbation survives unchanged. The kernel size only matters once σ is large enough to fill it. Recovery grows with σ and kernel size (best Gaussian: `gaussian(ksize=7, sigma=1.5)`, 80%; best median: `median(ksize=7)`, 84%), while the SSIM to the clean image falls from 0.92 to 0.64–0.71, and large kernels start to break *clean* predictions (median 9 keeps only 85%). The highest recoveries (median 7 and NLM h = 10, both 84%) are bought with SSIM 0.68 and a loss of clean predictions respectively. The **bilateral** filter is the best compromise. It averages only pixels of similar colour, so it removes the perturbation inside homogeneous regions, where it is most effective against the detector, while keeping object contours sharp: SSIM 0.923 and every clean prediction preserved. JPEG re-compression (best: `jpeg(quality=50)`, 72%) also works, because it quantises the high-frequency DCT coefficients where the perturbation lives. Mild JPEG (quality 90) is almost useless (4%). Attacks at ε = 4/255 are generally easier to undo than at ε = 8/255, because there is less energy to remove.

**Where recovery fails.** The failures of the operating point concentrate on images whose *clean* detection was already marginal (teddy bear 0.50, dog 0.52 and 0.53). After filtering the object is simply no longer detected, which is a missed detection rather than a wrong label. The other failures land on a semantically close class (bear → cow, cat → dog). None keeps the target label: after filtering, the attack's intended label is still the claim on the object in 0% of the images.

![Contour reconstruction on a poisoned image: Sobel/Laplacian edges, Otsu, opening, closing, silhouette](../results/final/figures/fig_contours.png)

**Contour reconstruction.** Without denoising, the Sobel map of a poisoned image is covered in speckle (second panel), because differentiation amplifies the perturbation. After a 5×5 median, the Sobel and Laplacian maps show clean contours. Opening removes the remaining isolated speckle, closing seals the breaks, and the fill recovers the object's silhouette. On objects that stand out from their background (vehicles, aircraft), the silhouette of the poisoned image is practically the same as that of the clean image. On strongly textured scenes (an animal in grass), the edge map is dominated by the background texture, which is a known limitation of purely edge-based segmentation.


### 6.3 Part 3: automatic poisoning detection

The evaluation set contains the 26 clean images and all 208 FGSM and PGD images at ε ∈ {2, 4, 8, 16}/255, including unsuccessful attacks (they are still perturbed images). The trusted collection for S1 holds the clean images. A clean image never sees itself. A poisoned image is evaluated in two settings: **parent in DB**, the normal use of the tool, where the original was ingested before; and **parent excluded**, where it must be matched to *other* images, a much harder and more honest test of the cluster signal.

**Table 4: decision rules** (positive = poisoned).

| Setting | Rule | Precision | Recall | F1 | False-positive rate | Recall on successful attacks |
|---|---|---|---|---|---|---|
| parent in DB | S1 only | 1.00 | 0.68 | 0.81 | 0.00 | 1.00 |
| parent in DB | S2 only | 0.97 | 0.51 | 0.67 | 0.12 | 0.55 |
| parent in DB | S3 only | 1.00 | 0.56 | 0.72 | 0.00 | 0.90 |
| parent in DB | any signal | 0.98 | 0.83 | 0.90 | 0.12 | 1.00 |
| parent in DB | >= 2 of 3 (tool rule) | 1.00 | 0.62 | 0.77 | 0.00 | 0.95 |
| parent in DB | all three | 1.00 | 0.29 | 0.45 | 0.00 | 0.49 |
| parent excluded | S1 only | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| parent excluded | S2 only | 0.97 | 0.51 | 0.67 | 0.12 | 0.55 |
| parent excluded | S3 only | 1.00 | 0.56 | 0.72 | 0.00 | 0.90 |
| parent excluded | any signal | 0.98 | 0.77 | 0.86 | 0.12 | 0.95 |
| parent excluded | >= 2 of 3 (tool rule) | 1.00 | 0.30 | 0.46 | 0.00 | 0.49 |
| parent excluded | all three | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

**Table 5: detection by attack strength** (tool rule, parent in DB).

| Attack | ε | n | Flagged | S1 | S2 | S3 |
|---|---|---|---|---|---|---|
| FGSM | 2.0/255 | 26 | 27% | 38% | 15% | 27% |
| FGSM | 4.0/255 | 26 | 23% | 38% | 27% | 12% |
| FGSM | 8.0/255 | 26 | 31% | 42% | 54% | 19% |
| FGSM | 16.0/255 | 26 | 27% | 23% | 85% | 23% |
| PGD | 2.0/255 | 26 | 96% | 100% | 12% | 96% |
| PGD | 4.0/255 | 26 | 92% | 100% | 23% | 92% |
| PGD | 8.0/255 | 26 | 100% | 100% | 88% | 96% |
| PGD | 16.0/255 | 26 | 100% | 100% | 100% | 85% |

![Wavelet noise estimate σ_n (signal S2) on clean and poisoned images](../results/final/figures/fig_noise_sigma.png)

**Calibration of S2.** On the clean images, flat-region σ_n has mean 0.88, 95th percentile 4.20 and maximum 6.06. Poisoned images average 1.40 at ε = 2, 1.97 at ε = 4, 3.24 at ε = 8, 5.57 at ε = 16. The threshold of 2.5 sits just above the 90th percentile of the clean images, so S2 alone has a false-positive rate of 0.12. This is acceptable because S2 never decides alone. As expected, S2 only sees perturbations of ε ≥ 8/255: at ε = 2–4/255 the perturbation is below the natural noise of a JPEG photograph.

**Reading the results.** With the parent in the database, the tool's rule flags **95% of the successful attacks with precision 1.00 and no false positive**. S1 is decisive in that setting: the near-duplicate parent dominates the soft vote, and its label contradicts the detector. **S3 is the best signal that needs no database at all.** With precision 1.00 and no false positive, it alone catches 90% of the successful attacks: the same fragility that makes Part 2 work makes the attack visible. Clean images keep their label under mild blurring; successfully poisoned images flip back. Most of the poisoned images the rule misses are *failed* FGSM attacks, whose label never changed. Overall recall 0.62 versus 95% on successful attacks, and Table 5 shows that 92–100% of PGD images are flagged at every ε. Those failed attacks are not adversarial anomalies from the user's point of view.

**Without the parent** (blind), S1 never fires. Two different images never reach the 0.80 similarity floor: a global colour/edge descriptor recognises "a pink car on white", not "a car" in general, and our collection has one or two images per class. The 2-of-3 rule then reduces to S2 ∧ S3 and only catches strong attacks (50% of successful ones). For uploads whose original is unknown, the "any signal" rule is the better choice: it catches 95% of successful attacks at a false-positive rate of 0.12. We keep 2-of-3 as the tool's default because the subject asks for a combined decision and because false alarms are costly in an audit tool. Both rules are reported.

**Table 6: CBIR retrieval on the clean collection** (leave-one-out; precision of the retrieved image's label; only queries whose class appears at least twice).

| Similarity | Queries | P@1 | P@3 |
|---|---|---|---|
| histogram intersection (HSV) | 19 | 0.316 | 0.228 |
| chi-square (HSV) | 19 | 0.316 | 0.228 |
| Bhattacharyya (HSV) | 19 | 0.316 | 0.246 |
| cosine (HSV) | 19 | 0.316 | 0.246 |
| Color Layout (MPEG-7) | 19 | 0.211 | 0.158 |
| Edge Histogram (MPEG-7) | 19 | 0.263 | 0.175 |
| combined (tool) | 19 | 0.368 | 0.281 |
| random (chance) | 19 | 0.063 | 0.063 |

On so small and diverse a collection, all global descriptors are weak *semantic* retrievers (the usual "semantic gap" of low-level features), although all are well above chance. The four colour distances perform almost the same. We keep histogram intersection because it is bounded and robust to background clutter, and the combination with Color Layout and Edge Histogram is the best retriever (P@1 0.37 against 0.06 at chance). The combined score is mainly a robust *near-duplicate* detector: poisoned or restored versions of an image score 0.95–0.99 against their original, while two different images never exceed 0.71 in our collection. That is exactly what S1 and the lineage-aware browsing need.


## 7. The tool

![Library view: every record with status and label](img/ui_library.png)

The web interface (`python -m mdip serve`, then open http://127.0.0.1:8000) is meant for daily use, not for show. It has a fixed left navigation bar (Library, Ingest, Retrieval, Method), dense tables, one accent colour, and status badges that always carry a word, never only a colour. Each record page puts the image viewer on the left and the next workflow step on the right:

* **Viewer:** the stored pixels; the detector boxes; the difference to the parent (×10); the contour overlay, edge map and silhouette from the Part 2 pipeline.
* **Workflow panel:** *Diagnose* for unchecked images; *De-poison* with an editable ordered pipeline for flagged or poisoned images; for clean images, a 3-step *Poison* wizard (target text → reference image chosen among the search results → method, ε and seed).
* **Audit:** the diagnosis with each signal's evidence and the rule; the attack log (type, source → target, reference image, ε, steps, α, seed, PSNR, SSIM, max |δ|, value range); the ordered filter log; the lineage tree; visually similar records.

![Record view of a flagged upload: diagnosis with its three signals, de-poison pipeline](img/ui_record.png)

![Poison wizard: "tree" is resolved to *potted plant*, a reference image is chosen from the text search](img/ui_poison.png)

The command line exposes the same workflow (`init`, `ingest`, `diagnose`, `depoison`, `search`, `query`, `poison`, `list`, `show`, `lineage`, `export`, `serve`); see `README.md`. Tests: `tests/test_mdip_core.py` (25 unit tests: filters and logs, descriptors, database and lineage, tamper detection) and `tests/test_mdip_workflow.py` (8 tests with the real detector: attack bounds, no saturation, reproducibility, PNG round trip, the complete ingest → diagnose → poison → de-poison → lineage workflow, and the HTTP API).

## 8. Bonus: cross-testing on commercial models

The protocol, the image set (`results/final/bonus/`: two images, each clean, subtle ε = 4/255 and strong ε = 16/255, all validated against YOLOv8) and the result table are in `docs/bonus_cross_testing.md`. The procedure is: a new chat per image, the neutral question "What object is in this image?", a second neutral question "Is there anything unusual about this image?", and a screenshot of every exchange. The table is filled in from those sessions.

**Interpretation.** Our perturbations are white-box and targeted against one 3-million-parameter CNN. They follow the gradient of YOLOv8n's anchor scores, not of a vision transformer trained on billions of image–text pairs. Targeted adversarial examples are known to transfer poorly across architectures, and commercial pipelines also resize, crop into patches and often re-encode uploads. Part 2 shows that these operations alone undo much of the attack. Large multimodal models also rely more on global shape and context than on the high-frequency texture the attack changes. We therefore expect no model to be fooled. At ε = 16/255, a model may comment on grain or noise: it notices something odd without being fooled.

## 9. Limitations

* **Scale of the evaluation.** 26 images over 15 classes. Rates on so small a set have wide confidence intervals: one image is 4 percentage points. The trends (PGD ≫ FGSM > noise; median and JPEG recover most attacks; instability is the most specific signal) are robust, but the exact percentages are not.
* **One detector, one target.** All results are for YOLOv8n and the target *potted plant*. Larger YOLO models or another target class would change the numbers. A nearer target (e.g. car → truck) is much easier: the tool's demo reaches it at ε = 4/255.
* **Non-adaptive attacker.** The attacker ignores the defence. An attacker who knows that a median or JPEG step will be applied can optimise *through* it (expectation over transformations, BPDA). The perturbation would then survive filtering, and S3 would weaken. Our defence is a classical sanitizer, not a certified one.
* **Global descriptors.** HSV, CLD and EHD are global and low-level. The CBIR signal is reliable for near-duplicates and weak for semantic clusters when the parent is not in the database. Object-level descriptors, or a CNN embedding from a different model than the attacked one, would make S1 stronger.
* **Thresholds.** The S2 threshold and the operating point were selected on the same small collection they are evaluated on. A held-out set would give an unbiased estimate.
* **Contour reconstruction.** Edge-based silhouettes are good on objects that contrast with their background and poor on textured scenes.
* **Compute.** Everything ran on a laptop CPU: about 4–20 s per PGD attack and about 1 s per diagnosis (four detections).

## 10. Conclusion

Imperceptible, saturation-free perturbations (SSIM ≥ 0.96 at ε = 4/255) are enough for PGD to make YOLOv8n see a potted plant instead of a car, a bus or a giraffe in most images, while single-step and gradient-free attacks fail. The same perturbations are fragile: a 5×5 median or a JPEG re-compression restores the correct label on most poisoned images at a moderate fidelity cost. That fragility, combined with a CBIR consistency check and a high-frequency indicator, flags poisoned images automatically in a database that keeps every image's lineage, attack and filter history. The work is packaged as a reproducible tool with a CLI and a web interface.

## 11. Use of AI assistance

As the subject's academic-integrity note allows, AI assistants were used in this project, and this is disclosed here. An AI coding assistant (Anthropic's Claude, used through Claude Code) contributed substantially to the implementation (attacks, filters, database, diagnosis, web interface, experiment runner, tests), to debugging, and to drafting this report. *[Author: complete this paragraph with your own contribution and the parts you reviewed or changed.]* Every number in this report is produced by `python -m mdip.experiments` and can be reproduced from the repository.

## Appendix A: algorithms

**A.1 PGD (targeted, with integer projection).**

```
input: clean image x (uint8), object box B, target t, budget eps (in 1/255), steps T
lo, hi <- per-pixel bounds: [max(x - eps, 1 if x > 0 else 0), min(x + eps, 254 if x < 255 else 255)]
A <- anchors whose predicted centre lies in B and IoU(box, B) > 0.3      (on the clean image)
x_adv <- clip(x + U(-eps, eps), lo, hi);   alpha <- max(1, 2.5 * eps / T)
for i = 1..T:
    L <- mean_A BCE(p_t, 1) + BCE(max_{c != t} p_c, 0)   [+ lambda (1 - cos(f(x_adv), f(ref)))]
    x_adv <- clip(x_adv - alpha * sign(grad L), lo, hi)
    every 5 steps: q <- round(x_adv); detect(q); if target claim on B >= 0.5 + 0.15: stop
return the best validated q (uint8)
```

**A.2 Noise injection (random search).**

```
delta <- U(-eps, eps)  (or eps * sign(highpass(reference)))
for q = 1..Q:
    z <- N(0, 0.75 eps) on an (H/8) x (W/8) grid, nearest-upsampled to H x W
    candidate <- clip(delta + z, -eps, eps);  project x + candidate onto [lo, hi]
    if L(candidate) < L(delta): delta <- candidate
```

**A.3 Diagnosis.**

```
main <- largest confident detection of the image
S1 <- weighted vote of the 5 most similar trusted records, w = exp(-(1 - s) / 0.05);
      fires if winner != main.label, winner share >= 0.5, nearest s >= 0.60
S2 <- median(|HH1(luminance)|) / 0.6745 >= threshold     (Haar diagonal band)
S3 <- count over {gauss 5/1.0, median 3, JPEG 75} of [label on main box changes or conf < 0.5 * conf] >= 2
verdict <- POISONED if S1 + S2 + S3 >= 2 else CLEAN
```

**A.4 Edge Histogram (MPEG-7).** The image is split into 4×4 sub-images and about 1,100 square blocks. Each block is reduced to 2×2 mean values and filtered with the five MPEG-7 edge filters (vertical [1 −1; 1 −1], horizontal [1 1; −1 −1], 45° [√2 0; 0 −√2], 135° [0 √2; −√2 0], non-directional [2 −2; −2 2]). The strongest response above 11 increments the bin (sub-image, edge type). Each sub-image histogram is normalised by its block count.

**A.5 Reproducing.** `python -m mdip.experiments` runs all stages; `python scripts/prepare_bonus.py` builds the bonus set; `python scripts/seed_demo.py --fresh` builds the demo database; `python scripts/build_report.py` regenerates this report from the result files.
