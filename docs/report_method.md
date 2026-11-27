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
