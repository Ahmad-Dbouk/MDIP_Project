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
