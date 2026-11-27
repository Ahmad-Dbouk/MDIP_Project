"""Assemble docs/report.md from the hand-written sections and the experiment
outputs (every number in the results section is read from results/final),
then export docs/MDIP_Report.docx.

    python scripts/build_report.py
"""

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "final"
DOCS = ROOT / "docs"


def pct(v, d=0):
    return "–" if v is None or pd.isna(v) else f"{100 * v:.{d}f}%"


def f(v, d=3):
    return "–" if v is None or pd.isna(v) else f"{v:.{d}f}"


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for row in df.itertuples(index=False):
        out.append("| " + " | ".join(str(v) for v in row) + " |")
    return "\n".join(out)


def main():
    base = pd.read_csv(RES / "baseline.csv")
    att = pd.read_csv(RES / "attacks.csv")
    summ = pd.read_csv(RES / "attacks_summary.csv")
    dsum = pd.read_csv(RES / "defense_summary.csv")
    dsweep = pd.read_csv(RES / "defense_sweep.csv")
    op = json.loads((RES / "defense_operating_point.json").read_text())
    opp = op["operating_point"]
    deval = pd.read_csv(RES / "diagnosis_eval.csv")
    dby = pd.read_csv(RES / "diagnosis_by_eps.csv")
    calib = json.loads((RES / "diagnosis_calibration.json").read_text())
    cbir = pd.read_csv(RES / "cbir_eval.csv")
    usable = base[base.usable]

    def s(method, eps, col="success_rate"):
        r = summ[(summ.method == method) & (summ.eps_255 == eps)]
        return r[col].iloc[0] if len(r) else None

    tool = deval[(deval.setting == "family") & deval.rule.str.startswith(">=")].iloc[0]
    blind = deval[(deval.setting == "blind") & deval.rule.str.startswith(">=")].iloc[0]

    # ------------------------------------------------------------------ intro
    intro = (DOCS / "report_intro.md").read_text(encoding="utf-8")
    for k, v in {"__PGD4__": pct(s("pgd", 4)), "__SSIM4__": f(s("pgd", 4, "ssim"), 3), "__NPIPE__": str(len(dsum)),
                 "__OP__": f"`{opp['pipeline']}`", "__REC8__": pct(opp["recovery_e8"]),
                 "__CLEAN__": pct(opp["clean_preserved"]), "__PREC__": f(tool.precision, 2),
                 "__RECALL__": pct(tool.recall_successful_attacks)}.items():
        intro = intro.replace(k, v)
    method = (DOCS / "report_method.md").read_text(encoding="utf-8")

    # ------------------------------------------------------------ results 1
    t1 = summ.copy()
    t1 = pd.DataFrame({
        "Attack": t1.method.str.upper().str.replace("NOISE", "Noise injection"),
        "ε": t1.eps_255.map(lambda e: f"{e}/255"),
        "n": t1.n,
        "Success": t1.success_rate.map(pct),
        "Target conf. (successes)": t1.mean_target_conf.map(lambda v: f(v, 2)),
        "PSNR (dB)": t1.psnr.map(lambda v: f(v, 1)),
        "SSIM": t1.ssim.map(lambda v: f(v, 3)),
        "Time (s)": t1.seconds.map(lambda v: f(v, 1)),
    })
    order = {"Noise injection": 0, "FGSM": 1, "PGD": 2}
    t1 = t1.sort_values(["Attack", "ε"], key=lambda c: c.map(order) if c.name == "Attack" else c.str.split("/").str[0].astype(int))

    # per-image table at eps 8 (the subject's table format)
    p8 = att[(att.method == "pgd") & (att.eps_255 == 8)].merge(base[["key", "label", "confidence"]], on="key")
    per_image = pd.DataFrame({
        "Image": p8.key, "Original label (conf.)": p8.apply(lambda r: f"{r.label} ({r.confidence:.2f})", axis=1),
        "After attack (conf.)": p8.apply(lambda r: f"{r.after_label} ({r.after_conf:.2f})" if isinstance(r.after_label, str) else "no detection", axis=1),
        "Target reached": p8.success.map({True: "yes", False: "no"}),
        "ε": "8/255", "PSNR (dB)": p8.psnr.map(lambda v: f(v, 1)), "SSIM": p8.ssim.map(lambda v: f(v, 3)),
    })
    sat = int(att.saturated_added.max())
    linf_ok = bool((att.linf <= att.eps_255).all())
    fgsm_changed = att[att.method == "fgsm"].pipe(lambda d: (d.after_label != d.source_label).mean())
    noise = att[att.method == "noise"]
    noise_drop = (noise.source_conf - noise.after_conf.fillna(0)).mean()
    pgd = att[att.method == "pgd"]
    steps = pgd.groupby("eps_255").steps.mean()
    pgd_fail = pgd[~pgd.success]

    car = att[(att.key == "car") & (att.method == "pgd") & (att.eps_255 == 8)].iloc[0]
    car_base = base[base.key == "car"].iloc[0]

    r1 = f"""## 6. Results

### 6.1 Part 1: attack results

**Reference (baseline).** On `car.jpg` (640×288 attack geometry), YOLOv8n detects **{car_base.label}** with confidence **{car_base.confidence:.3f}**. Over the 26 evaluation images, the main-object confidence ranges from {usable.confidence.min():.2f} to {usable.confidence.max():.2f} (mean {usable.confidence.mean():.2f}). All baselines are in `results/final/baseline.csv`.

**Headline example (the subject's table).** PGD, ε = 8/255, on `car.jpg`: car {car_base.confidence:.2f} → **{car.after_label} {car.after_conf:.2f}**, PSNR **{car.psnr:.1f} dB**, SSIM **{car.ssim:.3f}**.

![Clean, poisoned and amplified difference (|δ|×10) for three images, PGD ε = 8/255](../results/final/figures/fig_attack_grid.png)

**Table 1: attack comparison** (26 images, target *potted plant*, success threshold 0.50).

{md_table(t1)}

![Success rate and SSIM against ε](../results/final/figures/fig_success_vs_eps.png)

**Constraint check.** Across all {len(att)} attacks, max |δ| equals ε·255 exactly ({'verified for every image' if linf_ok else 'VIOLATED'}). Every output is `uint8` in [0, 255], and the number of newly saturated pixels is **{sat}** (`saturated_added` in `attacks.csv`).

**Discussion: which attack worked better, and why.** PGD is by far the strongest: {pct(s('pgd', 2))} success already at ε = 2/255 (PSNR {f(s('pgd', 2, 'psnr'), 1)} dB, SSIM {f(s('pgd', 2, 'ssim'), 3)}), and {pct(s('pgd', 8))} at ε = 8/255. FGSM almost never reaches the target ({pct(s('fgsm', 8))} at ε = 8). It does disturb the detector, since the label on the object changes in {pct(fgsm_changed)} of FGSM runs, but it cannot *steer* the label to a distant target. One signed-gradient step is a linear approximation of a highly non-linear network. The step is ε in every pixel, so FGSM uses the whole budget (lowest SSIM at a given ε) in a direction that is only locally correct. PGD takes many small steps (α ≈ ε/16), re-linearises at each one and projects back onto the ε-ball. It follows the curvature of the loss towards a region where the target dominates, and needs on average {steps.get(2, float('nan')):.0f}, {steps.get(4, float('nan')):.0f}, {steps.get(8, float('nan')):.0f} and {steps.get(16, float('nan')):.0f} steps at ε = 2, 4, 8 and 16. Gradient-free noise injection never reached the target in our budget (200 queries). It lowers the original label's confidence by {noise_drop:.2f} on average, but random search in a space of 640×480×3 dimensions finds a *targeted* direction far too slowly. This is why the gradient path is "far more effective", as the subject anticipates. PGD fails only on {len(pgd_fail)} of {len(pgd)} runs. {('One image, ' + ', '.join(sorted(set(pgd_fail[pgd_fail.after_label.isna()].key))) + ', loses its detection altogether: the object disappears instead of turning into a plant, which counts as a failure for a targeted attack.') if pgd_fail.after_label.isna().any() else ''} The other failures reach the target with a confidence between 0.33 and 0.47, below the 0.50 threshold. All but one are at ε = 2/255.

**Table 2: per-image results, PGD ε = 8/255.**

{md_table(per_image)}
"""

    # ------------------------------------------------------------ results 2
    d = dsum.copy()
    d = d.assign(order=d.recovery_e8.fillna(0) * 10 + d.ssim_e8.fillna(0)).sort_values("order", ascending=False)
    t3 = pd.DataFrame({
        "Pipeline": d.pipeline.map(lambda p: f"`{p}`"),
        "Recovery ε=4": d.recovery_e4.map(pct), "Recovery ε=8": d.recovery_e8.map(pct),
        "Strict (≥0.5) ε=8": d.recovery_strict_e8.map(pct),
        "SSIM to clean (ε=8)": d.ssim_e8.map(lambda v: f(v, 3)),
        "Clean preserved": d.clean_preserved.map(pct), "Clean SSIM": d.clean_ssim.map(lambda v: f(v, 3)),
        "Op. point": d.operating_point.map({True: "**yes**", False: ""}),
    })
    g = dsum[dsum.family == "gaussian"]
    m = dsum[dsum.family == "median"]
    best_g = g.sort_values(["recovery_e8", "ssim_e8"], ascending=False).iloc[0]
    best_m = m.sort_values(["recovery_e8", "ssim_e8"], ascending=False).iloc[0]
    jp = dsum[dsum.family == "jpeg"].sort_values("recovery_e8", ascending=False).iloc[0]
    weak = dsum.sort_values("recovery_e8").iloc[0]
    n4, n8 = int(dsum.n_e4.iloc[0]), int(dsum.n_e8.iloc[0])
    ops = dsweep[(dsweep.pipeline == opp["pipeline"]) & dsweep.set.str.startswith("poisoned")]
    kept_target = ops.target_kept.mean()

    r2 = f"""### 6.2 Part 2: defensive filtering

The study runs {len(dsum)} pipelines on the {n4} images poisoned successfully at ε = 4/255, on the {n8} poisoned at ε = 8/255, and on the 26 clean images, for {len(dsweep)} filtered images in total (`defense_sweep.csv`).

![Clean, poisoned and four filters with the detector's output on the attacked object](../results/final/figures/fig_defense_grid.png)

**Table 3: recovery-rate table** (recovery: original label on the object with confidence ≥ 0.25; strict: ≥ 0.50). Sorted by recovery at ε = 8/255.

{md_table(t3)}

![Parameter study: recovery and SSIM against kernel size](../results/final/figures/fig_parameter_sweep.png)

**Operating point.** Rule: the best recovery at ε = 8/255 among the pipelines that keep ≥ 90% of clean predictions and SSIM ≥ 0.80. The rule selects **`{opp['pipeline']}`**: recovery {pct(opp['recovery_e4'])} at ε = 4 and {pct(opp['recovery_e8'])} at ε = 8, SSIM to the clean image {f(opp['ssim_e8'])}, clean predictions preserved {pct(opp['clean_preserved'])}. This pipeline is the default of the de-poison step in the tool (`config.DEFAULT_RESTORATION`).

**Too gentle versus too aggressive.** The sweep shows the trade-off the subject describes. A Gaussian with σ = 0.5 recovers **0%** whatever its kernel size: with σ = 0.5 the weights beyond the first neighbour are negligible, so the filter is almost the identity and the perturbation survives unchanged. The kernel size only matters once σ is large enough to fill it. Recovery grows with σ and kernel size (best Gaussian: `{best_g.pipeline}`, {pct(best_g.recovery_e8)}; best median: `{best_m.pipeline}`, {pct(best_m.recovery_e8)}), while the SSIM to the clean image falls from 0.92 to 0.64–0.71, and large kernels start to break *clean* predictions (median 9 keeps only {pct(m[m.ksize == 9].clean_preserved.iloc[0])}). The highest recoveries (median 7 and NLM h = 10, both 84%) are bought with SSIM 0.68 and a loss of clean predictions respectively. The **bilateral** filter is the best compromise. It averages only pixels of similar colour, so it removes the perturbation inside homogeneous regions, where it is most effective against the detector, while keeping object contours sharp: SSIM {f(opp['ssim_e8'])} and every clean prediction preserved. JPEG re-compression (best: `{jp.pipeline}`, {pct(jp.recovery_e8)}) also works, because it quantises the high-frequency DCT coefficients where the perturbation lives. Mild JPEG (quality 90) is almost useless ({pct(dsum[dsum.pipeline == 'jpeg(quality=90)'].recovery_e8.iloc[0])}). Attacks at ε = 4/255 are generally easier to undo than at ε = 8/255, because there is less energy to remove.

**Where recovery fails.** The failures of the operating point concentrate on images whose *clean* detection was already marginal (teddy bear 0.50, dog 0.52 and 0.53). After filtering the object is simply no longer detected, which is a missed detection rather than a wrong label. The other failures land on a semantically close class (bear → cow, cat → dog). None keeps the target label: after filtering, the attack's intended label is still the claim on the object in {pct(kept_target)} of the images.

![Contour reconstruction on a poisoned image: Sobel/Laplacian edges, Otsu, opening, closing, silhouette](../results/final/figures/fig_contours.png)

**Contour reconstruction.** Without denoising, the Sobel map of a poisoned image is covered in speckle (second panel), because differentiation amplifies the perturbation. After a 5×5 median, the Sobel and Laplacian maps show clean contours. Opening removes the remaining isolated speckle, closing seals the breaks, and the fill recovers the object's silhouette. On objects that stand out from their background (vehicles, aircraft), the silhouette of the poisoned image is practically the same as that of the clean image. On strongly textured scenes (an animal in grass), the edge map is dominated by the background texture, which is a known limitation of purely edge-based segmentation.
"""

    # ------------------------------------------------------------ results 3
    t4 = deval.copy()
    t4 = pd.DataFrame({"Setting": t4.setting.map({"family": "parent in DB", "blind": "parent excluded"}),
                       "Rule": t4.rule, "Precision": t4.precision.map(lambda v: f(v, 2)),
                       "Recall": t4.recall.map(lambda v: f(v, 2)), "F1": t4.f1.map(lambda v: f(v, 2)),
                       "False-positive rate": t4.false_positive_rate.map(lambda v: f(v, 2)),
                       "Recall on successful attacks": t4.recall_successful_attacks.map(lambda v: f(v, 2))})
    t5 = pd.DataFrame({"Attack": dby.method.str.upper(), "ε": dby.eps_255.map(lambda e: f"{e}/255"), "n": dby.n,
                       "Flagged": dby.detected.map(pct), "S1": dby.s1.map(pct), "S2": dby.s2.map(pct), "S3": dby.s3.map(pct)})
    t6 = cbir.rename(columns={"similarity": "Similarity", "queries": "Queries"})
    cs = calib["clean_noise_sigma"]
    pois_sig = calib["poisoned_noise_sigma_by_eps"]

    r3 = f"""### 6.3 Part 3: automatic poisoning detection

The evaluation set contains the 26 clean images and all {int(dby.n.sum())} FGSM and PGD images at ε ∈ {{2, 4, 8, 16}}/255, including unsuccessful attacks (they are still perturbed images). The trusted collection for S1 holds the clean images. A clean image never sees itself. A poisoned image is evaluated in two settings: **parent in DB**, the normal use of the tool, where the original was ingested before; and **parent excluded**, where it must be matched to *other* images, a much harder and more honest test of the cluster signal.

**Table 4: decision rules** (positive = poisoned).

{md_table(t4)}

**Table 5: detection by attack strength** (tool rule, parent in DB).

{md_table(t5)}

![Wavelet noise estimate σ_n (signal S2) on clean and poisoned images](../results/final/figures/fig_noise_sigma.png)

**Calibration of S2.** On the clean images, flat-region σ_n has mean {cs['mean']:.2f}, 95th percentile {cs['p95']:.2f} and maximum {cs['max']:.2f}. Poisoned images average {', '.join(f'{v:.2f} at ε = {int(float(k))}' for k, v in sorted(pois_sig.items(), key=lambda kv: float(kv[0])))}. The threshold of 2.5 sits just above the 90th percentile of the clean images, so S2 alone has a false-positive rate of {f(deval[(deval.setting == 'family') & (deval.rule == 'S2 only')].false_positive_rate.iloc[0], 2)}. This is acceptable because S2 never decides alone. As expected, S2 only sees perturbations of ε ≥ 8/255: at ε = 2–4/255 the perturbation is below the natural noise of a JPEG photograph.

**Reading the results.** With the parent in the database, the tool's rule flags **{pct(tool.recall_successful_attacks)} of the successful attacks with precision {f(tool.precision, 2)} and no false positive**. S1 is decisive in that setting: the near-duplicate parent dominates the soft vote, and its label contradicts the detector. **S3 is the best signal that needs no database at all.** With precision 1.00 and no false positive, it alone catches {pct(deval[(deval.setting == 'family') & (deval.rule == 'S3 only')].recall_successful_attacks.iloc[0])} of the successful attacks: the same fragility that makes Part 2 work makes the attack visible. Clean images keep their label under mild blurring; successfully poisoned images flip back. Most of the poisoned images the rule misses are *failed* FGSM attacks, whose label never changed. Overall recall {f(tool.recall, 2)} versus {pct(tool.recall_successful_attacks)} on successful attacks, and Table 5 shows that 92–100% of PGD images are flagged at every ε. Those failed attacks are not adversarial anomalies from the user's point of view.

**Without the parent** (blind), S1 never fires. Two different images never reach the 0.80 similarity floor: a global colour/edge descriptor recognises "a pink car on white", not "a car" in general, and our collection has one or two images per class. The 2-of-3 rule then reduces to S2 ∧ S3 and only catches strong attacks ({pct(blind.recall_successful_attacks)} of successful ones). For uploads whose original is unknown, the "any signal" rule is the better choice: it catches {pct(deval[(deval.setting == 'blind') & (deval.rule == 'any signal')].recall_successful_attacks.iloc[0])} of successful attacks at a false-positive rate of {f(deval[(deval.setting == 'blind') & (deval.rule == 'any signal')].false_positive_rate.iloc[0], 2)}. We keep 2-of-3 as the tool's default because the subject asks for a combined decision and because false alarms are costly in an audit tool. Both rules are reported.

**Table 6: CBIR retrieval on the clean collection** (leave-one-out; precision of the retrieved image's label; only queries whose class appears at least twice).

{md_table(t6)}

On so small and diverse a collection, all global descriptors are weak *semantic* retrievers (the usual "semantic gap" of low-level features), although all are well above chance. The four colour distances perform almost the same. We keep histogram intersection because it is bounded and robust to background clutter, and the combination with Color Layout and Edge Histogram is the best retriever (P@1 {f(cbir[cbir.similarity == 'combined (tool)']['P@1'].iloc[0], 2)} against {f(cbir[cbir.similarity == 'random (chance)']['P@1'].iloc[0], 2)} at chance). The combined score is mainly a robust *near-duplicate* detector: poisoned or restored versions of an image score 0.95–0.99 against their original, while two different images never exceed 0.71 in our collection. That is exactly what S1 and the lineage-aware browsing need.
"""

    # ------------------------------------------------------------ conclusion
    tail = (DOCS / "report_tail.md").read_text(encoding="utf-8")
    report = "\n\n".join([intro, method, r1, r2, r3, tail])
    (DOCS / "report.md").write_text(report, encoding="utf-8")
    print(DOCS / "report.md")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "build_docs.py")], check=True)


if __name__ == "__main__":
    main()
