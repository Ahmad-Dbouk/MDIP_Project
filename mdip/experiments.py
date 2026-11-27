"""Reproducible experiments for the report.

    python -m mdip.experiments                 run every stage
    python -m mdip.experiments --stage attack  one stage (baseline, attack, defense, diagnosis, cbir, figures)

Outputs go to results/final/: CSV tables, JSON logs with every parameter,
intermediate images (clean, poisoned, filtered) and the report figures.
All randomness comes from the fixed seed in mdip.config.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from . import descriptors as D
from .attacks import targeted_attack
from .config import RESULTS_DIR, SEED
from .detector import Detection, Detector, draw_detections, object_at
from .detector import main_object
from .diagnosis import CONF_DROP, PROBES, cbir_signal, hf_signal, stability_signal
from .imaging import amplified_difference, load_image, save_png, to_attack_size
from .metrics import perturbation_stats, quality
from .restoration import contour_reconstruction, describe, run_pipeline

OUT = RESULTS_DIR
IMG = OUT / "images"
CLEAN_DIRS = [config.ROOT / "data" / "clean"]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

# Targets: the project's example is car -> tree; COCO's closest class to a tree
# is "potted plant". Every image is attacked towards the same target so that
# success rates are comparable; a potted plant source is attacked towards "car".
TARGET = "potted plant"
FALLBACK_TARGET = "car"

ATTACK_GRID = {
    "noise": [8, 16],
    "fgsm": [2, 4, 8, 16],
    "pgd": [2, 4, 8, 16],
}
NOISE_QUERIES = 200

SWEEP = (
    [[{"op": "gaussian", "ksize": k, "sigma": s}] for k in (3, 5, 7, 9) for s in (0.5, 1.0, 1.5, 2.0)]
    + [[{"op": "median", "ksize": k}] for k in (3, 5, 7, 9)]
    + [[{"op": "bilateral", "d": 9, "sigma_color": c, "sigma_space": 50.0}] for c in (25.0, 50.0, 75.0)]
    + [[{"op": "nlm", "h": h, "template": 7, "search": 21}] for h in (5.0, 10.0)]
    + [[{"op": "jpeg", "quality": q}] for q in (90, 75, 50)]
    + [[{"op": "edge_guided", "strong": s, "mild": 3, "edge_dilate": 5}] for s in (5, 7)]
    + [[{"op": "median", "ksize": 3}, {"op": "jpeg", "quality": 75}]]
)
RECOVERY_CONF = 0.25    # the detector's own reporting threshold
STRICT_CONF = 0.50


def _dump(obj, path: Path):
    def conv(o):
        if isinstance(o, (np.floating,)):
            return None if not math.isfinite(float(o)) else float(o)
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return o.as_posix()
        if isinstance(o, Detection):
            return o.as_dict()
        raise TypeError(type(o))

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=conv), encoding="utf-8")


def _rel(p: Path) -> str:
    return p.relative_to(config.ROOT).as_posix()


def clean_images() -> list[Path]:
    files = []
    for d in CLEAN_DIRS:
        files += sorted(p for p in d.rglob("*") if p.suffix.lower() in EXTS)
    return files


def environment() -> dict:
    import torch
    import ultralytics

    return {"python": platform.python_version(), "torch": torch.__version__,
            "ultralytics": ultralytics.__version__, "platform": platform.platform(),
            "seed": SEED, "model": str(config.MODEL_PATH.name)}


# ----------------------------------------------------------------- stage 1
def stage_baseline(det: Detector) -> pd.DataFrame:
    rows = []
    for p in clean_images():
        img = to_attack_size(load_image(p))
        dets = det.detect(img)
        main = main_object(dets)
        key = p.stem[-12:] if p.parent.name == "coco" else p.stem[:24]
        save_png(img, IMG / "clean" / f"{key}.png")
        save_png(draw_detections(img, dets), IMG / "clean" / f"{key}_det.png")
        rows.append({"key": key, "file": _rel(p), "height": img.shape[0], "width": img.shape[1],
                     "label": main.label if main else None, "confidence": round(main.confidence, 4) if main else None,
                     "class_id": main.class_id if main else None,
                     "bbox": [round(v, 1) for v in main.bbox] if main else None, "n_detections": len(dets),
                     "usable": bool(main and main.confidence >= 0.5)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "baseline.csv", index=False)
    print(f"baseline: {len(df)} images, {int(df.usable.sum())} usable (main object confidence >= 0.5)")
    return df


# ----------------------------------------------------------------- stage 2
def stage_attack(det: Detector, base: pd.DataFrame) -> pd.DataFrame:
    rows, logs = [], []
    usable = base[base.usable]
    total = sum(len(v) for v in ATTACK_GRID.values()) * len(usable)
    n = 0
    for _, b in usable.iterrows():
        clean = load_image(IMG / "clean" / f"{b.key}.png")
        source = Detection(int(b.class_id), b.label, float(b.confidence), tuple(b.bbox))
        target = FALLBACK_TARGET if b.label == TARGET else TARGET
        for method, eps_list in ATTACK_GRID.items():
            for e in eps_list:
                n += 1
                res = targeted_attack(det, clean, target, method=method, epsilon=e / 255, seed=SEED,
                                      source=source, steps=NOISE_QUERIES if method == "noise" else None)
                q = quality(res.clean, res.poisoned)
                st = perturbation_stats(res.clean, res.poisoned)
                name = f"{b.key}_{method}_e{e}"
                path = save_png(res.poisoned, IMG / "poisoned" / f"{name}.png")
                row = {"key": b.key, "method": method, "eps_255": e, "source_label": b.label,
                       "source_conf": b.confidence, "target": target, "after_label": res.after.label if res.after else None,
                       "after_conf": round(res.after.confidence, 4) if res.after else None,
                       "success": res.success, "psnr": q["psnr"], "ssim": q["ssim"], "linf": st["linf_255"],
                       "saturated_added": st["saturated_added"], "steps": res.params.get("steps"),
                       "seconds": round(res.seconds, 2), "file": _rel(path)}
                rows.append(row)
                logs.append({**row, "params": res.params, "history": res.history})
                print(f"[{n}/{total}] {name}: {row['after_label']} {row['after_conf']} "
                      f"success={res.success} psnr={q['psnr']} ssim={q['ssim']} ({res.seconds:.1f}s)", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "attacks.csv", index=False)
    _dump(logs, OUT / "attacks_log.json")
    summary = (df.groupby(["method", "eps_255"])
               .agg(n=("success", "size"), success_rate=("success", "mean"), psnr=("psnr", "mean"),
                    ssim=("ssim", "mean"), mean_target_conf=("after_conf", lambda s: s.where(df.loc[s.index, "success"]).mean()),
                    seconds=("seconds", "mean"))
               .reset_index())
    summary.to_csv(OUT / "attacks_summary.csv", index=False)
    print(summary.to_string(index=False))
    return df


# ----------------------------------------------------------------- stage 3
def stage_defense(det: Detector, base: pd.DataFrame, attacks: pd.DataFrame) -> pd.DataFrame:
    """Sweep every configuration on (a) successful PGD images at eps 4 and 8 and
    (b) the clean images (a defence must not break clean predictions)."""
    victims = attacks[(attacks.method == "pgd") & attacks.eps_255.isin([4, 8]) & attacks.success]
    usable = base[base.usable].set_index("key")
    rows = []
    for _, v in victims.iterrows():
        b = usable.loc[v.key]
        clean = load_image(IMG / "clean" / f"{v.key}.png")
        pois = load_image(config.ROOT / v.file)
        for steps in SWEEP:
            out, log = run_pipeline(pois, steps)
            claim = object_at(det.detect(out), b.bbox)
            q = quality(clean, out)
            rows.append({"set": f"poisoned_e{v.eps_255}", "key": v.key, "pipeline": describe(steps),
                         "family": steps[0]["op"] if len(steps) == 1 else "combo",
                         "ksize": steps[0].get("ksize"), "sigma": steps[0].get("sigma"),
                         "label": claim.label if claim else None, "conf": round(claim.confidence, 4) if claim else None,
                         "recovered": bool(claim and claim.label == b.label and claim.confidence >= RECOVERY_CONF),
                         "recovered_strict": bool(claim and claim.label == b.label and claim.confidence >= STRICT_CONF),
                         "target_kept": bool(claim and claim.label == v.target),
                         "ssim": q["ssim"], "psnr": q["psnr"]})
    for key, b in usable.iterrows():
        clean = load_image(IMG / "clean" / f"{key}.png")
        for steps in SWEEP:
            out, _ = run_pipeline(clean, steps)
            claim = object_at(det.detect(out), b.bbox)
            q = quality(clean, out)
            rows.append({"set": "clean", "key": key, "pipeline": describe(steps),
                         "family": steps[0]["op"] if len(steps) == 1 else "combo",
                         "ksize": steps[0].get("ksize"), "sigma": steps[0].get("sigma"),
                         "label": claim.label if claim else None, "conf": round(claim.confidence, 4) if claim else None,
                         "recovered": bool(claim and claim.label == b.label and claim.confidence >= RECOVERY_CONF),
                         "recovered_strict": bool(claim and claim.label == b.label and claim.confidence >= STRICT_CONF),
                         "target_kept": False, "ssim": q["ssim"], "psnr": q["psnr"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "defense_sweep.csv", index=False)

    agg = []
    for pipe, g in df.groupby("pipeline", sort=False):
        r = {"pipeline": pipe, "family": g.family.iloc[0], "ksize": g.ksize.iloc[0], "sigma": g.sigma.iloc[0]}
        for s in ("poisoned_e4", "poisoned_e8"):
            h = g[g.set == s]
            r[f"recovery_{s[-2:]}"] = round(h.recovered.mean(), 4) if len(h) else None
            r[f"recovery_strict_{s[-2:]}"] = round(h.recovered_strict.mean(), 4) if len(h) else None
            r[f"ssim_{s[-2:]}"] = round(h.ssim.mean(), 4) if len(h) else None
            r[f"n_{s[-2:]}"] = len(h)
        c = g[g.set == "clean"]
        r["clean_preserved"] = round(c.recovered.mean(), 4)
        r["clean_ssim"] = round(c.ssim.mean(), 4)
        agg.append(r)
    table = pd.DataFrame(agg)
    # Operating point: best recovery at eps 8 among pipelines that keep >= 90 %
    # of clean predictions and mean SSIM to the clean image >= 0.80; ties -> SSIM.
    ok = table[(table.clean_preserved >= 0.9) & (table.ssim_e8 >= 0.80)]
    best = ok.sort_values(["recovery_e8", "ssim_e8"], ascending=False).iloc[0] if len(ok) else None
    table["operating_point"] = table.pipeline == (best.pipeline if best is not None else "")
    table.to_csv(OUT / "defense_summary.csv", index=False)
    print(table.to_string(index=False))
    if best is not None:
        print(f"operating point: {best.pipeline}  recovery e8={best.recovery_e8} ssim={best.ssim_e8} "
              f"clean preserved={best.clean_preserved}")
    _dump({"rule": "max recovery at eps 8 subject to clean_preserved >= 0.9 and SSIM >= 0.80; ties by SSIM",
           "operating_point": best.to_dict() if best is not None else None,
           "recovery_confidence": RECOVERY_CONF, "strict_confidence": STRICT_CONF,
           "n_victims": int(len(victims))}, OUT / "defense_operating_point.json")
    return table


# ----------------------------------------------------------------- stage 4
def stage_diagnosis(det: Detector, base: pd.DataFrame, attacks: pd.DataFrame) -> pd.DataFrame:
    """Compute the three signals for every clean image and every poisoned image.

    The CBIR reference set is the clean collection. Two settings:
    * ``family``  the poisoned image's parent is in the database (normal tool use)
    * ``blind``   the parent is excluded: only other images can vote
    A clean image never sees itself."""
    usable = base[base.usable]
    clean_imgs = {k: load_image(IMG / "clean" / f"{k}.png") for k in usable.key}
    clean_desc = {k: D.compute_all(v) for k, v in clean_imgs.items()}
    labels = dict(zip(usable.key, usable.label))

    def neighbours(desc, exclude):
        rows = [{"id": k, "label": labels[k], **D.similarity(desc, d)} for k, d in clean_desc.items() if k not in exclude]
        return sorted(rows, key=lambda r: r["score"], reverse=True)

    samples = [("clean", k, None, None, clean_imgs[k]) for k in usable.key]
    pois = attacks[attacks.method.isin(["pgd", "fgsm"]) & attacks.eps_255.isin([2, 4, 8, 16])]
    samples += [("poisoned", r.key, r.method, r.eps_255, load_image(config.ROOT / r.file)) for r in pois.itertuples()]
    success = {(r.key, r.method, r.eps_255): r.success for r in attacks.itertuples()}
    rows = []
    for kind, key, method, eps, img in samples:
        dets = det.detect(img)
        main = main_object(dets)
        desc = D.compute_all(img)
        s2 = hf_signal(img)
        s3 = stability_signal(det, img, main)
        rec = {"kind": kind, "key": key, "method": method, "eps_255": eps,
               "attack_success": success.get((key, method, eps)) if kind == "poisoned" else None,
               "detected": main.label if main else None, "noise_sigma": s2["noise_sigma"],
               "hf_ratio": s2["hf_energy_ratio"], "s2": s2["fired"], "s3": s3["fired"], "flips": s3.get("flips")}
        for mode, exclude in (("family", {key} if kind == "clean" else set()), ("blind", {key})):
            s1 = cbir_signal(desc, main.label if main else None, neighbours(desc, exclude))
            rec[f"s1_{mode}"] = s1["fired"]
            rec[f"cluster_{mode}"] = s1.get("cluster_label")
            rec[f"nearest_{mode}"] = s1.get("nearest_similarity")
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "diagnosis_signals.csv", index=False)

    from sklearn.metrics import precision_score, recall_score, f1_score

    y = (df.kind == "poisoned").to_numpy()
    out = []
    for mode in ("family", "blind"):
        s1, s2, s3 = df[f"s1_{mode}"].to_numpy(), df.s2.to_numpy(), df.s3.to_numpy()
        rules = {"S1 only": s1, "S2 only": s2, "S3 only": s3, "any signal": s1 | s2 | s3,
                 ">= 2 of 3 (tool rule)": (s1.astype(int) + s2 + s3) >= 2, "all three": s1 & s2 & s3}
        for name, pred in rules.items():
            out.append({"setting": mode, "rule": name,
                        "precision": round(precision_score(y, pred, zero_division=0), 3),
                        "recall": round(recall_score(y, pred, zero_division=0), 3),
                        "f1": round(f1_score(y, pred, zero_division=0), 3),
                        "false_positive_rate": round(float(pred[~y].mean()), 3),
                        "recall_successful_attacks": round(float(pred[y & (df.attack_success == True).to_numpy()].mean()), 3)})
    table = pd.DataFrame(out)
    table.to_csv(OUT / "diagnosis_eval.csv", index=False)
    by_eps = (df[df.kind == "poisoned"].assign(rule=lambda d: (d.s1_family.astype(int) + d.s2 + d.s3) >= 2)
              .groupby(["method", "eps_255"]).agg(n=("rule", "size"), detected=("rule", "mean"),
                                                   s1=("s1_family", "mean"), s2=("s2", "mean"), s3=("s3", "mean")).reset_index())
    by_eps.to_csv(OUT / "diagnosis_by_eps.csv", index=False)
    print(table.to_string(index=False))
    print(by_eps.to_string(index=False))
    clean_sig = df[df.kind == "clean"].noise_sigma
    _dump({"clean_noise_sigma": {"mean": clean_sig.mean(), "p95": clean_sig.quantile(0.95), "max": clean_sig.max()},
           "poisoned_noise_sigma_by_eps": df[df.kind == "poisoned"].groupby("eps_255").noise_sigma.mean().to_dict(),
           "probes": PROBES, "conf_drop": CONF_DROP}, OUT / "diagnosis_calibration.json")
    return table


# ----------------------------------------------------------------- stage 5
def stage_cbir(base: pd.DataFrame) -> pd.DataFrame:
    """Leave-one-out retrieval on the clean collection: precision@k of the
    retrieved images' labels for each distance."""
    usable = base[base.usable]
    descs = {k: D.compute_all(load_image(IMG / "clean" / f"{k}.png")) for k in usable.key}
    labels = dict(zip(usable.key, usable.label))
    metrics = {
        "histogram intersection (HSV)": lambda a, b: D.histogram_intersection(a["hsv"], b["hsv"]),
        "chi-square (HSV)": lambda a, b: -D.chi_square(a["hsv"], b["hsv"]),
        "Bhattacharyya (HSV)": lambda a, b: -D.bhattacharyya(a["hsv"], b["hsv"]),
        "cosine (HSV)": lambda a, b: float(np.dot(a["hsv"], b["hsv"]) / (np.linalg.norm(a["hsv"]) * np.linalg.norm(b["hsv"]) + 1e-9)),
        "Color Layout (MPEG-7)": lambda a, b: -D.cld_distance(a["cld"], b["cld"]),
        "Edge Histogram (MPEG-7)": lambda a, b: -D.ehd_distance(a["ehd"], b["ehd"]),
        "combined (tool)": lambda a, b: D.similarity(a, b)["score"],
    }
    rows = []
    for name, f in metrics.items():
        p1, p3, has_same = [], [], []
        for k, d in descs.items():
            ranked = sorted((o for o in descs if o != k), key=lambda o: f(d, descs[o]), reverse=True)
            same = [labels[o] == labels[k] for o in ranked]
            if sum(labels[o] == labels[k] for o in descs if o != k) == 0:
                continue  # no other image of this class: precision undefined
            p1.append(same[0])
            p3.append(np.mean(same[:3]))
        rows.append({"similarity": name, "queries": len(p1), "P@1": round(float(np.mean(p1)), 3),
                     "P@3": round(float(np.mean(p3)), 3)})
    # Chance level: probability that a random other image has the same label.
    chance = []
    for k in descs:
        others = [o for o in descs if o != k]
        same = sum(labels[o] == labels[k] for o in others)
        if same:
            chance.append(same / len(others))
    rows.append({"similarity": "random (chance)", "queries": len(chance), "P@1": round(float(np.mean(chance)), 3),
                 "P@3": round(float(np.mean(chance)), 3)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "cbir_eval.csv", index=False)
    print(df.to_string(index=False))
    return df


# ----------------------------------------------------------------- stage 6
def stage_figures(det: Detector, base: pd.DataFrame, attacks: pd.DataFrame):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .figures import (attack_grid, contour_figure, defense_grid, eps_curve, noise_sigma_hist,
                          sweep_figure)

    figs = OUT / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    attack_grid(det, base, attacks, figs / "fig_attack_grid.png")
    eps_curve(attacks, figs / "fig_success_vs_eps.png")
    sweep = pd.read_csv(OUT / "defense_summary.csv")
    sweep_figure(sweep, figs / "fig_parameter_sweep.png")
    defense_grid(det, base, attacks, SWEEP, figs / "fig_defense_grid.png")
    contour_figure(base, attacks, figs / "fig_contours.png")
    if (OUT / "diagnosis_signals.csv").exists():
        noise_sigma_hist(pd.read_csv(OUT / "diagnosis_signals.csv"), figs / "fig_noise_sigma.png")
    plt.close("all")
    print(f"figures written to {figs}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all",
                    choices=["all", "baseline", "attack", "defense", "diagnosis", "cbir", "figures"])
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    config.seed_everything(SEED)
    det = Detector()
    t0 = time.time()
    _dump({"environment": environment(), "attack_grid": ATTACK_GRID, "target": TARGET,
           "noise_queries": NOISE_QUERIES, "pgd_steps": config.DEFAULT_PGD_STEPS,
           "success_confidence": config.SUCCESS_CONFIDENCE, "match_iou": config.MATCH_IOU,
           "sweep": [describe(s) for s in SWEEP]}, OUT / "run_config.json")
    stages = ["baseline", "attack", "defense", "diagnosis", "cbir", "figures"] if a.stage == "all" else [a.stage]
    base = stage_baseline(det) if "baseline" in stages else pd.read_csv(OUT / "baseline.csv", converters={"bbox": json.loads})
    attacks = stage_attack(det, base) if "attack" in stages else (
        pd.read_csv(OUT / "attacks.csv") if (OUT / "attacks.csv").exists() else None)
    if "defense" in stages:
        stage_defense(det, base, attacks)
    if "diagnosis" in stages:
        stage_diagnosis(det, base, attacks)
    if "cbir" in stages:
        stage_cbir(base)
    if "figures" in stages:
        stage_figures(det, base, attacks)
    print(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
