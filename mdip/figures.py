"""Report figures (matplotlib, static PNG)."""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .detector import Detection, draw_detections, object_at
from .imaging import amplified_difference, load_image
from .restoration import contour_reconstruction, describe, run_pipeline

# Validated categorical slots 1-3 (blue, orange, aqua); text in ink tokens.
S1, S2, S3 = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
IMG = config.RESULTS_DIR / "images"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight", "lines.linewidth": 2,
})


def _bbox(v):
    return tuple(json.loads(v)) if isinstance(v, str) else tuple(v)


def _claim_text(det, img, box):
    c = object_at(det.detect(img), box)
    return f"{c.label} {c.confidence:.2f}" if c else "no detection"


def attack_grid(det, base, attacks, path, n=3):
    ok = attacks[(attacks.method == "pgd") & (attacks.eps_255 == 8) & attacks.success]
    keys = list(dict.fromkeys(ok.sort_values("psnr", ascending=False).key))[:n]
    if not keys:
        return
    fig, axes = plt.subplots(len(keys), 3, figsize=(9, 2.6 * len(keys)))
    axes = np.atleast_2d(axes)
    for row, key in zip(axes, keys):
        b = base[base.key == key].iloc[0]
        a = ok[ok.key == key].iloc[0]
        clean = load_image(IMG / "clean" / f"{key}.png")
        pois = load_image(config.ROOT / a.file)
        cd, pd_ = det.detect(clean), det.detect(pois)
        row[0].imshow(draw_detections(clean, cd))
        row[0].set_title(f"clean: {b.label} {b.confidence:.2f}", color=INK)
        row[1].imshow(draw_detections(pois, pd_))
        row[1].set_title(f"PGD ε=8/255: {a.after_label} {a.after_conf:.2f}", color=INK)
        row[2].imshow(amplified_difference(clean, pois, 10))
        row[2].set_title(f"|δ|×10  PSNR {a.psnr:.1f} dB  SSIM {a.ssim:.3f}", color=INK)
        for ax in row:
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def eps_curve(attacks, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for (m, c, lab) in (("pgd", S1, "PGD"), ("fgsm", S2, "FGSM"), ("noise", S3, "Noise injection")):
        g = attacks[attacks.method == m].groupby("eps_255")
        sr = g.success.mean() * 100
        axes[0].plot(sr.index, sr.values, marker="o", ms=5, color=c, label=lab)
        axes[1].plot(g.ssim.mean().index, g.ssim.mean().values, marker="o", ms=5, color=c, label=lab)
    axes[0].set_xlabel("ε (×1/255)")
    axes[0].set_ylabel("targeted success rate (%)")
    axes[0].set_ylim(-3, 103)
    axes[1].set_xlabel("ε (×1/255)")
    axes[1].set_ylabel("SSIM clean vs poisoned")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xticks([2, 4, 8, 16], ["2", "4", "8", "16"])
    axes[0].legend(loc="center right")
    axes[0].set_title("Attack success", color=INK, loc="left")
    axes[1].set_title("Imperceptibility", color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sweep_figure(table, path):
    g = table[table.family == "gaussian"]
    m = table[table.family == "median"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3))
    ax = axes[0]
    for s, c in ((0.5, S1), (1.0, S2), (2.0, S3)):
        h = g[np.isclose(g.sigma, s)].sort_values("ksize")
        ax.plot(h.ksize, h.recovery_e8 * 100, marker="o", ms=5, color=c, label=f"Gaussian σ={s}")
    ax.plot(m.sort_values("ksize").ksize, m.sort_values("ksize").recovery_e8 * 100, marker="s", ms=5,
            color=INK2, linestyle="--", label="median")
    ax.set_xlabel("kernel size")
    ax.set_ylabel("recovery rate at ε=8 (%)")
    ax.set_ylim(-3, 103)
    ax.set_xticks([3, 5, 7, 9])
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Recovery vs kernel size", color=INK, loc="left")
    ax = axes[1]
    for s, c in ((0.5, S1), (1.0, S2), (2.0, S3)):
        h = g[np.isclose(g.sigma, s)].sort_values("ksize")
        ax.plot(h.ksize, h.ssim_e8, marker="o", ms=5, color=c, label=f"Gaussian σ={s}")
    ax.plot(m.sort_values("ksize").ksize, m.sort_values("ksize").ssim_e8, marker="s", ms=5, color=INK2,
            linestyle="--", label="median")
    ax.set_xlabel("kernel size")
    ax.set_ylabel("SSIM to clean original")
    ax.set_xticks([3, 5, 7, 9])
    ax.set_title("Fidelity vs kernel size", color=INK, loc="left")
    op = table[table.operating_point]
    if len(op):
        o = op.iloc[0]
        if o.family in ("gaussian", "median") and not pd.isna(o.ksize):
            axes[0].annotate("operating point", (o.ksize, o.recovery_e8 * 100), xytext=(10, -22),
                             textcoords="offset points", color=INK, fontsize=8,
                             arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8})
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def defense_grid(det, base, attacks, sweep, path, n=2):
    ok = attacks[(attacks.method == "pgd") & (attacks.eps_255 == 8) & attacks.success]
    keys = list(dict.fromkeys(ok.key))[:n]
    if not keys:
        return
    pipes = [[{"op": "gaussian", "ksize": 5, "sigma": 1.0}], [{"op": "median", "ksize": 5}],
             [{"op": "bilateral", "d": 9, "sigma_color": 50.0, "sigma_space": 50.0}], [{"op": "jpeg", "quality": 75}]]
    fig, axes = plt.subplots(len(keys), 2 + len(pipes), figsize=(2.2 * (2 + len(pipes)), 2.2 * len(keys)))
    axes = np.atleast_2d(axes)
    for row, key in zip(axes, keys):
        b = base[base.key == key].iloc[0]
        box = _bbox(b.bbox)
        a = ok[ok.key == key].iloc[0]
        clean = load_image(IMG / "clean" / f"{key}.png")
        pois = load_image(config.ROOT / a.file)
        panels = [("clean", clean), ("poisoned", pois)] + [(describe(p).replace("(", "\n("), run_pipeline(pois, p)[0]) for p in pipes]
        for ax, (title, im) in zip(row, panels):
            dets = det.detect(im)
            ax.imshow(draw_detections(im, dets))
            ax.set_title(f"{title}\n→ {_claim_text(det, im, box)}", fontsize=7, color=INK)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def contour_figure(base, attacks, path):
    ok = attacks[(attacks.method == "pgd") & (attacks.eps_255 == 8) & attacks.success]
    if not len(ok):
        return
    a = ok.iloc[0]
    b = base[base.key == a.key].iloc[0]
    pois = load_image(config.ROOT / a.file)
    res = contour_reconstruction(pois, _bbox(b.bbox))
    raw = contour_reconstruction(pois, _bbox(b.bbox), denoise={"op": "gaussian", "ksize": 1, "sigma": 0.1})
    stages = [("poisoned input", pois), ("Sobel, no denoising", raw["sobel"]), ("Sobel after median 5", res["sobel"]),
              ("Laplacian after median 5", res["laplacian"]), ("Otsu threshold", res["edges"]),
              ("opening 3×3", res["opened"]), ("closing 7×7", res["closed"]), ("recovered silhouette", res["overlay"])]
    fig, axes = plt.subplots(2, 4, figsize=(11, 5))
    for ax, (t, im) in zip(axes.flat, stages):
        ax.imshow(im, cmap="gray")
        ax.set_title(t, fontsize=8, color=INK)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def noise_sigma_hist(sig, path):
    fig, ax = plt.subplots(figsize=(6, 3))
    clean = sig[sig.kind == "clean"].noise_sigma
    bins = np.linspace(0, max(8, sig.noise_sigma.max() + 0.5), 33)
    ax.hist(clean, bins=bins, color=S1, alpha=0.9, label="clean", edgecolor="white", linewidth=1)
    for e, c in ((4, S3), (8, S2)):
        p = sig[(sig.kind == "poisoned") & (sig.eps_255 == e) & (sig.method == "pgd")].noise_sigma
        ax.hist(p, bins=bins, color=c, alpha=0.75, label=f"PGD ε={e}/255", edgecolor="white", linewidth=1)
    from .diagnosis import HF_THRESHOLD

    ax.axvline(HF_THRESHOLD, color=INK, lw=1, linestyle="--")
    ax.text(HF_THRESHOLD + 0.1, ax.get_ylim()[1] * 0.9, f"threshold {HF_THRESHOLD}", fontsize=8, color=INK)
    ax.set_xlabel("flat-region wavelet noise σ (S2)")
    ax.set_ylabel("images")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
