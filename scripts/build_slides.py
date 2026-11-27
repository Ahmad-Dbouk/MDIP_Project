"""Build docs/MDIP_Presentation.pptx: a 3-minute main deck (6 slides) plus an
appendix with the algorithmic details. Numbers are read from results/final.

    python scripts/build_slides.py
"""

import json
import sys
from pathlib import Path

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Emu, Pt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "final"
FIG = RES / "figures"
DST = ROOT / "docs" / "MDIP_Presentation.pptx"

INK = RGBColor(0x1C, 0x22, 0x30)
INK2 = RGBColor(0x4A, 0x52, 0x63)
ACCENT = RGBColor(0x1F, 0x5F, 0xA8)
LINE = RGBColor(0xDD, 0xE1, 0xE7)
W, H = Emu(12192000), Emu(6858000)  # 16:9


def pct(v):
    return f"{100 * v:.0f}%"


class Deck:
    def __init__(self):
        self.p = Presentation()
        self.p.slide_width, self.p.slide_height = W, H
        self.blank = self.p.slide_layouts[6]
        self.n = 0
        self.na = 0

    def slide(self, title, kicker=None, appendix=False):
        s = self.p.slides.add_slide(self.blank)
        if appendix:
            self.na += 1
        else:
            self.n += 1
        bar = s.shapes.add_shape(1, 0, 0, Emu(120000), H)
        bar.fill.solid()
        bar.fill.fore_color.rgb = ACCENT if not appendix else INK2
        bar.line.fill.background()
        if kicker:
            self.text(s, kicker.upper(), 0.55, 0.35, 10, 0.3, size=11, color=ACCENT if not appendix else INK2, bold=True)
        self.text(s, title, 0.55, 0.62, 12.2, 0.8, size=28, bold=True)
        self.text(s, f"A{self.na}" if appendix else f"{self.n}", 12.6, 7.0, 0.6, 0.3, size=10, color=INK2, align=PP_ALIGN.RIGHT)
        return s

    def text(self, s, text, x, y, w, h, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT):
        tb = s.shapes.add_textbox(Emu(int(x * 914400)), Emu(int(y * 914400)), Emu(int(w * 914400)), Emu(int(h * 914400)))
        tf = tb.text_frame
        tf.word_wrap = True
        lines = text if isinstance(text, list) else [text]
        for i, line in enumerate(lines):
            par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            par.alignment = align
            r = par.add_run()
            r.text = line
            r.font.size = Pt(size)
            r.font.color.rgb = color
            r.font.bold = bold
            r.font.name = "Segoe UI"
            par.space_after = Pt(6)
        return tb

    def bullets(self, s, items, x, y, w, h, size=16):
        return self.text(s, [f"•  {t}" for t in items], x, y, w, h, size=size)

    def image(self, s, path, x, y, w=None, h=None):
        if Path(path).exists():
            kw = {}
            if w:
                kw["width"] = Emu(int(w * 914400))
            if h:
                kw["height"] = Emu(int(h * 914400))
            s.shapes.add_picture(str(path), Emu(int(x * 914400)), Emu(int(y * 914400)), **kw)

    def table(self, s, df, x, y, w, h, size=11):
        rows, cols = df.shape[0] + 1, df.shape[1]
        t = s.shapes.add_table(rows, cols, Emu(int(x * 914400)), Emu(int(y * 914400)), Emu(int(w * 914400)),
                               Emu(int(h * 914400))).table
        for j, c in enumerate(df.columns):
            cell = t.cell(0, j)
            cell.text = str(c)
            cell.fill.solid()
            cell.fill.fore_color.rgb = RGBColor(0xE8, 0xED, 0xF3)
        for i, row in enumerate(df.itertuples(index=False), 1):
            for j, v in enumerate(row):
                t.cell(i, j).text = str(v)
                t.cell(i, j).fill.solid()
                t.cell(i, j).fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        for i in range(rows):
            for j in range(cols):
                for par in t.cell(i, j).text_frame.paragraphs:
                    for r in par.runs:
                        r.font.size = Pt(size)
                        r.font.color.rgb = INK
                        r.font.bold = i == 0
                        r.font.name = "Segoe UI"


def main():
    att = pd.read_csv(RES / "attacks_summary.csv")
    dfs = pd.read_csv(RES / "defense_summary.csv")
    op = json.loads((RES / "defense_operating_point.json").read_text())["operating_point"]
    diag = pd.read_csv(RES / "diagnosis_eval.csv")
    base = pd.read_csv(RES / "baseline.csv")
    d = Deck()

    s = d.slide("Adversarial Image Poisoning, Defensive Restoration & Multimedia Indexing", "MDIP project 2026–27")
    d.text(s, "Attack a detector, repair the image, and catch poisoned images automatically.", 0.55, 2.0, 11, 0.6, size=20, color=INK2)
    d.bullets(s, ["Targeted attacks on YOLOv8n: PGD, FGSM, gradient-free noise injection",
                  "Classical defences: Gaussian, median, bilateral, NLM, JPEG; Sobel/Laplacian plus morphology",
                  "SQLite multimedia database with CBIR descriptors and a 3-signal anomaly detector",
                  "CLI and web interface covering ingest → diagnose → poison/de-poison → audit"], 0.55, 3.0, 11.5, 3)

    pgd8 = att[(att.method == "pgd") & (att.eps_255 == 8)].iloc[0]
    fgsm8 = att[(att.method == "fgsm") & (att.eps_255 == 8)].iloc[0]
    noise8 = att[(att.method == "noise") & (att.eps_255 == 8)].iloc[0]
    s = d.slide("Part 1: a targeted, bounded attack", "Attack")
    d.image(s, FIG / "fig_attack_grid.png", 0.55, 1.5, h=5.4)
    d.bullets(s, [f"Target: '{'potted plant'}' (COCO's closest class to 'tree')",
                  "Loss: push the target score up and every other class score down, on the anchors covering the object",
                  f"ε = 8/255: PGD {pct(pgd8.success_rate)} success, FGSM {pct(fgsm8.success_rate)}, noise {pct(noise8.success_rate)}",
                  f"PGD at ε = 8: PSNR {pgd8.psnr:.1f} dB, SSIM {pgd8.ssim:.3f}; uint8, no clipping",
                  "Success = target label on the object (IoU ≥ 0.45) with confidence ≥ 0.50"], 7.9, 1.6, 5.1, 5.3, size=14)

    s = d.slide("Part 2: filtering the attack away", "Defence")
    d.image(s, FIG / "fig_parameter_sweep.png", 0.55, 1.5, w=7.4)
    d.bullets(s, [f"{len(dfs)} pipelines, run on every successful PGD image and on every clean image",
                  f"Operating point: {op['pipeline']}",
                  f"Recovery at ε = 8: {pct(op['recovery_e8'])}, SSIM to clean {op['ssim_e8']:.3f}",
                  f"Clean predictions preserved: {pct(op['clean_preserved'])}",
                  "Too gentle keeps the attack; too strong destroys the object"], 8.2, 1.6, 4.8, 5, size=14)

    tool = diag[(diag.setting == "family") & (diag.rule.str.startswith(">="))].iloc[0]
    blind = diag[(diag.setting == "blind") & (diag.rule.str.startswith(">="))].iloc[0]
    s = d.slide("Part 3: database, CBIR and automatic diagnosis", "Tool")
    d.bullets(s, ["SQLite + PNG store: images (with parent link), attacks, detections, ordered filter logs, descriptors, diagnoses",
                  "CBIR: HSV histogram 16×4×4 + MPEG-7 Color Layout and Edge Histogram; histogram intersection",
                  "S1: the visual cluster says 'car' but the detector says 'tree'",
                  "S2: wavelet noise σ (high-frequency energy)",
                  "S3: label flips under mild blur, median or JPEG",
                  f"Rule: flagged if ≥ 2 of 3. Precision {tool.precision:.2f}, recall {tool.recall:.2f} (parent in DB); "
                  f"{blind.precision:.2f} / {blind.recall:.2f} without it"], 0.55, 1.6, 6.6, 5.4, size=14)
    d.image(s, ROOT / "docs" / "img" / "ui_record.png", 7.4, 1.6, w=5.5)

    s = d.slide("The tool, live", "Demo")
    d.image(s, ROOT / "docs" / "img" / "ui_library.png", 0.55, 1.5, w=6.1)
    d.image(s, ROOT / "docs" / "img" / "ui_poison.png", 6.85, 1.5, w=6.1)
    d.text(s, "Ingest → diagnosis → poison with a reference picked by text search → de-poison → lineage and logs",
           0.55, 6.5, 12, 0.5, size=14, color=INK2)

    s = d.slide("Takeaways", "Conclusion")
    d.bullets(s, ["Gradient attacks (PGD) beat FGSM and gradient-free noise by a wide margin at the same ε",
                  "The perturbation is fragile: simple low-pass filters undo most of it, at a small SSIM cost",
                  "That fragility is itself a detector: label instability under mild blur is the best signal that needs no reference image",
                  "Limits: one small detector, a small image set, a white-box attacker that knows nothing of the defence",
                  "Bonus: the perturbations are model-specific and are not expected to transfer to large multimodal models"],
              0.55, 1.6, 12, 5, size=17)

    # ---------------------------------------------------------------- appendix
    s = d.slide("Appendix A: attack algorithms", "Appendix", appendix=True)
    d.bullets(s, ["Loss L(x) = BCE(p_t, 1) + BCE(max_{c≠t} p_c, 0) over anchors whose box centre lies inside the object and IoU > 0.3",
                  "Reference guidance: + λ (1 − cos(f(x), f(ref))), f = global-average-pooled SPPF features, λ = 1",
                  "PGD: δ₀ ~ U(−ε, ε); x ← Π_ε(x − α·sign ∇L), α = max(1/255, 2.5ε/T), T = 40; check every 5 steps",
                  "FGSM: x' = x − ε·sign ∇L(x)",
                  "Noise: δ ← clip(δ + up₈(N(0, 0.75ε))) accepted only if L decreases (200 queries)",
                  "Integer projection: δ rounded, |δ| ≤ ε·255, x + δ ∈ [0, 255]; geometry 640 × (multiple of 32), so there is no letterbox"],
              0.55, 1.6, 12.2, 5.2, size=14)

    s = d.slide("Appendix B: attack results", "Appendix", appendix=True)
    t = att.copy()
    t["success_rate"] = t.success_rate.map(pct)
    t["psnr"] = t.psnr.map(lambda v: f"{v:.1f}")
    t["ssim"] = t.ssim.map(lambda v: f"{v:.3f}")
    t["mean_target_conf"] = t.mean_target_conf.map(lambda v: "–" if pd.isna(v) else f"{v:.2f}")
    t["seconds"] = t.seconds.map(lambda v: f"{v:.1f}")
    d.table(s, t[["method", "eps_255", "n", "success_rate", "mean_target_conf", "psnr", "ssim", "seconds"]],
            0.55, 1.6, 12.2, 4.6, size=11)

    s = d.slide("Appendix C: defence sweep", "Appendix", appendix=True)
    top = dfs.sort_values(["recovery_e8", "ssim_e8"], ascending=False).head(12)
    tt = pd.DataFrame({"pipeline": top.pipeline, "recovery ε4": top.recovery_e4.map(pct),
                       "recovery ε8": top.recovery_e8.map(pct), "SSIM ε8": top.ssim_e8.map(lambda v: f"{v:.3f}"),
                       "clean kept": top.clean_preserved.map(pct)})
    d.table(s, tt, 0.55, 1.6, 12.2, 5, size=10)

    s = d.slide("Appendix D: diagnosis evaluation", "Appendix", appendix=True)
    dd = diag[["setting", "rule", "precision", "recall", "f1", "false_positive_rate"]]
    d.table(s, dd, 0.55, 1.6, 12.2, 5.2, size=10)

    s = d.slide("Appendix E: contour reconstruction and descriptors", "Appendix", appendix=True)
    d.image(s, FIG / "fig_contours.png", 0.55, 1.5, w=8.2)
    d.bullets(s, ["Median 5 → Sobel (0.7) + Laplacian (0.3) → Otsu",
                  "Opening 3 (ellipse) removes speckle; closing 7 seals contours",
                  "Largest contour inside the detection box, filled",
                  "HSV: 256 bins; CLD: 12 DCT coefficients; EHD: 80 bins; DCD: 3 colours",
                  "S = 0.5·HI + 0.25·(1 − dCLD/255) + 0.25·(1 − dEHD/32)"], 8.9, 1.6, 4.1, 5, size=12)

    DST.parent.mkdir(parents=True, exist_ok=True)
    d.p.save(DST)
    print(DST)


if __name__ == "__main__":
    sys.exit(main())
