"""Draw docs/img/architecture.png and docs/img/schema.png."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "img"
OUT.mkdir(parents=True, exist_ok=True)
INK, INK2, LINE, FILL, ACC = "#1c2230", "#4a5263", "#9aa3b2", "#f4f6f9", "#1f5fa8"


def box(ax, x, y, w, h, title, lines=(), accent=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.01",
                                fc="#e8f0fa" if accent else FILL, ec=ACC if accent else LINE, lw=1.2))
    ax.text(x + w / 2, y + h - 0.035, title, ha="center", va="top", fontsize=9.5, weight="bold", color=INK)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.085 - i * 0.042, t, ha="center", va="top", fontsize=7.8, color=INK2)


def arrow(ax, x1, y1, x2, y2, text=None):
    ax.annotate("", (x2, y2), (x1, y1), arrowprops={"arrowstyle": "-|>", "color": INK2, "lw": 1})
    if text:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.012, text, ha="center", fontsize=7, color=INK2)


def architecture():
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.03, 0.80, 0.2, 0.15, "CLI", ["python -m mdip …"])
    box(ax, 0.27, 0.80, 0.2, 0.15, "Web interface", ["FastAPI + HTML/CSS/JS"])
    box(ax, 0.03, 0.52, 0.44, 0.2, "service.py: workflow", ["ingest · diagnose · poison · de-poison", "query by image / text · browse · lineage"], accent=True)
    box(ax, 0.55, 0.78, 0.2, 0.18, "detector.py", ["YOLOv8n (COCO)", "inference + gradients"])
    box(ax, 0.78, 0.78, 0.2, 0.18, "attacks.py", ["noise · FGSM · PGD", "targeted, L∞ ≤ ε"])
    box(ax, 0.55, 0.53, 0.2, 0.18, "restoration.py", ["filters + ordered log", "contour reconstruction"])
    box(ax, 0.78, 0.53, 0.2, 0.18, "diagnosis.py", ["S1 CBIR · S2 HF", "S3 stability · 2 of 3"])
    box(ax, 0.55, 0.28, 0.2, 0.18, "descriptors.py", ["HSV 256 · CLD 12", "EHD 80 · DCD"])
    box(ax, 0.03, 0.06, 0.44, 0.34, "database.py", ["SQLite: images (parent_id) · attacks", "detections · filter_logs", "descriptors · diagnoses", "", "store/ original | poisoned | restored PNG"])
    box(ax, 0.55, 0.04, 0.43, 0.18, "experiments.py / figures.py", ["parameter sweeps, metrics, tables", "results/final/"])
    arrow(ax, 0.13, 0.80, 0.18, 0.72)
    arrow(ax, 0.37, 0.80, 0.32, 0.72)
    arrow(ax, 0.47, 0.64, 0.55, 0.84)
    arrow(ax, 0.47, 0.62, 0.55, 0.62)
    arrow(ax, 0.47, 0.58, 0.55, 0.38)
    arrow(ax, 0.25, 0.52, 0.25, 0.40)
    arrow(ax, 0.75, 0.87, 0.78, 0.87)
    arrow(ax, 0.88, 0.53, 0.88, 0.47)
    ax.text(0.88, 0.44, "uses detector,\nrestoration probes,\ndescriptors", ha="center", va="top", fontsize=7, color=INK2)
    fig.savefig(OUT / "architecture.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def schema():
    tables = {
        "images": (0.36, 0.42, ["id PK", "uid", "kind", "parent_id FK→images", "status", "file_path", "sha256", "width, height", "name", "top_label, top_confidence", "created_at"]),
        "attacks": (0.02, 0.50, ["id PK", "image_id FK (1:1)", "source_image_id FK", "reference_image_id FK", "attack_type", "source_label, target_label", "epsilon, epsilon_255", "steps, seed", "psnr, ssim, success", "params_json"]),
        "detections": (0.70, 0.56, ["id PK", "image_id FK", "context, rank", "class_id, label", "confidence", "x1, y1, x2, y2", "model"]),
        "filter_logs": (0.02, 0.06, ["id PK", "image_id FK", "input_image_id FK", "step_order", "operation", "params_json", "duration_ms"]),
        "descriptors": (0.70, 0.22, ["image_id FK  PK", "name  PK", "dims", "vector BLOB"]),
        "diagnoses": (0.36, 0.02, ["id PK", "image_id FK", "verdict", "score", "signals_json", "rule"]),
    }
    fig, ax = plt.subplots(figsize=(10, 6.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    geo = {}
    for name, (x, y, cols) in tables.items():
        h = 0.05 + 0.034 * len(cols)
        w = 0.28
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.008",
                                    fc="#ffffff", ec=ACC if name == "images" else LINE, lw=1.3))
        ax.add_patch(plt.Rectangle((x, y + h - 0.045), w, 0.045, fc="#e8f0fa" if name == "images" else FILL, ec="none"))
        ax.text(x + 0.01, y + h - 0.023, name, va="center", fontsize=9.5, weight="bold", color=INK)
        for i, c in enumerate(cols):
            ax.text(x + 0.012, y + h - 0.068 - i * 0.034, c, va="center", fontsize=7.6, color=INK2, family="monospace")
        geo[name] = (x, y, w, h)
    ix, iy, iw, ih = geo["images"]
    for name in ("attacks", "detections", "filter_logs", "descriptors", "diagnoses"):
        x, y, w, h = geo[name]
        sx = x + w if x < ix else x
        tx = ix if x < ix else ix + iw
        if name == "diagnoses":
            ax.annotate("", (ix + iw / 2, iy), (x + w / 2, y + h), arrowprops={"arrowstyle": "-|>", "color": INK2})
            continue
        ax.annotate("", (tx, iy + ih / 2), (sx, y + h / 2), arrowprops={"arrowstyle": "-|>", "color": INK2})
    ax.annotate("", (ix + iw - 0.02, iy + ih), (ix + iw, iy + ih - 0.12),
                arrowprops={"arrowstyle": "-|>", "color": ACC, "connectionstyle": "arc3,rad=-1.2"})
    ax.text(ix + iw + 0.005, iy + ih + 0.005, "parent_id\n(lineage)", fontsize=7.5, color=ACC)
    fig.savefig(OUT / "schema.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture()
    schema()
    print(OUT)
