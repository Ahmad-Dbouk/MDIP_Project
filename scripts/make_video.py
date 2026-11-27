"""Build the 45-second vertical (1080x1920) demo video from screen captures.

Input: docs/video/frames/NN_*.png (screenshots of the tool, in order) and
docs/video/shots.json: [{"file": "...", "caption": "...", "seconds": 3.5,
"focus": [x0, y0, x1, y1]}] where focus is the region of the screenshot to
zoom into (fractions of width/height).

    python scripts/make_video.py
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VID = ROOT / "docs" / "video"
W, H, FPS = 1080, 1920, 30
BG = (24, 30, 41)


def font(size, bold=False):
    for name in (("segoeuib.ttf" if bold else "segoeui.ttf"), "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def caption_layer(text, step, total):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.text((70, 120), "MDIP WORKBENCH", font=font(34, True), fill=(127, 176, 230))
    d.text((70, 170), f"{step:02d} / {total:02d}", font=font(30), fill=(135, 144, 161))
    words, lines, cur = text.split(), [], ""
    f = font(64, True)
    for w in words:
        t = (cur + " " + w).strip()
        if d.textlength(t, font=f) > W - 140:
            lines.append(cur)
            cur = w
        else:
            cur = t
    lines.append(cur)
    for i, line in enumerate(lines):
        d.text((70, 1460 + i * 82), line, font=f, fill=(255, 255, 255))
    d.rectangle((70, 1840, 70 + int((W - 140) * step / total), 1848), fill=(31, 95, 168))
    return np.array(img)


def frame(shot_img, focus, t, base):
    """Slow zoom from the full screenshot into the focus region."""
    h, w = shot_img.shape[:2]
    x0, y0, x1, y1 = focus
    ease = 0.5 - 0.5 * np.cos(np.pi * min(1.0, t * 1.4))
    cx0, cy0 = 0 + (x0 * w - 0) * ease, 0 + (y0 * h - 0) * ease
    cx1, cy1 = w + (x1 * w - w) * ease, h + (y1 * h - h) * ease
    crop = shot_img[int(cy0):int(cy1), int(cx0):int(cx1)]
    box_w, box_h = W - 80, 1180
    s = min(box_w / crop.shape[1], box_h / crop.shape[0])
    crop = cv2.resize(crop, (int(crop.shape[1] * s), int(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = base.copy()
    ox, oy = (W - crop.shape[1]) // 2, 250 + (box_h - crop.shape[0]) // 2
    out[oy:oy + crop.shape[0], ox:ox + crop.shape[1]] = crop
    cv2.rectangle(out, (ox - 2, oy - 2), (ox + crop.shape[1] + 1, oy + crop.shape[0] + 1), (70, 80, 98), 2)
    return out


def main():
    shots = json.loads((VID / "shots.json").read_text(encoding="utf-8"))
    out = VID / "MDIP_demo_vertical.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i, s in enumerate(shots, 1):
        img = np.array(Image.open(VID / "frames" / s["file"]).convert("RGB"))
        base = caption_layer(s["caption"], i, len(shots))
        n = int(s.get("seconds", 3.5) * FPS)
        for k in range(n):
            vw.write(cv2.cvtColor(frame(img, s.get("focus", [0, 0, 1, 1]), k / n, base), cv2.COLOR_RGB2BGR))
    vw.release()
    print(out, sum(s.get("seconds", 3.5) for s in shots), "s")


if __name__ == "__main__":
    sys.exit(main())
