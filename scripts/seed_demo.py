"""Build the demo collection in database/ (used for the live demo and video).

* every image of data/clean is ingested as a trusted reference;
* a few attacks are generated through the tool, so the database contains
  poisoned records with full attack metadata and lineage;
* one poisoned image is restored (restored record plus filter log);
* two poisoned PNGs are re-ingested as "unknown uploads", so the diagnosis
  can be shown flagging them.

    python scripts/seed_demo.py [--fresh]
"""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mdip.config import DATA_DIR, seed_everything  # noqa: E402
from mdip.imaging import load_image  # noqa: E402
from mdip.service import MDIPService  # noqa: E402

EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="delete the existing demo database first")
    a = ap.parse_args()
    if a.fresh and DATA_DIR.exists():
        for p in (DATA_DIR / "mdip.sqlite", DATA_DIR / "store"):
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    seed_everything()
    svc = MDIPService()
    ids = {}
    for p in sorted((ROOT / "data" / "clean").rglob("*")):
        if p.suffix.lower() in EXTS:
            r = svc.ingest(load_image(p), p.name, trusted=True)
            ids[p.name] = r["id"]
            print(f"#{r['id']:<3} {p.name:<28} {r['record']['top_label']}")

    def ref(label):
        rows = svc.query_by_text(label)["results"]
        return rows[0]["id"] if rows else None

    car = ids["car.jpg"]
    plans = [(car, ref("bus"), "pgd", 8),                         # reference chosen by text search
             (car, None, "pgd", 4),                                # "car -> tree" (potted plant)
             (ids["000000000394.jpg"], ref("cat"), "pgd", 8)]
    poisoned = []
    for src, reference, method, eps in plans:
        r = svc.poison(src, reference_id=reference, target=None if reference else "potted plant",
                       method=method, epsilon=eps / 255)
        poisoned.append(r["id"])
        print(f"poison #{src} -> #{r['id']} {method} eps={eps}: {r['after']} success={r['success']}")
    out = svc.depoison(poisoned[0])
    print(f"restored #{poisoned[0]} -> #{out['id']}: {out['after']} recovered={out['recovered']}")

    # Unknown uploads: poisoned pixels without their lineage, plus a clean photo.
    for pid in poisoned[1:]:
        img = svc.db.load_pixels(pid)
        img = img.copy()
        img[0, 0] = img[0, 0] ^ 1  # different hash, so it is a new record
        r = svc.ingest(img, f"upload_{pid}.png")
        print(f"upload of #{pid} -> #{r['id']} verdict={r['diagnosis']['verdict']}")
    print(svc.db.counts())


if __name__ == "__main__":
    main()
