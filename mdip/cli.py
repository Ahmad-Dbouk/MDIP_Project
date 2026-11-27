"""Command-line interface.

    python -m mdip init [--seed-dir data/clean]       create the database, ingest trusted references
    python -m mdip ingest IMAGE [IMAGE ...]           add images (detect, describe, diagnose)
    python -m mdip diagnose ID
    python -m mdip depoison ID [--pipeline "median:ksize=5"]
    python -m mdip search TEXT                        query by text label
    python -m mdip query (ID | --image PATH)          query by image
    python -m mdip poison ID --reference RID | --target LABEL [--method pgd --eps 8]
    python -m mdip list [--status flagged]
    python -m mdip show ID                            record, attack and filter logs
    python -m mdip lineage ID
    python -m mdip export ID OUT.png
    python -m mdip serve [--port 8000]                start the web interface
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import config

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_pipeline(text: str) -> list[dict]:
    """"median:ksize=5,jpeg:quality=75" -> [{"op": "median", "ksize": 5}, ...]"""
    steps = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        op, _, args = part.partition(":")
        step = {"op": op.strip()}
        for kv in filter(None, args.split(";")):
            k, _, v = kv.partition("=")
            v = v.strip()
            try:
                step[k.strip()] = int(v)
            except ValueError:
                try:
                    step[k.strip()] = float(v)
                except ValueError:
                    step[k.strip()] = v
        steps.append(step)
    return steps


def _table(rows: list[dict], cols: list[str]):
    if not rows:
        print("(no records)")
        return
    widths = {c: max(len(c), *(len(str(r.get(c, "") if r.get(c) is not None else "")) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    print("  ".join("-" * widths[c] for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c) if r.get(c) is not None else "").ljust(widths[c]) for c in cols))


def _images(paths):
    for p in paths:
        p = Path(p)
        if p.is_dir():
            yield from sorted(q for q in p.rglob("*") if q.suffix.lower() in IMAGE_EXT)
        elif p.suffix.lower() in IMAGE_EXT:
            yield p


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="mdip", description="Adversarial poisoning, restoration and CBIR audit tool.")
    ap.add_argument("--json", action="store_true", help="print raw JSON results")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="create the database and ingest trusted reference images")
    p.add_argument("--seed-dir", nargs="*", default=[], help="folders/images to ingest as trusted clean references")

    p = sub.add_parser("ingest", help="add images: detect, compute descriptors, diagnose")
    p.add_argument("paths", nargs="+")
    p.add_argument("--trusted", action="store_true", help="mark as curated clean references (no diagnosis)")
    p.add_argument("--no-diagnose", action="store_true")

    p = sub.add_parser("diagnose", help="decide whether a record is poisoned")
    p.add_argument("id", type=int)

    p = sub.add_parser("depoison", help="run the restoration pipeline on a record")
    p.add_argument("id", type=int)
    p.add_argument("--pipeline", default="", help='e.g. "median:ksize=5" or "gaussian:ksize=5;sigma=1,jpeg:quality=75"')

    p = sub.add_parser("search", help="query by text label")
    p.add_argument("text")
    p.add_argument("--all", action="store_true", help="include unchecked/flagged/poisoned records")

    p = sub.add_parser("query", help="query by image (CBIR)")
    p.add_argument("id", type=int, nargs="?")
    p.add_argument("--image")
    p.add_argument("-k", type=int, default=8)

    p = sub.add_parser("poison", help="run the targeted attack on a clean record")
    p.add_argument("id", type=int)
    p.add_argument("--reference", type=int, help="record id of the reference image (target guide)")
    p.add_argument("--target", help="target label (used when no reference is given)")
    p.add_argument("--method", default="pgd", choices=["pgd", "fgsm", "noise"])
    p.add_argument("--eps", type=float, default=8, help="L-infinity bound in 1/255 units (default 8)")
    p.add_argument("--steps", type=int)
    p.add_argument("--seed", type=int, default=config.SEED)

    p = sub.add_parser("list", help="list records")
    p.add_argument("--status", choices=["unchecked", "clean", "flagged", "poisoned", "restored"])
    p.add_argument("--kind", choices=["original", "poisoned", "restored"])
    p.add_argument("--label")

    p = sub.add_parser("show", help="show a record with its logs")
    p.add_argument("id", type=int)

    p = sub.add_parser("lineage", help="show the family tree of a record")
    p.add_argument("id", type=int)

    p = sub.add_parser("export", help="copy a record's image file out of the store")
    p.add_argument("id", type=int)
    p.add_argument("out")

    p = sub.add_parser("serve", help="start the web interface")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)

    a = ap.parse_args(argv)

    if a.cmd == "serve":
        import uvicorn

        from .web.server import create_app

        print(f"MDIP web interface: http://{a.host}:{a.port}")
        uvicorn.run(create_app(), host=a.host, port=a.port, log_level="warning")
        return 0

    from .imaging import load_image, save_png
    from .service import MDIPService

    svc = MDIPService()
    out = lambda obj: print(json.dumps(obj, indent=2, default=str))  # noqa: E731

    if a.cmd in ("init", "ingest"):
        paths = a.seed_dir if a.cmd == "init" else a.paths
        trusted = a.cmd == "init" or a.trusted
        rows = []
        for path in _images(paths):
            r = svc.ingest(load_image(path), path.name, diagnose=not (trusted or getattr(a, "no_diagnose", False)),
                           trusted=trusted)
            rec = r["record"]
            rows.append({"id": r["id"], "name": path.name, "label": rec.get("top_label"),
                         "conf": f"{rec['top_confidence']:.2f}" if rec.get("top_confidence") else "",
                         "status": rec["status"] if not r["duplicate"] else "duplicate",
                         "verdict": r.get("diagnosis", {}).get("verdict", "")})
        if a.cmd == "init":
            print(f"database: {svc.db.path}")
        _table(rows, ["id", "name", "label", "conf", "status", "verdict"])

    elif a.cmd == "diagnose":
        r = svc.diagnose(a.id)
        if a.json:
            out(r)
        else:
            s = r["signals"]
            print(f"verdict: {r['verdict'].upper()}  ({r['signals_fired']}/3 signals, score {r['score']})")
            c = s["cbir_conflict"]
            print(f"  S1 CBIR cluster   : {'FIRED' if c['fired'] else 'quiet'}  cluster={c.get('cluster_label')}"
                  f" support={c.get('support')} nearest={c.get('nearest_similarity')} detected={c.get('detected_label')}")
            h = s["high_frequency"]
            print(f"  S2 HF energy      : {'FIRED' if h['fired'] else 'quiet'}  noise sigma={h['noise_sigma']}"
                  f" (threshold {h['threshold']})")
            t = s["instability"]
            probes = ", ".join(f"{p['filter']['op']}->{p['label']}" for p in t.get("probes", []))
            print(f"  S3 blur stability : {'FIRED' if t['fired'] else 'quiet'}  flips={t.get('flips')}  {probes}")
            print(f"rule: {r['rule']}")

    elif a.cmd == "depoison":
        r = svc.depoison(a.id, parse_pipeline(a.pipeline) if a.pipeline else None)
        if a.json:
            out(r)
        else:
            b, f = r["before"], r["after"]
            print(f"restored record: {r['id']}   pipeline: {r['pipeline']}")
            print(f"  before: {b['label'] if b else '-'} {b['confidence'] if b else ''}")
            print(f"  after : {f['label'] if f else '-'} {f['confidence'] if f else ''}")
            if r["original_label"]:
                print(f"  original label: {r['original_label']}  recovered: {r['recovered']}"
                      f"  SSIM vs original: {r['quality_vs_original']['ssim']}")

    elif a.cmd == "search":
        status = ("unchecked", "clean", "flagged", "poisoned", "restored") if a.all else ("clean", "restored")
        r = svc.query_by_text(a.text, status=status)
        if not r["known_label"]:
            print(f"note: '{r['label']}' is not a detector class")
        elif r["label"] != a.text.strip().lower():
            print(f"'{a.text}' interpreted as detector class '{r['label']}'")
        _table(r["results"], ["id", "name", "status", "top_label", "match_confidence"])

    elif a.cmd == "query":
        if a.image:
            rows = svc.query_by_image(load_image(a.image), k=a.k)
        elif a.id is not None:
            rows = svc.query_by_image(image_id=a.id, k=a.k)
        else:
            ap.error("give a record id or --image")
        _table(rows, ["id", "name", "status", "label", "score", "hsv_intersection", "cld_distance", "ehd_distance"])

    elif a.cmd == "poison":
        r = svc.poison(a.id, a.reference, a.target, a.method, a.eps / 255, a.steps, a.seed)
        if a.json:
            out(r)
        else:
            s, f = r["source"], r["after"]
            print(f"poisoned record: {r['id']}   success: {r['success']}")
            print(f"  original: {s['label']} {s['confidence']:.3f}")
            print(f"  after   : {f['label'] + ' ' + format(f['confidence'], '.3f') if f else 'no detection'}"
                  f"   target: {r['target_label']}")
            print(f"  eps={a.eps:g}/255  PSNR={r['quality']['psnr']} dB  SSIM={r['quality']['ssim']}"
                  f"  Linf={r['perturbation']['linf_255']}")

    elif a.cmd == "list":
        rows = svc.db.list_images(a.status, a.kind, a.label)
        for r in rows:
            r["conf"] = f"{r['top_confidence']:.2f}" if r["top_confidence"] else ""
        _table(rows, ["id", "kind", "status", "parent_id", "top_label", "conf", "name", "created_at"])

    elif a.cmd == "show":
        r = svc.record(a.id)
        if r is None:
            print("no such record")
            return 1
        out(r)

    elif a.cmd == "lineage":
        lin = svc.db.lineage(a.id)

        def show(n, depth=0):
            mark = " <" if n["id"] == a.id else ""
            print(f"{'    ' * depth}#{n['id']} {n['kind']:<8} {n['status']:<9} {n['top_label'] or '-':<14} {n['name'] or ''}{mark}")
            for c in n["children"]:
                show(c, depth + 1)

        if lin["tree"]:
            show(lin["tree"])

    elif a.cmd == "export":
        save_png(svc.db.load_pixels(a.id), a.out)
        print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
