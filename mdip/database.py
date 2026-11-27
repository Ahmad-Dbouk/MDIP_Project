"""SQLite database plus a file store.

Schema rationale
----------------
* ``images`` is the single table of media records. Original, poisoned and
  restored images are the same kind of entity (a picture with detections and
  descriptors), so they share one table; ``parent_id`` is a self-reference
  that keeps the lineage (poisoned -> original, restored -> poisoned).
  Pixels live in the file store as lossless PNG; the table keeps the relative
  path and a SHA-256 of the pixels, so a file can be checked for tampering.
* ``attacks`` is 1:1 with poisoned images and holds the attack metadata
  (type, target, epsilon, reference image used, seed, full parameters).
* ``detections`` is 1:N: an image has several boxes, and is re-detected in
  several contexts (ingest, after restoration, under diagnosis blurs).
* ``filter_logs`` is 1:N and ordered (``step_order``) so the exact pipeline
  that produced a restored image can be replayed.
* ``descriptors`` stores each CBIR vector as a float32 BLOB keyed by
  (image, descriptor name); new descriptors need no schema change.
* ``diagnoses`` keeps every decision with its signals, so a verdict can be
  audited later even if thresholds change.
Foreign keys are enforced and deleting an image cascades to its metadata.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .config import DB_PATH, STORE_DIR
from .imaging import load_image, pixel_hash, png_bytes

SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS images (
    id          INTEGER PRIMARY KEY,
    uid         TEXT NOT NULL UNIQUE,
    kind        TEXT NOT NULL CHECK (kind IN ('original', 'poisoned', 'restored')),
    parent_id   INTEGER REFERENCES images(id) ON DELETE SET NULL,
    status      TEXT NOT NULL CHECK (status IN ('unchecked', 'clean', 'flagged', 'poisoned', 'restored')),
    file_path   TEXT NOT NULL,
    sha256      TEXT NOT NULL,
    width       INTEGER NOT NULL,
    height      INTEGER NOT NULL,
    name        TEXT,
    top_label   TEXT,           -- label of the main object (see detector.main_object)
    top_confidence REAL,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_images_parent ON images(parent_id);
CREATE INDEX IF NOT EXISTS idx_images_status ON images(status);
CREATE INDEX IF NOT EXISTS idx_images_label ON images(top_label);

CREATE TABLE IF NOT EXISTS attacks (
    id                  INTEGER PRIMARY KEY,
    image_id            INTEGER NOT NULL UNIQUE REFERENCES images(id) ON DELETE CASCADE,
    source_image_id     INTEGER REFERENCES images(id) ON DELETE SET NULL,
    reference_image_id  INTEGER REFERENCES images(id) ON DELETE SET NULL,
    attack_type         TEXT NOT NULL,
    source_label        TEXT,
    target_label        TEXT NOT NULL,
    target_class_id     INTEGER NOT NULL,
    epsilon             REAL NOT NULL,
    epsilon_255         INTEGER NOT NULL,
    steps               INTEGER,
    seed                INTEGER,
    psnr                REAL,
    ssim                REAL,
    success             INTEGER NOT NULL,
    after_label         TEXT,
    after_confidence    REAL,
    params_json         TEXT NOT NULL,
    created_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS detections (
    id          INTEGER PRIMARY KEY,
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    context     TEXT NOT NULL,
    rank        INTEGER NOT NULL,
    class_id    INTEGER NOT NULL,
    label       TEXT NOT NULL,
    confidence  REAL NOT NULL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL,
    model       TEXT,
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_det_image ON detections(image_id, context);
CREATE INDEX IF NOT EXISTS idx_det_label ON detections(label);

CREATE TABLE IF NOT EXISTS filter_logs (
    id              INTEGER PRIMARY KEY,
    image_id        INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    input_image_id  INTEGER REFERENCES images(id) ON DELETE SET NULL,
    step_order      INTEGER NOT NULL,
    operation       TEXT NOT NULL,
    params_json     TEXT NOT NULL,
    duration_ms     REAL,
    created_at      TEXT NOT NULL,
    UNIQUE (image_id, step_order)
);

CREATE TABLE IF NOT EXISTS descriptors (
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    name        TEXT NOT NULL,
    dims        INTEGER NOT NULL,
    vector      BLOB NOT NULL,
    PRIMARY KEY (image_id, name)
);

CREATE TABLE IF NOT EXISTS diagnoses (
    id          INTEGER PRIMARY KEY,
    image_id    INTEGER NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    verdict     TEXT NOT NULL CHECK (verdict IN ('clean', 'poisoned')),
    score       REAL NOT NULL,
    signals_json TEXT NOT NULL,
    rule        TEXT NOT NULL,
    created_at  TEXT NOT NULL
);
"""


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Database:
    def __init__(self, path: str | Path = DB_PATH, store: str | Path = STORE_DIR):
        self.path, self.store = Path(path), Path(store)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.store.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)

    def close(self):
        self.conn.close()

    # ----------------------------------------------------------------- helpers
    def execute(self, sql, args=()):
        with self._lock:
            cur = self.conn.execute(sql, args)
            self.conn.commit()
            return cur

    def query(self, sql, args=()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, args).fetchall()]

    def one(self, sql, args=()) -> dict | None:
        rows = self.query(sql, args)
        return rows[0] if rows else None

    # ------------------------------------------------------------------ images
    def add_image(self, image: np.ndarray, kind: str, status: str, name: str | None = None,
                  parent_id: int | None = None) -> int:
        uid = uuid.uuid4().hex
        rel = Path(kind) / f"{uid}.png"
        dest = self.store / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(png_bytes(image))
        cur = self.execute(
            "INSERT INTO images (uid, kind, parent_id, status, file_path, sha256, width, height, name, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (uid, kind, parent_id, status, rel.as_posix(), pixel_hash(image), image.shape[1],
             image.shape[0], name, now()))
        return int(cur.lastrowid)

    def image(self, image_id: int) -> dict | None:
        return self.one("SELECT * FROM images WHERE id = ?", (image_id,))

    def load_pixels(self, image_id: int, verify: bool = True) -> np.ndarray:
        rec = self.image(image_id)
        if rec is None:
            raise KeyError(f"no image {image_id}")
        pixels = load_image(self.store / rec["file_path"])
        if verify and pixel_hash(pixels) != rec["sha256"]:
            raise ValueError(f"image {image_id}: file content does not match the stored hash")
        return pixels

    def file_of(self, image_id: int) -> Path:
        return self.store / self.image(image_id)["file_path"]

    def set_status(self, image_id: int, status: str):
        self.execute("UPDATE images SET status = ? WHERE id = ?", (status, image_id))

    def find_by_hash(self, sha: str) -> dict | None:
        return self.one("SELECT * FROM images WHERE sha256 = ? ORDER BY id LIMIT 1", (sha,))

    def delete_image(self, image_id: int):
        rec = self.image(image_id)
        if rec:
            self.execute("DELETE FROM images WHERE id = ?", (image_id,))
            try:
                (self.store / rec["file_path"]).unlink()
            except OSError:
                pass

    def list_images(self, status: str | None = None, kind: str | None = None, label: str | None = None,
                    limit: int = 500) -> list[dict]:
        sql, args = "SELECT * FROM images WHERE 1=1", []
        if status:
            sql += " AND status = ?"
            args.append(status)
        if kind:
            sql += " AND kind = ?"
            args.append(kind)
        if label:
            sql += " AND top_label = ?"
            args.append(label)
        sql += " ORDER BY id DESC LIMIT ?"
        args.append(limit)
        return self.query(sql, args)

    def counts(self) -> dict:
        rows = self.query("SELECT status, COUNT(*) AS n FROM images GROUP BY status")
        out = {r["status"]: r["n"] for r in rows}
        out["total"] = sum(out.values())
        return out

    def lineage(self, image_id: int) -> dict:
        """Ancestors up to the root, then the full descendant tree of the root."""
        chain, cur = [], self.image(image_id)
        while cur is not None:
            chain.append(cur)
            cur = self.image(cur["parent_id"]) if cur["parent_id"] else None
        root = chain[-1] if chain else None

        def tree(node):
            kids = self.query("SELECT * FROM images WHERE parent_id = ? ORDER BY id", (node["id"],))
            return {**node, "children": [tree(k) for k in kids]}

        return {"ancestors": list(reversed(chain)), "tree": tree(root) if root else None}

    # -------------------------------------------------------------- detections
    def add_detections(self, image_id: int, detections, context: str, model: str = ""):
        ts = now()
        with self._lock:
            self.conn.executemany(
                "INSERT INTO detections (image_id, context, rank, class_id, label, confidence, x1, y1, x2, y2, model, created_at)"
                " VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                [(image_id, context, i, d.class_id, d.label, d.confidence, *d.bbox, model, ts)
                 for i, d in enumerate(detections)])
            if context == "ingest":
                from .detector import main_object

                top = main_object(detections)
                self.conn.execute("UPDATE images SET top_label = ?, top_confidence = ? WHERE id = ?",
                                  (top.label if top else None, top.confidence if top else None, image_id))
            self.conn.commit()

    def detections(self, image_id: int, context: str = "ingest") -> list[dict]:
        return self.query("SELECT * FROM detections WHERE image_id = ? AND context = ? ORDER BY rank",
                          (image_id, context))

    def detection_contexts(self, image_id: int) -> list[str]:
        return [r["context"] for r in self.query(
            "SELECT DISTINCT context FROM detections WHERE image_id = ? ORDER BY id", (image_id,))]

    # ----------------------------------------------------------------- attacks
    def add_attack(self, image_id: int, a: dict):
        self.execute(
            "INSERT INTO attacks (image_id, source_image_id, reference_image_id, attack_type, source_label,"
            " target_label, target_class_id, epsilon, epsilon_255, steps, seed, psnr, ssim, success,"
            " after_label, after_confidence, params_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (image_id, a.get("source_image_id"), a.get("reference_image_id"), a["attack_type"],
             a.get("source_label"), a["target_label"], a["target_class_id"], a["epsilon"], a["epsilon_255"],
             a.get("steps"), a.get("seed"), a.get("psnr"), a.get("ssim"), int(bool(a["success"])),
             a.get("after_label"), a.get("after_confidence"), json.dumps(a.get("params", {})), now()))

    def attack(self, image_id: int) -> dict | None:
        r = self.one("SELECT * FROM attacks WHERE image_id = ?", (image_id,))
        if r:
            r["params"] = json.loads(r.pop("params_json"))
        return r

    # ------------------------------------------------------------- filter logs
    def add_filter_log(self, image_id: int, input_image_id: int, log: list[dict]):
        ts = now()
        with self._lock:
            self.conn.executemany(
                "INSERT INTO filter_logs (image_id, input_image_id, step_order, operation, params_json, duration_ms, created_at)"
                " VALUES (?,?,?,?,?,?,?)",
                [(image_id, input_image_id, s["order"], s["operation"], json.dumps(s["params"]),
                  s.get("duration_ms"), ts) for s in log])
            self.conn.commit()

    def filter_log(self, image_id: int) -> list[dict]:
        rows = self.query("SELECT * FROM filter_logs WHERE image_id = ? ORDER BY step_order", (image_id,))
        for r in rows:
            r["params"] = json.loads(r.pop("params_json"))
        return rows

    # ------------------------------------------------------------- descriptors
    def set_descriptors(self, image_id: int, vectors: dict[str, np.ndarray]):
        with self._lock:
            self.conn.executemany(
                "INSERT OR REPLACE INTO descriptors (image_id, name, dims, vector) VALUES (?,?,?,?)",
                [(image_id, k, int(v.size), np.asarray(v, np.float32).tobytes()) for k, v in vectors.items()])
            self.conn.commit()

    def descriptors(self, image_id: int) -> dict[str, np.ndarray]:
        rows = self.query("SELECT name, vector FROM descriptors WHERE image_id = ?", (image_id,))
        return {r["name"]: np.frombuffer(r["vector"], np.float32) for r in rows}

    def all_descriptors(self) -> dict[int, dict[str, np.ndarray]]:
        out: dict[int, dict] = {}
        for r in self.query("SELECT image_id, name, vector FROM descriptors"):
            out.setdefault(r["image_id"], {})[r["name"]] = np.frombuffer(r["vector"], np.float32)
        return out

    # --------------------------------------------------------------- diagnoses
    def add_diagnosis(self, image_id: int, verdict: str, score: float, signals: dict, rule: str):
        self.execute("INSERT INTO diagnoses (image_id, verdict, score, signals_json, rule, created_at)"
                     " VALUES (?,?,?,?,?,?)", (image_id, verdict, score, json.dumps(signals), rule, now()))

    def diagnoses(self, image_id: int) -> list[dict]:
        rows = self.query("SELECT * FROM diagnoses WHERE image_id = ? ORDER BY id DESC", (image_id,))
        for r in rows:
            r["signals"] = json.loads(r.pop("signals_json"))
        return rows
