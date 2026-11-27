"""The tool workflow shared by the CLI and the web interface.

    ingest -> diagnose -> (poisoned)  de-poison  -> restored record
                       -> (clean)     search reference by text -> poison -> poisoned record
    browse / audit / query by image or text at any time
"""

from __future__ import annotations

import threading

import numpy as np

from . import config
from . import descriptors as D
from .attacks import targeted_attack
from .database import Database
from .detector import Detection, Detector, main_object, object_at, resolve_label
from .diagnosis import diagnose as run_diagnosis
from .imaging import check_rgb, pixel_hash, to_attack_size
from .metrics import perturbation_stats, quality
from .restoration import describe, run_pipeline

TRUSTED = ("clean", "restored")


class MDIPService:
    def __init__(self, db: Database | None = None, detector: Detector | None = None):
        self.db = db or Database()
        self._det = detector
        self._det_lock = threading.Lock()

    @property
    def det(self) -> Detector:
        with self._det_lock:
            if self._det is None:
                self._det = Detector()
            return self._det

    # ------------------------------------------------------------------ ingest
    def _store(self, image, kind, status, name=None, parent_id=None, context="ingest"):
        image_id = self.db.add_image(image, kind, status, name, parent_id)
        dets = self.det.detect(image)
        self.db.add_detections(image_id, dets, "ingest", self.det.model_name)
        self.db.set_descriptors(image_id, D.compute_all(image))
        return image_id, dets

    def ingest(self, image: np.ndarray, name: str | None = None, diagnose: bool = True,
               trusted: bool = False) -> dict:
        """Add an image. ``trusted=True`` marks a curated reference image as clean
        without running the diagnosis (used to seed the collection)."""
        check_rgb(image)
        existing = self.db.find_by_hash(pixel_hash(image))
        if existing:
            return {"id": existing["id"], "duplicate": True, "record": existing}
        status = "clean" if trusted else "unchecked"
        image_id, dets = self._store(image, "original", status, name)
        out = {"id": image_id, "duplicate": False, "detections": [d.as_dict() for d in dets]}
        if diagnose and not trusted:
            out["diagnosis"] = self.diagnose(image_id)
        out["record"] = self.db.image(image_id)
        return out

    # ---------------------------------------------------------------- retrieval
    def _detections(self, image_id, context="ingest") -> list[Detection]:
        return [Detection(r["class_id"], r["label"], r["confidence"], (r["x1"], r["y1"], r["x2"], r["y2"]))
                for r in self.db.detections(image_id, context)]

    def similar(self, desc: dict, k: int = 10, exclude: set[int] = frozenset(),
                statuses: tuple[str, ...] | None = None) -> list[dict]:
        records = {r["id"]: r for r in self.db.query("SELECT id, status, kind, top_label, name, parent_id FROM images")}
        scored = []
        for image_id, other in self.db.all_descriptors().items():
            rec = records.get(image_id)
            if rec is None or image_id in exclude or (statuses and rec["status"] not in statuses):
                continue
            sim = D.similarity(desc, other)
            scored.append({"id": image_id, "label": rec["top_label"], "status": rec["status"],
                           "kind": rec["kind"], "name": rec["name"], **sim})
        scored.sort(key=lambda r: r["score"], reverse=True)
        return scored[:k]

    def query_by_image(self, image: np.ndarray | None = None, image_id: int | None = None, k: int = 8) -> list[dict]:
        if image_id is not None:
            desc = self.db.descriptors(image_id)
            exclude = {image_id}
        else:
            desc, exclude = D.compute_all(image), set()
        return self.similar(desc, k, exclude)

    def query_by_text(self, text: str, min_confidence: float = 0.4, status: tuple[str, ...] = TRUSTED,
                      limit: int = 24) -> dict:
        """Images whose detections contain the label (any rank). Default: trusted
        records only, because a reference for an attack must really show the object."""
        label = resolve_label(text)
        marks = ",".join("?" * len(status))
        rows = self.db.query(
            f"SELECT i.*, MAX(d.confidence) AS match_confidence FROM images i JOIN detections d ON d.image_id = i.id"
            f" WHERE d.context = 'ingest' AND d.label = ? AND d.confidence >= ? AND i.status IN ({marks})"
            f" GROUP BY i.id ORDER BY match_confidence DESC LIMIT ?",
            (label, min_confidence, *status, limit))
        known = label in set(self.det.names.values())
        return {"query": text, "label": label, "known_label": known, "results": rows}

    # ---------------------------------------------------------------- diagnose
    def lineage_ids(self, image_id: int) -> set[int]:
        lin = self.db.lineage(image_id)
        ids = set()

        def walk(n):
            ids.add(n["id"])
            for c in n["children"]:
                walk(c)

        if lin["tree"]:
            walk(lin["tree"])
        return ids

    def diagnose(self, image_id: int, exclude_family: bool = False) -> dict:
        """Run the three-signal diagnosis and update the record's status.
        ``exclude_family`` hides the image's own parent/children from the CBIR
        neighbours (used in the evaluation to avoid an unfair advantage)."""
        rec = self.db.image(image_id)
        image = self.db.load_pixels(image_id)
        dets = self._detections(image_id)
        desc = self.db.descriptors(image_id)
        exclude = self.lineage_ids(image_id) if exclude_family else {image_id}
        neighbours = self.similar(desc, k=10, exclude=exclude, statuses=TRUSTED)
        result = run_diagnosis(self.det, image, dets, desc, neighbours)
        self.db.add_diagnosis(image_id, result["verdict"], result["score"], result["signals"], result["rule"])
        if rec["kind"] == "original":
            self.db.set_status(image_id, "flagged" if result["verdict"] == "poisoned" else "clean")
        return result

    # ----------------------------------------------------------------- poison
    def poison(self, image_id: int, reference_id: int | None = None, target: str | None = None,
               method: str = "pgd", epsilon: float = config.DEFAULT_EPSILON, steps: int | None = None,
               seed: int = config.SEED, feature_weight: float = 1.0) -> dict:
        """Attack ``image_id``. The target label comes from the reference image's
        main detection (the user chose that image after a text search), or
        from ``target`` when no reference is given."""
        image = self.db.load_pixels(image_id)
        reference = None
        if reference_id is not None:
            reference = self.db.load_pixels(reference_id)
            ref_main = main_object(self._detections(reference_id))
            wanted = resolve_label(target) if target else None
            ref_labels = [d.label for d in self._detections(reference_id)]
            if wanted and wanted in ref_labels:
                target_label = wanted
            elif ref_main is not None:
                target_label = ref_main.label
            else:
                raise ValueError("the reference image has no detection to use as target")
        elif target:
            target_label = resolve_label(target)
        else:
            raise ValueError("give a reference image or a target label")
        if self.det.class_id(target_label) is None:
            raise ValueError(f"the detector has no class {target_label!r}")

        res = targeted_attack(self.det, image, target_label, method=method, epsilon=epsilon, steps=steps,
                              seed=seed, reference=reference, feature_weight=feature_weight)
        q = quality(res.clean, res.poisoned)
        stats = perturbation_stats(res.clean, res.poisoned)
        new_id = self.db.add_image(res.poisoned, "poisoned", "poisoned",
                                   f"{method}-{target_label}-eps{res.params['epsilon_255']}", image_id)
        self.db.add_detections(new_id, res.detections, "ingest", self.det.model_name)
        self.db.set_descriptors(new_id, D.compute_all(res.poisoned))
        params = {**res.params, "history": res.history, "perturbation": stats,
                  "source_box": [round(v, 2) for v in res.source.bbox], "attack_size": list(res.clean.shape[:2]),
                  "seconds": round(res.seconds, 2)}
        self.db.add_attack(new_id, {
            "source_image_id": image_id, "reference_image_id": reference_id, "attack_type": method,
            "source_label": res.source.label, "target_label": target_label,
            "target_class_id": res.target_class_id, "epsilon": res.params["epsilon"],
            "epsilon_255": res.params["epsilon_255"], "steps": res.params.get("steps"), "seed": seed,
            "psnr": q["psnr"], "ssim": q["ssim"], "success": res.success,
            "after_label": res.after.label if res.after else None,
            "after_confidence": res.after.confidence if res.after else None, "params": params})
        return {"id": new_id, "success": res.success, "source": res.source.as_dict(),
                "after": res.after.as_dict() if res.after else None, "target_label": target_label,
                "quality": q, "perturbation": stats, "params": {k: v for k, v in params.items() if k != "history"},
                "history": res.history}

    # -------------------------------------------------------------- de-poison
    def depoison(self, image_id: int, steps: list[dict] | None = None) -> dict:
        steps = steps or config.DEFAULT_RESTORATION
        image = self.db.load_pixels(image_id)
        before = self._detections(image_id)
        main = main_object(before)
        restored, log = run_pipeline(image, steps)
        new_id = self.db.add_image(restored, "restored", "restored", f"restored: {describe(steps)}", image_id)
        after = self.det.detect(restored)
        self.db.add_detections(new_id, after, "ingest", self.det.model_name)
        self.db.set_descriptors(new_id, D.compute_all(restored))
        self.db.add_filter_log(new_id, image_id, log)
        claim_after = object_at(after, main.bbox) if main else None

        # When the original is in the database, judge recovery against it.
        root = self.db.lineage(image_id)["ancestors"][0]
        truth, ref_quality = None, None
        if root["id"] != image_id and root["kind"] == "original":
            clean = to_attack_size(self.db.load_pixels(root["id"]))
            if clean.shape == restored.shape:
                ref_quality = quality(clean, restored)
                clean_claim = object_at(self.det.detect(clean), main.bbox) if main else None
                truth = clean_claim.label if clean_claim else root["top_label"]
        recovered = bool(truth and claim_after and claim_after.label == truth)
        return {"id": new_id, "pipeline": describe(steps), "log": log,
                "before": main.as_dict() if main else None,
                "after": claim_after.as_dict() if claim_after else None,
                "after_detections": [d.as_dict() for d in after],
                "original_label": truth, "recovered": recovered if truth else None,
                "quality_vs_original": ref_quality}

    # ------------------------------------------------------------------ browse
    def record(self, image_id: int) -> dict | None:
        rec = self.db.image(image_id)
        if rec is None:
            return None
        desc = self.db.descriptors(image_id)
        dcd = desc.get("dcd")
        rec["detections"] = self.db.detections(image_id)
        rec["attack"] = self.db.attack(image_id)
        rec["filter_log"] = self.db.filter_log(image_id)
        rec["diagnoses"] = self.db.diagnoses(image_id)
        rec["children"] = self.db.query("SELECT id, kind, status, name, top_label FROM images WHERE parent_id = ?",
                                        (image_id,))
        rec["descriptor_dims"] = {k: int(v.size) for k, v in desc.items()}
        if dcd is not None:
            rec["dominant_colors"] = [{"rgb": [int(round(float(c))) for c in dcd[i:i + 3]],
                                       "share": round(float(dcd[i + 3]), 3)} for i in range(0, dcd.size, 4)]
        return rec
