"""HTTP API and static front end (python -m mdip serve)."""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from .. import config
from ..detector import Detection, draw_detections, main_object
from ..imaging import amplified_difference, load_image, png_bytes, thumbnail, to_attack_size
from ..restoration import DENOISERS, OPS, contour_reconstruction, describe
from ..service import MDIPService

STATIC = Path(__file__).parent / "static"


class PoisonRequest(BaseModel):
    reference_id: int | None = None
    target: str | None = None
    method: str = "pgd"
    eps: float = 8
    steps: int | None = None
    seed: int = config.SEED


class DepoisonRequest(BaseModel):
    pipeline: list[dict] | None = None


def _png(image: np.ndarray) -> Response:
    return Response(png_bytes(image), media_type="image/png", headers={"Cache-Control": "max-age=3600"})


def create_app(service: MDIPService | None = None) -> FastAPI:
    svc = service or MDIPService()
    app = FastAPI(title="MDIP", docs_url="/api/docs", redoc_url=None)
    work_lock = threading.Lock()  # one heavy job at a time on a laptop CPU

    def need(image_id: int) -> dict:
        rec = svc.db.image(image_id)
        if rec is None:
            raise HTTPException(404, f"no record {image_id}")
        return rec

    def guarded(fn, *args, **kwargs):
        try:
            with work_lock:
                return fn(*args, **kwargs)
        except (ValueError, KeyError) as exc:
            raise HTTPException(400, str(exc)) from exc

    # ------------------------------------------------------------- metadata
    @app.get("/api/summary")
    def summary():
        return {"counts": svc.db.counts(), "model": svc.det.model_name, "device": svc.det.device,
                "detection_confidence": config.DETECTION_CONFIDENCE,
                "success_confidence": config.SUCCESS_CONFIDENCE,
                "default_restoration": config.DEFAULT_RESTORATION,
                "default_restoration_text": describe(config.DEFAULT_RESTORATION),
                "labels": sorted(set(svc.det.names.values())),
                "synonyms": config.LABEL_SYNONYMS,
                "operations": {k: {"defaults": v[1], "output": v[2], "denoiser": k in DENOISERS}
                               for k, v in OPS.items()}}

    # -------------------------------------------------------------- records
    @app.get("/api/images")
    def list_images(status: str | None = None, kind: str | None = None, label: str | None = None):
        return svc.db.list_images(status or None, kind or None, label or None)

    @app.get("/api/images/{image_id}")
    def record(image_id: int):
        need(image_id)
        return svc.record(image_id)

    @app.delete("/api/images/{image_id}")
    def delete(image_id: int):
        need(image_id)
        svc.db.delete_image(image_id)
        return {"deleted": image_id}

    @app.get("/api/images/{image_id}/file")
    def file(image_id: int, download: bool = False):
        rec = need(image_id)
        headers = {"Content-Disposition": f'attachment; filename="mdip_{image_id}_{rec["kind"]}.png"'} if download else {}
        return FileResponse(svc.db.file_of(image_id), media_type="image/png", headers=headers)

    @app.get("/api/images/{image_id}/thumb")
    def thumb(image_id: int):
        need(image_id)
        return _png(thumbnail(svc.db.load_pixels(image_id, verify=False), 280))

    @app.get("/api/images/{image_id}/annotated")
    def annotated(image_id: int):
        need(image_id)
        img = svc.db.load_pixels(image_id, verify=False)
        dets = [Detection(r["class_id"], r["label"], r["confidence"], (r["x1"], r["y1"], r["x2"], r["y2"]))
                for r in svc.db.detections(image_id)]
        return _png(draw_detections(img, dets))

    @app.get("/api/images/{image_id}/difference")
    def difference(image_id: int, k: float = 10):
        rec = need(image_id)
        if not rec["parent_id"]:
            raise HTTPException(400, "this record has no parent to compare with")
        img = svc.db.load_pixels(image_id, verify=False)
        parent = svc.db.load_pixels(rec["parent_id"], verify=False)
        if parent.shape != img.shape:
            parent = to_attack_size(parent)
        if parent.shape != img.shape:
            raise HTTPException(400, "parent and record have different sizes")
        return _png(amplified_difference(parent, img, float(k)))

    @app.get("/api/images/{image_id}/contours")
    def contours(image_id: int, stage: str = "overlay"):
        need(image_id)
        img = svc.db.load_pixels(image_id, verify=False)
        main = main_object([Detection(r["class_id"], r["label"], r["confidence"], (r["x1"], r["y1"], r["x2"], r["y2"]))
                            for r in svc.db.detections(image_id)])
        res = contour_reconstruction(img, main.bbox if main else None)
        if stage not in res or not isinstance(res[stage], np.ndarray):
            raise HTTPException(400, "unknown stage")
        return _png(res[stage])

    @app.get("/api/images/{image_id}/lineage")
    def lineage(image_id: int):
        need(image_id)
        return svc.db.lineage(image_id)

    @app.get("/api/images/{image_id}/similar")
    def similar(image_id: int, k: int = 8):
        need(image_id)
        return svc.query_by_image(image_id=image_id, k=k)

    # -------------------------------------------------------------- workflow
    @app.post("/api/ingest")
    async def ingest(files: list[UploadFile] = File(...), trusted: bool = Form(False)):
        results = []
        for f in files:
            data = await f.read()
            try:
                image = load_image(data)
            except ValueError as exc:
                results.append({"name": f.filename, "error": str(exc)})
                continue
            r = guarded(svc.ingest, image, f.filename, True, trusted)
            results.append({"name": f.filename, "id": r["id"], "duplicate": r["duplicate"],
                            "record": r["record"], "diagnosis": r.get("diagnosis")})
        return results

    @app.post("/api/images/{image_id}/diagnose")
    def diagnose(image_id: int):
        need(image_id)
        return guarded(svc.diagnose, image_id)

    @app.post("/api/images/{image_id}/depoison")
    def depoison(image_id: int, req: DepoisonRequest):
        need(image_id)
        return guarded(svc.depoison, image_id, req.pipeline or None)

    @app.post("/api/images/{image_id}/poison")
    def poison(image_id: int, req: PoisonRequest):
        need(image_id)
        if req.method not in ("pgd", "fgsm", "noise"):
            raise HTTPException(400, "method must be pgd, fgsm or noise")
        if not 1 <= req.eps <= 32:
            raise HTTPException(400, "eps must be between 1 and 32 (in 1/255 units)")
        return guarded(svc.poison, image_id, req.reference_id, req.target, req.method, req.eps / 255,
                       req.steps, req.seed)

    @app.get("/api/search")
    def search(q: str, include_untrusted: bool = False, min_confidence: float = 0.4):
        status = ("unchecked", "clean", "flagged", "poisoned", "restored") if include_untrusted else ("clean", "restored")
        return svc.query_by_text(q, min_confidence=min_confidence, status=status)

    @app.post("/api/query")
    async def query(file: UploadFile = File(...), k: int = Form(8)):
        try:
            image = load_image(await file.read())
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        return svc.query_by_image(image=image, k=k)

    @app.exception_handler(Exception)
    async def unexpected(_req, exc):  # keep the UI informative on unexpected errors
        return JSONResponse({"detail": f"{type(exc).__name__}: {exc}"}, status_code=500)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
