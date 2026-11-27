"""End-to-end tests with the real YOLOv8 weights: attack, restoration, the
service workflow and the HTTP API."""

from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "yolov8n.pt").is_file(), reason="needs yolov8n.pt")


@pytest.fixture(scope="module")
def det():
    from mdip.detector import Detector

    return Detector()


@pytest.fixture(scope="module")
def car():
    from mdip.imaging import load_image

    return load_image(ROOT / "data" / "clean" / "car.jpg")


@pytest.fixture(scope="module")
def svc(tmp_path_factory, det):
    from mdip.database import Database
    from mdip.service import MDIPService

    d = tmp_path_factory.mktemp("db")
    return MDIPService(Database(d / "t.sqlite", d / "store"), det)


def test_clean_detection_is_car(det, car):
    from mdip.imaging import to_attack_size

    dets = det.detect(to_attack_size(car))
    assert dets and dets[0].label == "car" and dets[0].confidence > 0.5


def test_pgd_attack_is_bounded_and_validated(det, car):
    from mdip.attacks import targeted_attack, validate
    from mdip.imaging import load_image, png_bytes

    res = targeted_attack(det, car, "truck", method="pgd", epsilon=8 / 255, steps=20)
    d = res.poisoned.astype(int) - res.clean.astype(int)
    assert res.poisoned.dtype == np.uint8 and np.abs(d).max() <= 8
    assert res.success and res.after.label == "truck"
    # validation is reproduced on the decoded PNG (what the user downloads)
    again = load_image(png_bytes(res.poisoned))
    ok, claim = validate(det.detect(again), res.source.bbox, res.target_class_id)
    assert ok and claim.label == "truck"


def test_attack_is_reproducible(det, car):
    from mdip.attacks import targeted_attack

    a = targeted_attack(det, car, "truck", method="pgd", epsilon=4 / 255, steps=10, seed=3, early_stop=False)
    b = targeted_attack(det, car, "truck", method="pgd", epsilon=4 / 255, steps=10, seed=3, early_stop=False)
    assert np.array_equal(a.poisoned, b.poisoned)


def test_fgsm_and_noise_respect_bound(det, car):
    from mdip.attacks import targeted_attack

    for method, steps in (("fgsm", None), ("noise", 20)):
        res = targeted_attack(det, car, "truck", method=method, epsilon=4 / 255, steps=steps)
        assert np.abs(res.poisoned.astype(int) - res.clean.astype(int)).max() <= 4
        assert res.params["epsilon_255"] == 4


def test_attack_rejects_bad_input(det, car):
    from mdip.attacks import targeted_attack

    with pytest.raises(ValueError):
        targeted_attack(det, car, "not a class")
    with pytest.raises(ValueError):
        targeted_attack(det, car, "car")
    with pytest.raises(ValueError):
        targeted_attack(det, car, "truck", epsilon=0)


def test_service_workflow(svc, car):
    # Step 1 ingest: a trusted reference truck image and the car image
    from mdip.imaging import load_image

    bus = load_image(ROOT / "data" / "clean" / "coco" / "000000000471.jpg")
    ref = svc.ingest(bus, "bus.jpg", trusted=True)
    assert ref["record"]["status"] == "clean"
    r = svc.ingest(car, "car.jpg")
    car_id = r["id"]
    assert r["diagnosis"]["verdict"] == "clean"
    assert svc.db.image(car_id)["status"] == "clean"
    assert svc.ingest(car, "again.jpg")["duplicate"]

    # Step 3.b: text search returns the reference, attack it with that reference
    found = svc.query_by_text("bus")
    assert ref["id"] in [x["id"] for x in found["results"]]
    assert svc.query_by_text("lorry")["label"] == "truck"
    p = svc.poison(car_id, reference_id=ref["id"], method="pgd", epsilon=8 / 255, steps=40)
    assert p["target_label"] == "bus"
    rec = svc.record(p["id"])
    assert rec["kind"] == "poisoned" and rec["parent_id"] == car_id
    assert rec["attack"]["reference_image_id"] == ref["id"] and rec["attack"]["epsilon_255"] == 8

    if p["success"]:
        # Step 2: the poisoned image is diagnosed as poisoned (parent in the DB)
        d = svc.diagnose(p["id"])
        assert d["signals"]["cbir_conflict"]["fired"]
        assert d["verdict"] == "poisoned"

    # Step 3.a: de-poison; restored image is linked and logged
    out = svc.depoison(p["id"])
    restored = svc.record(out["id"])
    assert restored["parent_id"] == p["id"] and restored["status"] == "restored"
    from mdip.config import DEFAULT_RESTORATION
    assert [s["operation"] for s in restored["filter_log"]] == [s["op"] for s in DEFAULT_RESTORATION]
    assert out["original_label"] == "car"

    # Step 4: browse and audit
    assert {x["id"] for x in svc.db.list_images(status="poisoned")} == {p["id"]}
    lin = svc.db.lineage(out["id"])
    assert [n["id"] for n in lin["ancestors"]] == [car_id, p["id"], out["id"]]
    sim = svc.query_by_image(image_id=car_id, k=3)
    assert sim[0]["id"] in (p["id"], out["id"])  # its own descendants look most alike


def test_http_api(svc, car):
    from fastapi.testclient import TestClient

    from mdip.imaging import png_bytes
    from mdip.web.server import create_app

    c = TestClient(create_app(svc))
    assert c.get("/").status_code == 200
    s = c.get("/api/summary").json()
    assert "car" in s["labels"] and s["default_restoration"]
    small = car[::2, ::2].copy()
    res = c.post("/api/ingest", files=[("files", ("small.png", png_bytes(small), "image/png"))],
                 data={"trusted": "false"}).json()
    rid = res[0]["id"]
    assert res[0]["diagnosis"]["verdict"] in ("clean", "poisoned")
    assert c.get(f"/api/images/{rid}").json()["id"] == rid
    for path in ("file", "thumb", "annotated", "contours", "lineage", "similar"):
        assert c.get(f"/api/images/{rid}/{path}").status_code == 200, path
    assert c.get(f"/api/images/{rid}/difference").status_code == 400
    assert c.get("/api/search", params={"q": "car"}).status_code == 200
    bad = c.post("/api/ingest", files=[("files", ("x.png", b"not an image", "image/png"))]).json()
    assert "error" in bad[0]
    assert c.get("/api/images/99999").status_code == 404
    assert c.post(f"/api/images/{rid}/poison", json={"target": "truck", "eps": 100}).status_code == 400
    q = c.post("/api/query", files={"file": ("q.png", png_bytes(car), "image/png")}).json()
    assert q and "score" in q[0]


def test_attack_creates_no_saturation(det, car):
    from mdip.attacks import targeted_attack
    from mdip.metrics import perturbation_stats

    for method in ("pgd", "fgsm"):
        res = targeted_attack(det, car, "truck", method=method, epsilon=16 / 255, steps=10)
        s = perturbation_stats(res.clean, res.poisoned)
        assert s["saturated_added"] == 0 and s["linf_255"] <= 16
