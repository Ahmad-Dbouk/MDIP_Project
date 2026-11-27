"""Unit tests for the mdip package (no detector needed)."""

import numpy as np
import pytest

from mdip import descriptors as D
from mdip.cli import parse_pipeline
from mdip.database import Database
from mdip.diagnosis import noise_sigma
from mdip.imaging import (amplified_difference, attack_geometry, load_image, pixel_hash, png_bytes,
                          to_attack_size)
from mdip.metrics import perturbation_stats, psnr, quality
from mdip.restoration import OPS, contour_reconstruction, describe, resolve_step, run_pipeline


@pytest.fixture
def img():
    rng = np.random.default_rng(0)
    base = np.zeros((120, 160, 3), np.uint8)
    base[20:100, 40:120] = (200, 40, 40)
    base[:, :, 2] += np.linspace(0, 60, 160, dtype=np.uint8)[None, :]
    return np.clip(base.astype(int) + rng.integers(-3, 4, base.shape), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ imaging
def test_png_round_trip_is_lossless(img):
    assert np.array_equal(load_image(png_bytes(img)), img)


def test_attack_geometry_multiple_of_32():
    for h, w in [(480, 640), (427, 640), (1080, 1920), (640, 427), (100, 100)]:
        gh, gw = attack_geometry(h, w)
        assert gh % 32 == 0 and gw % 32 == 0 and max(gh, gw) == 640


def test_to_attack_size_idempotent(img):
    a = to_attack_size(img)
    assert np.array_equal(to_attack_size(a), a)


def test_pixel_hash_depends_on_pixels(img):
    other = img.copy()
    other[0, 0, 0] ^= 1
    assert pixel_hash(img) != pixel_hash(other) and pixel_hash(img) == pixel_hash(img.copy())


def test_difference_map_amplifies(img):
    other = img.copy()
    other[5, 5] = np.clip(other[5, 5].astype(int) + 3, 0, 255)
    d = amplified_difference(img, other, 10)
    assert d[5, 5].max() == 30 and d.sum() == d[5, 5].sum()


# ------------------------------------------------------------------ metrics
def test_metrics_identical(img):
    assert psnr(img, img) == float("inf")
    assert quality(img, img) == {"psnr": None, "ssim": 1.0}


def test_perturbation_stats(img):
    p = np.clip(img.astype(int) + 4, 0, 255).astype(np.uint8)
    s = perturbation_stats(img, p)
    assert s["linf_255"] == 4 and s["dtype"] == "uint8" and 0 <= s["min"] <= s["max"] <= 255


# -------------------------------------------------------------- restoration
def test_every_op_keeps_shape_and_dtype(img):
    for op in OPS:
        out, log = run_pipeline(img, [{"op": op}])
        assert out.shape == img.shape and out.dtype == np.uint8, op
        assert log[0]["operation"] == op and log[0]["order"] == 1


def test_pipeline_log_is_ordered_and_input_untouched(img):
    copy = img.copy()
    steps = [{"op": "median", "ksize": 3}, {"op": "gaussian", "ksize": 5, "sigma": 1.5}, {"op": "jpeg", "quality": 80}]
    _, log = run_pipeline(img, steps)
    assert [s["operation"] for s in log] == ["median", "gaussian", "jpeg"]
    assert [s["order"] for s in log] == [1, 2, 3]
    assert log[1]["params"] == {"ksize": 5, "sigma": 1.5}
    assert np.array_equal(img, copy)


@pytest.mark.parametrize("step", [{"op": "median", "ksize": 4}, {"op": "gaussian", "sigma": 0},
                                  {"op": "nope"}, {"op": "median", "radius": 3}, {"op": "jpeg", "quality": 101}])
def test_invalid_steps_rejected(img, step):
    with pytest.raises(ValueError):
        run_pipeline(img, [step])


def test_median_removes_impulse_noise(img):
    noisy = img.copy()
    noisy[::7, ::5] = 255
    out, _ = run_pipeline(noisy, [{"op": "median", "ksize": 3}])
    assert np.abs(out.astype(int) - img.astype(int)).mean() < np.abs(noisy.astype(int) - img.astype(int)).mean()


def test_contour_reconstruction_finds_the_square(img):
    res = contour_reconstruction(img, bbox=(30, 10, 130, 110))
    sil = res["silhouette"][..., 0] > 0
    inside = sil[30:90, 50:110].mean()
    assert inside > 0.8 and sil[:5, :30].mean() == 0
    assert [s["operation"] for s in res["log"]][:3] == ["median", "sobel", "laplacian"]


def test_describe():
    assert describe([{"op": "median", "ksize": 5}]) == "median(ksize=5)"
    assert resolve_step({"op": "gaussian"}) == {"op": "gaussian", "ksize": 5, "sigma": 1.0}


# -------------------------------------------------------------- descriptors
def test_descriptor_dims(img):
    d = D.compute_all(img)
    assert {k: v.size for k, v in d.items()} == D.DIMS
    assert abs(d["hsv"].sum() - 1) < 1e-5


def test_similarity_bounds(img):
    d = D.compute_all(img)
    other = D.compute_all(255 - img)
    self_sim = D.similarity(d, d)["score"]
    assert abs(self_sim - 1) < 1e-4
    assert 0 <= D.similarity(d, other)["score"] < self_sim
    assert D.histogram_intersection(d["hsv"], d["hsv"]) == pytest.approx(1, abs=1e-5)
    assert D.chi_square(d["hsv"], d["hsv"]) == 0


def test_small_perturbation_keeps_descriptor(img):
    rng = np.random.default_rng(1)
    p = np.clip(img.astype(int) + rng.integers(-8, 9, img.shape), 0, 255).astype(np.uint8)
    assert D.similarity(D.compute_all(img), D.compute_all(p))["score"] > 0.75


# ---------------------------------------------------------------- diagnosis
def test_noise_sigma_grows_with_noise(img):
    rng = np.random.default_rng(2)
    smooth = np.full((128, 128, 3), 120, np.uint8)
    noisy = np.clip(smooth.astype(int) + rng.choice([-8, 8], smooth.shape), 0, 255).astype(np.uint8)
    assert noise_sigma(noisy) > noise_sigma(smooth) + 3


# ----------------------------------------------------------------- database
def test_database_lineage_and_logs(tmp_path, img):
    db = Database(tmp_path / "t.sqlite", tmp_path / "store")
    a = db.add_image(img, "original", "clean", "a.png")
    b = db.add_image(img[:, ::-1].copy(), "poisoned", "poisoned", "b", parent_id=a)
    c = db.add_image(img[::-1].copy(), "restored", "restored", "c", parent_id=b)
    db.add_filter_log(c, b, [{"order": 1, "operation": "median", "params": {"ksize": 5}, "duration_ms": 1.0},
                             {"order": 2, "operation": "jpeg", "params": {"quality": 75}}])
    db.add_attack(b, {"attack_type": "pgd", "target_label": "truck", "target_class_id": 7, "epsilon": 8 / 255,
                      "epsilon_255": 8, "success": True, "source_image_id": a, "params": {"steps": 10}})
    lin = db.lineage(c)
    assert [n["id"] for n in lin["ancestors"]] == [a, b, c]
    assert lin["tree"]["children"][0]["children"][0]["id"] == c
    assert [s["operation"] for s in db.filter_log(c)] == ["median", "jpeg"]
    assert db.attack(b)["params"] == {"steps": 10}
    assert np.array_equal(db.load_pixels(b), img[:, ::-1])
    assert db.counts() == {"clean": 1, "poisoned": 1, "restored": 1, "total": 3}
    db.set_descriptors(a, D.compute_all(img))
    assert set(db.descriptors(a)) == {"hsv", "cld", "ehd", "dcd"}
    db.delete_image(b)
    assert db.attack(b) is None and db.image(c)["parent_id"] is None


def test_database_detects_tampering(tmp_path, img):
    db = Database(tmp_path / "t.sqlite", tmp_path / "store")
    a = db.add_image(img, "original", "clean")
    db.file_of(a).write_bytes(png_bytes(255 - img))
    with pytest.raises(ValueError):
        db.load_pixels(a)


def test_status_constraint(tmp_path, img):
    db = Database(tmp_path / "t.sqlite", tmp_path / "store")
    with pytest.raises(Exception):
        db.add_image(img, "original", "weird")


# ---------------------------------------------------------------------- cli
def test_parse_pipeline():
    assert parse_pipeline("median:ksize=5,gaussian:ksize=3;sigma=1.5,jpeg") == [
        {"op": "median", "ksize": 5}, {"op": "gaussian", "ksize": 3, "sigma": 1.5}, {"op": "jpeg"}]
