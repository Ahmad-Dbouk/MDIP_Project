"""Real Java bridge, recovery evaluation and separate Streamlit view checks."""

import hashlib
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import FileUploader

from src.java_restoration import process_image
from src.restoration_ui import SWEEP_PIPELINES, matching_object, recovery_assessment, verify_clean_reference, _png
from src.utils import load_image


ROOT = Path(__file__).resolve().parents[1]


def detection(class_id=2, confidence=.9, bbox=(2, 2, 6, 6)):
    return {"class_id": class_id, "label": {2: "car", 7: "truck"}[class_id],
            "confidence": confidence, "bbox": list(bbox)}


class RecoveryTests(unittest.TestCase):
    def assess(self, poisoned, filtered, clean=None, confidence=.25):
        return recovery_assessment([detection()] if clean is None else clean,
                                   poisoned, filtered, (8, 8, 3), (8, 8, 3), confidence)

    def test_recovery_requires_matched_label_and_confidence(self):
        self.assertTrue(self.assess([detection(7)], [detection()])["recovered"])
        for predictions in ([], [detection(7)], [detection(2, .3)], [detection(2, .9, (20, 20, 30, 30))]):
            with self.subTest(predictions=predictions):
                result = self.assess([detection(7)], predictions, confidence=.5)
                self.assertFalse(result["recovered"])
                self.assertTrue(result["eligible"])

    def test_already_correct_and_no_clean_are_not_false_successes(self):
        self.assertFalse(self.assess([detection()], [detection()])["eligible"])
        self.assertEqual(self.assess([], [], clean=[])["status"], "no_clean_detection")
        self.assertEqual(self.assess([], [], clean=[detection(2, .3)], confidence=.5)["status"], "clean_below_recovery_confidence")

    def test_scaled_correspondence_ignores_unrelated_high_confidence_objects(self):
        source = detection(bbox=(4, 1, 12, 3))
        match = detection()
        unrelated = detection(7, .99, (20, 20, 30, 30))
        self.assertIs(matching_object([unrelated, match], source, (4, 16, 3), (8, 8, 3)), match)

    def test_weaker_car_box_does_not_override_stronger_overlapping_truck(self):
        car = detection(2, .48, (2.1, 2, 6, 6))
        truck = detection(7, .88)
        predictions = [truck, car]
        result = self.assess([detection(7)], predictions)
        self.assertFalse(result["recovered"])
        self.assertEqual(result["status"], "conflicting_predictions")
        self.assertEqual(result["after"]["label"], "truck")
        self.assertEqual(result["correct_label_candidate"]["confidence"], .48)
        self.assertEqual(len(result["overlapping_filtered_detections"]), 2)
        self.assertEqual(predictions, [truck, car])  # Evaluation must preserve raw detections.

    def test_confidence_tie_is_ambiguous_and_unrelated_box_does_not_block_recovery(self):
        self.assertFalse(self.assess([detection(7)], [detection(2, .8), detection(7, .8)])["recovered"])
        self.assertTrue(self.assess([detection(2, .8), detection(7, .8)], [detection(2, .9)])["eligible"])
        result = self.assess([detection(7)], [detection(2, .8), detection(7, .99, (20, 20, 30, 30))])
        self.assertTrue(result["recovered"])

    def test_poisoned_weak_car_is_not_already_correct_when_truck_dominates(self):
        result = self.assess([detection(2, .4), detection(7, .9)], [detection(2, .8)])
        self.assertTrue(result["eligible"])
        self.assertTrue(result["recovered"])

    def test_sweep_covers_large_median_windows_and_gaussian_variation(self):
        self.assertEqual(len(SWEEP_PIPELINES), 22)
        self.assertIn([{"operation": "median", "kernel_size": 15}], SWEEP_PIPELINES)
        gaussian = [pipeline[0] for pipeline in SWEEP_PIPELINES if pipeline[0]["operation"] == "gaussian"]
        self.assertEqual({item["kernel_size"] for item in gaussian}, {3, 5, 7, 9})
        self.assertEqual({item["sigma"] for item in gaussian}, {.5, 1., 1.5, 2.})

    def test_clean_confirmation_and_exact_prior_hash_are_required(self):
        folder = ROOT / "tests" / f"verification_{uuid4().hex}"
        logs = folder / "data/restored"
        logs.mkdir(parents=True)
        clean = np.full((8, 8, 3), 100, np.uint8)
        poisoned = clean + 1
        known = {"input_sha256": hashlib.sha256(_png(poisoned)).hexdigest(),
                 "clean_reference_sha256": hashlib.sha256(_png(clean)).hexdigest()}
        try:
            (logs / "prior.json").write_text(json.dumps(known))
            with patch("src.restoration_ui.ROOT", folder):
                self.assertFalse(verify_clean_reference(poisoned, clean, False)["verified"])
                verified = verify_clean_reference(poisoned, clean, True)
                self.assertTrue(verified["verified"])
                self.assertTrue(verified["prior_log_hash_match"])
                self.assertFalse(verify_clean_reference(poisoned, clean + 2, True)["verified"])
                self.assertEqual(verify_clean_reference(poisoned + 2, clean, True)["method"], "user_confirmation_only")
        finally:
            (logs / "prior.json").unlink()
            logs.rmdir()
            logs.parent.rmdir()
            folder.rmdir()


@unittest.skipUnless(shutil.which("java") and shutil.which("javac"), "Requires JDK 17+")
class JavaBridgeTests(unittest.TestCase):
    def test_java_png_and_log_order_integrity_and_immutability(self):
        original = np.full((9, 13, 3), (25, 85, 201), np.uint8)
        original[4, 6] = [255, 0, 0]
        expected = original.copy()
        result = process_image(original, [{"operation": "median", "kernel_size": 3},
                                          {"operation": "gaussian", "kernel_size": 5, "sigma": 1.5}])
        np.testing.assert_array_equal(original, expected)
        np.testing.assert_array_equal(result["image"], np.full((9, 13, 3), (25, 85, 201), np.uint8))
        np.testing.assert_array_equal(load_image(result["download"]), result["image"])
        self.assertEqual(result["log"]["output_sha256"], hashlib.sha256(result["download"]).hexdigest())
        self.assertEqual([item["operation"] for item in result["log"]["operations"]], ["median", "gaussian"])
        self.assertEqual(result["log"]["operations"][1]["parameters"], {"kernel_size": 5, "sigma": 1.5})
        self.assertNotEqual(process_image(original, [{"operation": "median"}])["log"]["run_id"], result["log"]["run_id"])

    def test_all_operations_and_reference_resize(self):
        image = np.full((9, 13, 3), 100, np.uint8)
        for operation in ("gaussian", "median", "sobel", "laplacian", "opening", "closing"):
            with self.subTest(operation=operation):
                result = process_image(image, [{"operation": operation}])
                np.testing.assert_array_equal(result["image"], np.zeros_like(image) if operation in ("sobel", "laplacian") else image)
        resized = process_image(image, [{"operation": "resize", "width": 7, "height": 8}])
        self.assertEqual(resized["image"].shape, (8, 7, 3))

    def test_java_validation_and_bridge_errors(self):
        image = np.zeros((9, 9, 3), np.uint8)
        with self.assertRaisesRegex(RuntimeError, "Kernel size"):
            process_image(image, [{"operation": "median", "kernel_size": 2}])
        with self.assertRaisesRegex(ValueError, "Unknown"):
            process_image(image, [{"operation": "bad"}])
        with patch("src.java_restoration.subprocess.run", side_effect=FileNotFoundError):
            with self.assertRaisesRegex(RuntimeError, "JDK 17"):
                process_image(image, [{"operation": "median"}])


@unittest.skipUnless(shutil.which("java") and shutil.which("javac") and hasattr(FileUploader, "upload"), "Requires JDK and AppTest uploads")
class RestorationWorkflowTests(unittest.TestCase):
    def healthy(self, app):
        self.assertEqual(list(app.exception), [])
        self.assertEqual([item.value for item in app.error], [])

    def test_real_yolo_restoration_sweep_download_logs_and_original_navigation(self):
        app = AppTest.from_file(ROOT / "app.py", default_timeout=120).run()
        app.radio(key="workspace").set_value("Defensive Restoration").run()
        self.healthy(app)
        clean_bytes = (ROOT / "data/clean/car.jpg").read_bytes()
        app.get("file_uploader")[0].upload("poisoned.jpg", clean_bytes, "image/jpeg")
        app.get("file_uploader")[1].upload("clean.jpg", clean_bytes, "image/jpeg").run()
        self.assertTrue(app.button[1].disabled)
        app.checkbox[0].check().run()
        app.multiselect(key="restoration_operations").set_value(["gaussian", "sobel", "opening", "closing"]).run()
        created = []
        attack_output = None
        try:
            app.button[0].click().run()
            self.healthy(app)
            result = app.session_state["restoration_results"][0]
            created.append(result["name"])
            self.assertEqual([op["operation"] for op in result["log"]["operations"]], ["gaussian", "sobel", "opening", "closing"])
            self.assertFalse(result["assessment"]["recovered"])
            self.assertEqual(result["assessment"]["status"], "already_correct_before_filtering")
            self.assertEqual(result["image"].shape, load_image(clean_bytes).shape)
            # Generate an actual adversarial PNG through the unmodified Part 1 UI.
            app.radio(key="workspace").set_value("Generate attack").run()
            app.get("file_uploader")[0].upload("clean.jpg", clean_bytes, "image/jpeg").run()
            app.button[0].click().run()
            self.healthy(app)
            attack = app.session_state["attack_result"]
            attack_output = attack.get("saved_path")
            self.assertEqual(attack["assessment"]["status"], "target_reached")
            app.radio(key="workspace").set_value("Defensive Restoration").run()
            app.get("file_uploader")[0].upload("poisoned.png", attack["download"], "image/png")
            app.get("file_uploader")[1].upload("clean.jpg", clean_bytes, "image/jpeg").run()
            app.checkbox[0].check().run()
            app.button[1].click().run()
            self.healthy(app)
            results = app.session_state["restoration_results"]
            created.extend(item["name"] for item in results)
            self.assertEqual(len(results), 22)
            for item in results:
                self.assertIsNotNone(item["metrics"])
                self.assertTrue(item["assessment"]["eligible"])
                self.assertEqual(item["assessment"]["recovered"], bool(
                    item["assessment"]["correct_label_candidate"]
                    and item["assessment"]["correct_label_candidate"]["confidence"] >= .25
                    and all(p["confidence"] < item["assessment"]["correct_label_candidate"]["confidence"]
                            for p in item["assessment"]["overlapping_filtered_detections"] if p["class_id"] != 2)))
                self.assertIsNotNone(item["log"]["clean_reference_alignment"])
                log_file = ROOT / "data/restored" / f"{item['name']}.json"
                saved = json.loads(log_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["filtered_predictions"], item["detection"]["predictions"])
                self.assertEqual(saved["detector"]["confidence_threshold"], .25)
                self.assertTrue(saved["clean_verification"]["verified"])
                self.assertTrue((ROOT / saved["clean_image"]["path"]).is_file())
                self.assertTrue((ROOT / saved["input_image"]["path"]).is_file())
                self.assertEqual(saved["clean_image"]["sha256"], hashlib.sha256(_png(load_image(clean_bytes))).hexdigest())
                self.assertIsNotNone(saved["aligned_clean_predictions"])
            # A parameter change invalidates stale results without touching Part 1.
            app.selectbox(key="restoration_kernel").set_value(5).run()
            self.assertNotIn("restoration_results", app.session_state)
            app.radio(key="workspace").set_value("Detection").run()
            app.get("file_uploader")[0].upload("clean.jpg", clean_bytes, "image/jpeg").run()
            self.healthy(app)
            self.assertEqual(app.session_state["detection_result"]["predictions"][0]["label"], "car")
            app.radio(key="workspace").set_value("Generate attack").run()
            self.healthy(app)
            self.assertEqual(app.button[0].label, "Generate Adversarial Image")
        finally:
            if attack_output is not None:
                Path(attack_output).unlink(missing_ok=True)
            for name in created:
                for suffix in (".png", ".json"):
                    (ROOT / "data/restored" / f"{name}{suffix}").unlink(missing_ok=True)

    def test_invalid_upload_shows_error_and_does_not_touch_detection(self):
        app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
        app.radio(key="workspace").set_value("Defensive Restoration").run()
        app.get("file_uploader")[0].upload("broken.png", b"invalid", "image/png").run()
        app.button[0].click().run()
        self.assertEqual(list(app.exception), [])
        self.assertTrue(any("could not complete" in error.value for error in app.error))
        self.assertNotIn("restoration_results", app.session_state)


if __name__ == "__main__":
    unittest.main()
