"""Real Java bridge, recovery evaluation and separate Streamlit view checks."""

import hashlib
import json
from pathlib import Path
import shutil
import unittest
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import FileUploader

from src.java_restoration import process_image
from src.restoration_ui import matching_object, recovery_assessment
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
            app.button[1].click().run()
            self.healthy(app)
            results = app.session_state["restoration_results"]
            created.extend(item["name"] for item in results)
            self.assertEqual(len(results), 12)
            for item in results:
                self.assertIsNotNone(item["metrics"])
                self.assertTrue(item["assessment"]["eligible"])
                self.assertEqual(item["assessment"]["recovered"], bool(
                    item["assessment"]["after"] and item["assessment"]["after"]["class_id"] == 2
                    and item["assessment"]["after"]["confidence"] >= .25))
                self.assertIsNotNone(item["log"]["clean_reference_alignment"])
                log_file = ROOT / "data/restored" / f"{item['name']}.json"
                saved = json.loads(log_file.read_text(encoding="utf-8"))
                self.assertEqual(saved["filtered_predictions"], item["detection"]["predictions"])
                self.assertEqual(saved["detector"]["confidence_threshold"], .25)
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
