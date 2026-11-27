"""Integration checks for real detection, attack download, and PNG reupload.

Run with the project's local YOLO weights and Streamlit environment.
"""

from pathlib import Path
import unittest

import numpy as np
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import FileUploader


ROOT = Path(__file__).resolve().parents[1]


@unittest.skipUnless(
    (ROOT / "yolov8n.pt").is_file() and hasattr(FileUploader, "upload"),
    "Requires local YOLO weights and a Streamlit version with AppTest uploads.",
)
class AppWorkflowTests(unittest.TestCase):
    def assert_healthy(self, app):
        self.assertEqual(list(app.exception), [])
        self.assertEqual([item.value for item in app.error], [])

    def test_normal_detection_attack_and_reuploaded_png(self):
        app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
        self.assert_healthy(app)
        clean_bytes = (ROOT / "data/clean/car.jpg").read_bytes()
        app.get("file_uploader")[0].upload("original.jpg", clean_bytes, "image/jpeg").run()
        self.assert_healthy(app)
        normal = app.session_state["detection_result"]
        self.assertEqual(normal["predictions"][0]["label"], "car")
        native_shape = normal["image"].shape
        normal_predictions = normal["predictions"]

        app.radio(key="workspace").set_value("Generate attack").run()
        app.get("file_uploader")[0].upload("original.jpg", clean_bytes, "image/jpeg").run()
        self.assert_healthy(app)
        baseline = app.session_state["baseline"]
        self.assertEqual(baseline["original"].shape, native_shape)
        self.assertEqual(baseline["annotated"].shape, native_shape)
        self.assertEqual(baseline["predictions"], normal_predictions)
        original_copy = baseline["original"].copy()
        app.button[0].click().run()
        self.assert_healthy(app)
        result = app.session_state["attack_result"]
        try:
            self.assertEqual(result["assessment"]["status"], "target_reached")
            self.assertEqual(result["assessment"]["attacked"]["label"], "truck")
            np.testing.assert_array_equal(app.session_state["baseline"]["original"], original_copy)
            self.assertEqual(app.session_state["baseline"]["predictions"], normal_predictions)

            app.radio(key="workspace").set_value("Detection").run()
            app.get("file_uploader")[0].upload("poisoned.png", result["download"], "image/png").run()
            self.assert_healthy(app)
            reuploaded = app.session_state["detection_result"]
            np.testing.assert_array_equal(reuploaded["image"], result["poisoned"])
            self.assertEqual(reuploaded["predictions"], result["predictions"])
            self.assertEqual(reuploaded["predictions"][0]["label"], "truck")

            # A later clean upload still runs normally using the same detector.
            app.get("file_uploader")[0].clear().upload("original.jpg", clean_bytes, "image/jpeg").run()
            self.assert_healthy(app)
            self.assertEqual(app.session_state["detection_result"]["predictions"], normal_predictions)
        finally:
            output = result.get("saved_path")
            if output is not None:
                output = Path(output).resolve()
                self.assertEqual(output.parent, (ROOT / "data/poisoned").resolve())
                output.unlink(missing_ok=True)

    def test_corrupt_detection_upload_shows_error(self):
        app = AppTest.from_file(ROOT / "app.py", default_timeout=60).run()
        app.get("file_uploader")[0].upload("broken.png", b"invalid image", "image/png").run()
        self.assertEqual(list(app.exception), [])
        self.assertTrue(any("Could not analyze" in error.value for error in app.error))
        self.assertNotIn("detection_result", app.session_state)


if __name__ == "__main__":
    unittest.main()
