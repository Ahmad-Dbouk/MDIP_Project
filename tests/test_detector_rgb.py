"""Detection input-contract regressions using a fake model, without weights."""

from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.detector import detect_image, load_detector


class DetectorInputTests(unittest.TestCase):
    def test_rgb_colors_and_native_dimensions_reach_model(self):
        original = np.zeros((7, 13, 3), dtype=np.uint8)
        original[0, 0] = [255, 0, 0]
        original[2, 4] = [1, 37, 239]
        expected = original.copy()
        results = object()
        model = Mock(return_value=results)

        self.assertIs(detect_image(original, model, confidence=0.4), results)

        model.assert_called_once()
        source = model.call_args.args[0]
        self.assertIsInstance(source, Image.Image)
        self.assertEqual(source.mode, "RGB")
        self.assertEqual(source.size, (13, 7))
        np.testing.assert_array_equal(np.asarray(source), expected)
        np.testing.assert_array_equal(original, expected)
        self.assertEqual(model.call_args.kwargs, {"conf": 0.4})

    def test_invalid_shapes_fail_before_inference(self):
        for shape in ((4, 5), (4, 5, 1), (4, 5, 4), (0, 5, 3), (4, 0, 3)):
            with self.subTest(shape=shape):
                model = Mock()
                with self.assertRaisesRegex(ValueError, "three RGB channels"):
                    detect_image(np.zeros(shape, dtype=np.uint8), model)
                model.assert_not_called()

    def test_float_images_are_not_silently_scaled(self):
        model = Mock()
        with self.assertRaisesRegex(ValueError, "uint8"):
            detect_image(np.zeros((4, 5, 3), dtype=np.float32), model)
        model.assert_not_called()

    def test_model_path_is_absolute_and_points_to_project_weights(self):
        with patch("src.detector.YOLO") as constructor:
            self.assertIs(load_detector(), constructor.return_value)
        model_path = Path(constructor.call_args.args[0])
        self.assertTrue(model_path.is_absolute())
        self.assertEqual(model_path, Path(__file__).resolve().parents[1] / "yolov8n.pt")


if __name__ == "__main__":
    unittest.main()
