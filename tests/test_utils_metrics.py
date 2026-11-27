"""Focused image-contract and numerical regression checks; no model required."""

from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
import unittest
from uuid import uuid4

import numpy as np
from PIL import Image

from src.attack_metrics import calculate_attack_metrics
from src.utils import difference_map, format_yolo_predictions, load_image, save_image


class ImageUtilitiesTests(unittest.TestCase):
    def test_grayscale_and_rgba_decode_to_owned_rgb_arrays(self):
        for mode, color, expected in (
            ("L", 42, [42, 42, 42]),
            ("RGBA", (10, 20, 30, 255), [10, 20, 30]),
        ):
            with self.subTest(mode=mode):
                buffer = BytesIO()
                Image.new(mode, (3, 2), color).save(buffer, format="PNG")
                actual = load_image(buffer.getvalue())
                self.assertEqual(actual.shape, (2, 3, 3))
                self.assertEqual(actual.dtype, np.uint8)
                np.testing.assert_array_equal(actual[0, 0], expected)
                self.assertTrue(actual.flags.owndata)

    def test_camera_orientation_is_applied(self):
        buffer = BytesIO()
        image = Image.new("RGB", (3, 2), "red")
        exif = Image.Exif()
        exif[274] = 6  # Rotate 90 degrees clockwise for display.
        image.save(buffer, format="JPEG", exif=exif)
        self.assertEqual(load_image(buffer.getvalue()).shape, (3, 2, 3))

    def test_corrupt_upload_fails_with_useful_error(self):
        with self.assertRaisesRegex(ValueError, "Unable to load image"):
            load_image(b"not an image")

    def test_png_round_trip_preserves_channels_and_pixel_values(self):
        original = np.array([[[255, 0, 4], [1, 128, 254]]], dtype=np.uint8)
        # Ordinary mkdir also works under Windows' restricted test runner ACLs.
        directory = Path(__file__).resolve().parent / f"image_test_{uuid4().hex}"
        path = directory / "nested" / "image.png"
        try:
            self.assertEqual(save_image(original, path), path)
            np.testing.assert_array_equal(load_image(path), original)
        finally:
            path.unlink(missing_ok=True)
            if path.parent.exists():
                path.parent.rmdir()
            if directory.exists():
                directory.rmdir()

    def test_saving_float_pixels_rejects_implicit_conversion(self):
        with self.assertRaisesRegex(ValueError, "uint8"):
            save_image(np.zeros((2, 2, 3), dtype=np.float32), "unused.png")

    def test_difference_uses_signed_subtraction_and_clips_amplification(self):
        original = np.array([[[255, 0, 100]]], dtype=np.uint8)
        poisoned = np.array([[[254, 1, 0]]], dtype=np.uint8)
        expected = np.array([[[10, 10, 255]]], dtype=np.uint8)
        np.testing.assert_array_equal(difference_map(original, poisoned), expected)

    def test_difference_rejects_incompatible_images(self):
        with self.assertRaisesRegex(ValueError, "same dimensions"):
            difference_map(np.zeros((2, 2, 3), np.uint8), np.zeros((3, 2, 3), np.uint8))

    def test_predictions_include_coordinates_and_sort_by_confidence(self):
        boxes = [
            SimpleNamespace(cls=[2], conf=[0.4], xyxy=[[1, 2, 30, 40]]),
            SimpleNamespace(cls=[0], conf=[0.9], xyxy=[[5, 6, 7, 8]]),
        ]
        result = SimpleNamespace(boxes=boxes, names={0: "person", 2: "car"})
        predictions = format_yolo_predictions([result])
        self.assertEqual([item["label"] for item in predictions], ["person", "car"])
        self.assertEqual(predictions[0]["class_id"], 0)
        self.assertEqual(predictions[0]["confidence"], 0.9)
        self.assertEqual(predictions[0]["bbox"], [5.0, 6.0, 7.0, 8.0])

    def test_missing_or_empty_boxes_are_valid_empty_predictions(self):
        results = [SimpleNamespace(boxes=None), SimpleNamespace(boxes=[], names={})]
        self.assertEqual(format_yolo_predictions(results), [])
        self.assertEqual(format_yolo_predictions([]), [])


class AttackMetricsTests(unittest.TestCase):
    def test_identical_images_have_infinite_psnr_and_unit_ssim(self):
        image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
        metrics = calculate_attack_metrics(image, image.copy())
        self.assertEqual(metrics["psnr"], float("inf"))
        self.assertAlmostEqual(metrics["ssim"], 1.0)

    def test_uniform_one_level_change_has_expected_psnr(self):
        original = np.full((8, 8, 3), 100, dtype=np.uint8)
        metrics = calculate_attack_metrics(original, original + 1)
        self.assertAlmostEqual(metrics["psnr"], 20 * np.log10(255))
        self.assertGreater(metrics["ssim"], 0.99)
        self.assertLess(metrics["ssim"], 1.0)

    def test_incompatible_images_fail_before_metric_calculation(self):
        with self.assertRaisesRegex(ValueError, "same dimensions"):
            calculate_attack_metrics(
                np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((9, 8, 3), dtype=np.uint8)
            )
        with self.assertRaisesRegex(ValueError, "uint8"):
            calculate_attack_metrics(
                np.zeros((8, 8, 3), dtype=np.float32), np.zeros((8, 8, 3), dtype=np.uint8)
            )

    def test_small_images_explain_ssim_window_requirement(self):
        image = np.zeros((6, 6, 3), dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "at least 7"):
            calculate_attack_metrics(image, image)


if __name__ == "__main__":
    unittest.main()
