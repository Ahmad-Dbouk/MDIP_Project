"""Attack image-contract checks using a tiny differentiable YOLO stand-in."""

from io import BytesIO
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

from src.targeted_attack import prepare_attack_image, targeted_attack
from src.utils import load_image


class ColorScores(torch.nn.Module):
    """Class zero responds to red; class one responds to blue."""

    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(1.0))
        self.first_pixel = None
        self.calls = 0

    def forward(self, image):
        self.calls += 1
        if self.first_pixel is None:
            self.first_pixel = image[0, :, 0, 0].detach().clone()
        channels = image.mean(dim=(2, 3)) * self.scale
        scores = channels[:, [0, 2]].unsqueeze(2)
        coordinates = image.new_zeros((image.shape[0], 4, 1))
        return (torch.cat((coordinates, scores), dim=1),)


class AttackRgbTests(unittest.TestCase):
    def setUp(self):
        self.model = SimpleNamespace(model=ColorScores())
        self.image = np.full((17, 29, 3), (80, 100, 120), dtype=np.uint8)
        # Small tests should behave identically on CPU-only and CUDA machines.
        self.device_patch = patch("torch.cuda.is_available", return_value=False)
        self.device_patch.start()
        self.addCleanup(self.device_patch.stop)

    def test_prepare_validates_and_preserves_rgb_when_resizing(self):
        prepared = prepare_attack_image(self.image)
        self.assertEqual(prepared.shape, (640, 640, 3))
        np.testing.assert_array_equal(prepared[0, 0], [80, 100, 120])
        for invalid in (
            np.zeros((2, 2), dtype=np.uint8),
            np.zeros((0, 2, 3), dtype=np.uint8),
            np.zeros((2, 2, 3), dtype=np.float32),
        ):
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype):
                with self.assertRaises(ValueError):
                    prepare_attack_image(invalid)

    def test_zero_epsilon_preserves_pixels_and_supplies_rgb_to_model(self):
        poisoned = targeted_attack(self.image, self.model, 1, 0, 0)
        np.testing.assert_array_equal(poisoned, prepare_attack_image(self.image))
        np.testing.assert_allclose(
            self.model.model.first_pixel.numpy(), np.array([80, 100, 120]) / 255
        )
        self.assertEqual(self.model.model.calls, 10)
        self.assertIsNone(self.model.model.scale.grad)

    def test_attack_changes_correct_channels_and_png_reupload_is_identical(self):
        epsilon = 8 / 255
        with torch.inference_mode():
            poisoned = targeted_attack(self.image, self.model, 1, epsilon, 0)
        prepared = prepare_attack_image(self.image)
        self.assertEqual(poisoned.dtype, np.uint8)
        self.assertTrue(np.all(poisoned[:, :, 0] < prepared[:, :, 0]))
        self.assertTrue(np.all(poisoned[:, :, 2] > prepared[:, :, 2]))
        np.testing.assert_array_equal(poisoned[:, :, 1], prepared[:, :, 1])
        # Existing uint8 truncation can add less than one pixel of quantization.
        delta = np.abs(poisoned.astype(np.int16) - prepared.astype(np.int16))
        self.assertLessEqual(delta.max(), epsilon * 255 + 1)
        self.assertIsNone(self.model.model.scale.grad)
        encoded = BytesIO()
        Image.fromarray(poisoned).save(encoded, format="PNG")
        np.testing.assert_array_equal(load_image(encoded.getvalue()), poisoned)

    def test_invalid_epsilon_and_class_ids_fail_with_useful_errors(self):
        for epsilon in (-1, 1.1, float("nan"), float("inf"), "8/255", True):
            with self.subTest(epsilon=epsilon):
                with self.assertRaisesRegex(ValueError, "Epsilon"):
                    targeted_attack(self.image, self.model, 1, epsilon, 0)
        for target, source in ((-1, 0), (1.5, 0), (True, 0), (1, -1), (1, "0")):
            with self.subTest(target=target, source=source):
                with self.assertRaisesRegex(ValueError, "class ID"):
                    targeted_attack(self.image, self.model, target, source_class_id=source)
        for target, source in ((2, 0), (1, 2)):
            with self.subTest(target=target, source=source):
                with self.assertRaisesRegex(ValueError, "class range"):
                    targeted_attack(self.image, self.model, target, source_class_id=source)
                self.assertIsNone(self.model.model.scale.grad)


if __name__ == "__main__":
    unittest.main()
