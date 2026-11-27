"""Regression checks for honest object correspondence and targeted success."""

import unittest

from src.attack_evaluation import evaluate_attack


def detection(class_id=2, confidence=0.9, bbox=(100, 100, 300, 300)):
    return {
        "class_id": class_id,
        "label": {0: "person", 2: "car", 7: "truck"}[class_id],
        "confidence": confidence,
        "bbox": list(bbox),
    }


class AttackEvaluationTests(unittest.TestCase):
    def evaluate(self, attacked, original=None, reference=None, shape=(640, 640, 3), target=7):
        return evaluate_attack(
            [detection()] if original is None else original,
            [detection()] if reference is None else reference,
            attacked,
            shape,
            target,
        )

    def test_corresponding_target_label_succeeds(self):
        poisoned = detection(7, bbox=(105, 105, 305, 305))
        result = self.evaluate([poisoned])
        self.assertEqual(result["status"], "target_reached")
        self.assertTrue(result["success"])
        self.assertIs(result["attacked"], poisoned)

    def test_other_wrong_label_is_not_targeted_success(self):
        result = self.evaluate([detection(0)])
        self.assertEqual(result["status"], "label_changed")
        self.assertFalse(result["success"])

    def test_missing_poisoned_box_is_not_a_wrong_label(self):
        result = self.evaluate([])
        self.assertEqual(result["status"], "not_detected")
        self.assertFalse(result["success"])
        self.assertIsNone(result["attacked"])

    def test_unrelated_high_confidence_target_does_not_count(self):
        unrelated = detection(7, 0.99, (400, 400, 600, 600))
        corresponding = detection(2, 0.5)
        result = self.evaluate([unrelated, corresponding])
        self.assertEqual(result["status"], "unchanged")
        self.assertFalse(result["success"])
        self.assertIs(result["attacked"], corresponding)
        result = self.evaluate([unrelated])
        self.assertEqual(result["status"], "not_detected")
        self.assertFalse(result["success"])

    def test_native_bbox_scales_independently_in_each_dimension(self):
        # Native 1280 x 320 maps to 640 x 640: x halves and y doubles.
        native = detection(bbox=(200, 50, 600, 150))
        result = self.evaluate([detection(7)], original=[native], shape=(320, 1280, 3))
        self.assertTrue(result["success"])
        self.assertEqual(native["bbox"], [200, 50, 600, 150])

    def test_resize_induced_label_change_cannot_count_as_success(self):
        result = self.evaluate([detection(7)], reference=[detection(7)])
        self.assertEqual(result["status"], "baseline_changed")
        self.assertFalse(result["success"])

    def test_missing_original_or_corresponding_reference_invalidates_baseline(self):
        cases = (
            {"original": []},
            {"reference": []},
            {"reference": [detection(bbox=(400, 400, 600, 600))]},
        )
        for kwargs in cases:
            with self.subTest(kwargs=kwargs):
                result = self.evaluate([detection(7)], **kwargs)
                self.assertEqual(result["status"], "baseline_changed")
                self.assertFalse(result["success"])

    def test_original_source_is_highest_confidence_not_list_position(self):
        source = detection(2, 0.99)
        result = self.evaluate([detection(7)], original=[detection(0, 0.4), source])
        self.assertIs(result["source"], source)
        self.assertTrue(result["success"])

    def test_selecting_original_class_does_not_claim_success(self):
        result = self.evaluate([detection()], target=2)
        self.assertEqual(result["status"], "unchanged")
        self.assertFalse(result["success"])


if __name__ == "__main__":
    unittest.main()
