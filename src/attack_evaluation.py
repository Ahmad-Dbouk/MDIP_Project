"""Evaluate a targeted label change using spatially corresponding detections."""


ATTACK_IMAGE_SIZE = 640
MINIMUM_MATCH_IOU = 0.3


def _intersection_over_union(first, second):
    """Return overlap for two (x1, y1, x2, y2) boxes, including empty boxes."""
    intersection_width = max(0.0, min(first[2], second[2]) - max(first[0], second[0]))
    intersection_height = max(0.0, min(first[3], second[3]) - max(first[1], second[1]))
    intersection = intersection_width * intersection_height
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def _matching_prediction(predictions, bbox):
    """Prefer spatial overlap; confidence only breaks equal-overlap ties."""
    if not predictions:
        return None
    match = max(
        predictions,
        key=lambda prediction: (
            _intersection_over_union(bbox, prediction["bbox"]),
            prediction["confidence"],
        ),
    )
    return match if _intersection_over_union(bbox, match["bbox"]) >= MINIMUM_MATCH_IOU else None


def evaluate_attack(
    original_predictions,
    reference_predictions,
    attacked_predictions,
    original_shape,
    target_id,
):
    """Compare the original top object with corresponding reference/poisoned boxes.

    Native-image boxes are scaled to the backend's 640 x 640 attack image. The
    maximum-IoU box (at least 0.3 overlap) is a correspondence heuristic, not an
    object tracker. A resize-induced label change cannot count as attack success.
    Prediction records follow ``format_yolo_predictions``; inputs are not changed.
    """
    source = max(original_predictions, key=lambda item: item["confidence"], default=None)
    result = {
        "status": "baseline_changed",
        "source": source,
        "reference": None,
        "attacked": None,
        "success": False,
    }
    if source is None:
        return result
    if len(original_shape) < 2 or original_shape[0] <= 0 or original_shape[1] <= 0:
        raise ValueError("Original image shape must contain positive height and width.")

    height, width = original_shape[:2]
    scale_x, scale_y = ATTACK_IMAGE_SIZE / width, ATTACK_IMAGE_SIZE / height
    x1, y1, x2, y2 = source["bbox"]
    scaled_bbox = [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]
    reference = _matching_prediction(reference_predictions, scaled_bbox)
    result["reference"] = reference
    if reference is None or reference["class_id"] != source["class_id"]:
        return result

    attacked = _matching_prediction(attacked_predictions, reference["bbox"])
    result["attacked"] = attacked
    if attacked is None:
        result["status"] = "not_detected"
    elif attacked["class_id"] == target_id and target_id != source["class_id"]:
        result.update(status="target_reached", success=True)
    elif attacked["class_id"] != source["class_id"]:
        result["status"] = "label_changed"
    else:
        result["status"] = "unchanged"
    return result
