"""Targeted PGD attack using the same RGB image contract as the app."""

from numbers import Integral, Real

import cv2
import numpy as np
import torch

if __package__:
    from .utils import validate_rgb_image
else:
    from utils import validate_rgb_image


def prepare_attack_image(image):
    """Validate RGB uint8 pixels and resize to the attack's 640 x 640 input."""
    validate_rgb_image(image)
    return cv2.resize(image, (640, 640))


def targeted_attack(
    image,
    model,
    target_class_id,
    epsilon=8/255,
    source_class_id=None
):
    """Return poisoned RGB uint8 pixels using the existing ten-step PGD attack.

    ``image`` is RGB, as returned by ``src.utils.load_image``. In particular,
    neither the model input nor the saved result needs a BGR channel swap.
    ``epsilon`` is measured in normalized [0, 1] pixel values.
    """
    image = prepare_attack_image(image)
    if (
        isinstance(epsilon, bool)
        or not isinstance(epsilon, Real)
        or not np.isfinite(epsilon)
        or not 0 <= epsilon <= 1
    ):
        raise ValueError("Epsilon must be a finite number between 0 and 1.")
    for name, class_id in (
        ("Target", target_class_id), ("Source", source_class_id)
    ):
        if name == "Source" and class_id is None:
            continue
        if isinstance(class_id, bool) or not isinstance(class_id, Integral) or class_id < 0:
            raise ValueError(f"{name} class ID must be a non-negative integer.")

    epsilon = float(epsilon)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = model.model
    net.eval()
    net.to(device)

    # PGD parameters
    steps = 10
    alpha = epsilon / 4

    # Normal detection may use inference mode; the attack requires gradients.
    with torch.inference_mode(False), torch.enable_grad():
        tensor = torch.tensor(image / 255.0, dtype=torch.float32, device=device)
        tensor = tensor.permute(2, 0, 1).unsqueeze(0)
        original_tensor = tensor.clone().detach()
        adv = tensor.clone().detach()

        try:
            for step in range(steps):
                adv.requires_grad = True
                output = net(adv)[0]
                predictions = output.squeeze(0)
                if predictions.ndim != 2 or predictions.shape[0] <= 4:
                    raise ValueError("Expected YOLO predictions with box and class scores.")
                class_scores = predictions[4:]

                if source_class_id is None:
                    source_class_id = torch.argmax(class_scores.mean(dim=1)).item()

                for name, class_id in (
                    ("Target", target_class_id), ("Source", source_class_id)
                ):
                    if class_id >= class_scores.shape[0]:
                        raise ValueError(f"{name} class ID is outside the model's class range.")

                source_score = class_scores[source_class_id].mean()
                target_score = class_scores[target_class_id].mean()

                # Existing objective: decrease source and increase target scores.
                loss = source_score - target_score
                if not loss.requires_grad or not torch.isfinite(loss).item():
                    raise RuntimeError("Attack loss is non-finite or has no gradient.")
                net.zero_grad()
                loss.backward()
                gradient = adv.grad
                if gradient is None or not torch.isfinite(gradient).all().item():
                    raise RuntimeError("Attack input gradient is missing or non-finite.")

                # Preserve the original PGD update and projection exactly.
                adv = adv - alpha * gradient.sign()
                delta = torch.clamp(adv - original_tensor, -epsilon, epsilon)
                adv = torch.clamp(original_tensor + delta, 0, 1).detach()
        finally:
            # The attack must not leave accumulated parameter gradients behind.
            net.zero_grad()

    poisoned = adv.cpu().squeeze(0).permute(1, 2, 0).numpy()
    # Preserve the existing uint8 truncation used to save the attack image.
    return (poisoned * 255).astype(np.uint8)
