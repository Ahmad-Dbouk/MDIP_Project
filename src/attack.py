import torch
import cv2
import numpy as np
import os


def fgsm_attack(image, epsilon, gradient):

    sign_gradient = gradient.sign()

    perturbed_image = image + epsilon * sign_gradient

    perturbed_image = torch.clamp(
        perturbed_image,
        0,
        1
    )

    return perturbed_image



# -----------------------------
# Load image
# -----------------------------

image_path = "data/clean/car.jpg"

img = cv2.imread(image_path)

# Convert BGR -> RGB
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


# Normalize 0-255 -> 0-1

img_tensor = torch.tensor(
    img / 255.0,
    dtype=torch.float32
)


# Add fake gradient for testing
# (Real YOLO gradient comes next)

gradient = torch.ones_like(img_tensor)


# Parameters

epsilon = 8 / 255


# Generate perturbation

poisoned = fgsm_attack(
    img_tensor,
    epsilon,
    gradient
)


# Convert back to image

poisoned_img = (
    poisoned.numpy() * 255
).astype(np.uint8)


# RGB -> BGR

poisoned_img = cv2.cvtColor(
    poisoned_img,
    cv2.COLOR_RGB2BGR
)


# Save folders

os.makedirs(
    "data/poisoned",
    exist_ok=True
)

os.makedirs(
    "results",
    exist_ok=True
)


# Save poisoned image

cv2.imwrite(
    "data/poisoned/car_poisoned.jpg",
    poisoned_img
)


# Difference map

difference = np.abs(
    img.astype(np.int16)
    -
    poisoned_img.astype(np.int16)
)


difference = np.clip(
    difference * 10,
    0,
    255
).astype(np.uint8)


cv2.imwrite(
    "results/difference_map.jpg",
    difference
)


print("Poisoned image created")
print("Saved:")
print("data/poisoned/car_poisoned.jpg")
print("results/difference_map.jpg")