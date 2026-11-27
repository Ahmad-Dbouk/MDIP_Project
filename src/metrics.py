import cv2
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


clean_path = "data/clean/car.jpg"
poisoned_path = "data/poisoned/car_poisoned.jpg"


clean = cv2.imread(clean_path)
poisoned = cv2.imread(poisoned_path)


# Convert BGR to RGB
clean = cv2.cvtColor(clean, cv2.COLOR_BGR2RGB)
poisoned = cv2.cvtColor(poisoned, cv2.COLOR_BGR2RGB)


psnr = peak_signal_noise_ratio(
    clean,
    poisoned,
    data_range=255
)


ssim = structural_similarity(
    clean,
    poisoned,
    channel_axis=2,
    data_range=255
)


print("----------------")
print("PSNR:", round(psnr, 3))
print("SSIM:", round(ssim, 4))