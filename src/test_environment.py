import torch
import cv2
import numpy as np
from ultralytics import YOLO

print("===== MDIP Environment Test =====")

print("PyTorch version:", torch.__version__)

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Running on CPU")

print("OpenCV version:", cv2.__version__)

print("NumPy version:", np.__version__)

print("YOLO imported successfully")

print("===== Environment OK =====")