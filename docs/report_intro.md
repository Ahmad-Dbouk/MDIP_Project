# Adversarial Image Poisoning, Defensive Restoration & Multimedia Indexing

MDIP Project 2026–2027 · Faculty of Engineering, Department of Computer and Communication

**Author:** Ahmad Dbouk · **Repository:** project root (`README.md` has the run instructions)

## Abstract

We build the full loop around adversarial examples for object detection. **(1) Attack.** Targeted perturbations bounded in L∞ make a pre-trained YOLOv8n detector report a chosen false label. On 26 images, PGD reaches the target "potted plant" (our stand-in for "tree") in __PGD4__ of cases at ε = 4/255 with SSIM __SSIM4__, while FGSM and gradient-free noise injection almost never do. **(2) Repair.** Classical filters (Gaussian, median, bilateral, non-local means, JPEG) are compared in a parameter study of __NPIPE__ pipelines. The operating point, __OP__, restores the correct label on __REC8__ of images poisoned at ε = 8/255 and keeps __CLEAN__ of clean predictions. Sobel/Laplacian edges with opening and closing recover the object's silhouette. **(3) Detect at scale.** A SQLite multimedia database indexes every image with an HSV histogram and MPEG-7 descriptors. It keeps the lineage original → poisoned → restored, with attack and filter logs. Poisoned images are flagged automatically when at least two of three signals agree: a CBIR cluster/label conflict, high-frequency energy, and instability under mild blurring. With the original in the database, the rule flags __RECALL__ of successful attacks with precision __PREC__ and no false positive on clean images. Everything is packaged as a CLI and a web interface.

## 1. Introduction

Object detectors can be fooled by perturbations that a human barely sees: a car becomes a "tree" for the model while the picture still looks like a car. This project studies that phenomenon end to end:

* **Part 1:** generate a *targeted*, *bounded* and *validated* adversarial perturbation against YOLOv8, comparing three attacks.
* **Part 2:** sanitize poisoned images with classical image processing and measure when the correct label comes back, and at what cost in fidelity.
* **Part 3:** a multimedia database with content-based retrieval that detects poisoned images automatically and drives an ingest → diagnose → poison/de-poison → audit workflow.

**Data.** 29 clean images: the provided `car.jpg`, a second car photograph, and 27 images from COCO (the public *coco128* sample of the 2017 training set, CC-BY licences listed in `data/clean/coco/COCO_LICENSE.txt`). They were chosen so that one object dominates the scene. 26 images have a main object detected with confidence ≥ 0.5 and form the evaluation set. They cover 15 classes: person, bus, car, giraffe, zebra, train, motorcycle, dog, vase, teddy bear, airplane, stop sign, bear, cat, tv. All experiments run on a laptop CPU (PyTorch 2.15, Ultralytics 8.4, seed 0). `python -m mdip.experiments` reproduces every number in this report.
