"""MDIP: adversarial poisoning, defensive restoration and CBIR-based auditing.

Package layout
--------------
config       paths, seeds and default parameters shared by every stage
imaging      image I/O, resizing to the attack geometry, hashing
detector     YOLOv8 wrapper (inference and differentiable forward pass)
attacks      targeted noise injection, FGSM and PGD
metrics      PSNR, SSIM and perturbation statistics
restoration  filter registry, ordered pipelines, contour reconstruction
descriptors  HSV histogram and MPEG-7 style descriptors, similarity
database     SQLite schema and file store
diagnosis    multi-signal poisoning detector
service      the tool workflow (ingest, diagnose, poison, de-poison, browse)
cli          command-line entry point (python -m mdip ...)
web          HTTP API and browser interface (python -m mdip serve)
"""

__version__ = "1.0.0"
