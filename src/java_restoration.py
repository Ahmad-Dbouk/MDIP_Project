"""File-based IPC only. All restoration pixel operations execute in Java."""

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
from threading import RLock
from uuid import uuid4

from PIL import Image

from src.utils import load_image, validate_rgb_image


ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "java-restoration"
SOURCE = MODULE / "src/mdip/restoration/DefensiveRestorationService.java"
BUILD = MODULE / "build"
OPERATIONS = ("gaussian", "median", "sobel", "laplacian", "opening", "closing")
_BUILD_LOCK = RLock()


def _run(arguments, timeout=120):
    try:
        result = subprocess.run(
            arguments, capture_output=True, text=True, timeout=timeout,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Defensive Restoration requires Java JDK 17+ (java and javac on PATH).") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Java restoration exceeded the 120-second time limit.") from exc
    if result.returncode:
        raise RuntimeError((result.stderr or result.stdout or "Java restoration failed.").strip())


def _classes():
    import hashlib

    # Content-addressed builds avoid stale classes and races between sessions.
    directory = BUILD / hashlib.sha256(SOURCE.read_bytes()).hexdigest()[:16]
    marker = directory / "mdip/restoration/DefensiveRestorationService.class"
    with _BUILD_LOCK:
        if not marker.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            _run([shutil.which("javac") or "javac", "--release", "17", "-d", str(directory), str(SOURCE)])
    return directory


def process_image(image, operations):
    """Return Java-produced PNG, decoded pixels and ordered JSON log.

    operations: list of {operation, kernel_size, sigma}, or a standalone
    {operation: resize, width, height} for clean-reference metric alignment.
    """
    validate_rgb_image(image)
    if not operations or len(operations) > 12:
        raise ValueError("Select between 1 and 12 operations.")
    specs = []
    for operation in operations:
        name = operation["operation"]
        if name == "resize":
            if len(operations) != 1:
                raise ValueError("Reference resize must run independently.")
            specs.append(f"resize:{int(operation['width'])}:{int(operation['height'])}")
        elif name in OPERATIONS:
            specs.append(f"{name}:{int(operation.get('kernel_size', 3))}:{float(operation.get('sigma', 1.0))}")
        else:
            raise ValueError(f"Unknown operation: {name}")
    classes = _classes()
    # Unique jobs isolate concurrent sessions. Ordinary mkdir avoids Windows
    # TemporaryDirectory ACL problems observed in this project's environment.
    job = BUILD / f"job-{uuid4().hex}"
    job.mkdir()
    try:
        source, output, log = job / "input.png", job / "output.png", job / "log.json"
        buffer = io.BytesIO()
        Image.fromarray(image).save(buffer, format="PNG")
        source.write_bytes(buffer.getvalue())
        _run([shutil.which("java") or "java", "-Djava.awt.headless=true", "-Xmx1g", "-cp", str(classes),
              "mdip.restoration.DefensiveRestorationService", str(source), str(output), str(log), ",".join(specs)])
        png = output.read_bytes()
        return {"image": load_image(png), "download": png, "log": json.loads(log.read_text(encoding="utf-8"))}
    finally:
        for child in job.iterdir():
            child.unlink()
        job.rmdir()
