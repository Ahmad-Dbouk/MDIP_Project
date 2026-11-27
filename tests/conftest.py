"""The earlier Streamlit prototype (app.py, src/) has its own tests. They need
the optional ``streamlit`` package; skip them cleanly when it is absent."""

import importlib.util
from pathlib import Path

_PROTOTYPE_TESTS = ["test_app_workflow.py", "test_attack_evaluation.py", "test_attack_rgb.py",
                    "test_detector_rgb.py", "test_restoration.py", "test_utils_metrics.py"]

collect_ignore = []
if importlib.util.find_spec("streamlit") is None:
    collect_ignore = [name for name in _PROTOTYPE_TESTS if (Path(__file__).parent / name).exists()]
