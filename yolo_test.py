"""Standalone pretrained YOLO test: streamlit run yolo_test.py --server.port 8502.

This page calls Ultralytics directly. It is independent of the MDIP attack app.
"""

import hashlib
from pathlib import Path
from threading import RLock

import cv2
import numpy as np
from PIL import Image
import streamlit as st
from ultralytics import YOLO


MODEL_PATH = Path(__file__).resolve().parent / "yolov8n.pt"


@st.cache_resource(show_spinner=False)
def load_model():
    """Use a fresh detector dedicated to this standalone test page."""
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Model weights not found: {MODEL_PATH}")
    return YOLO(str(MODEL_PATH)), RLock()


def main():
    st.set_page_config(page_title="Original YOLOv8 Test", layout="wide")
    st.title("Original YOLOv8 Test")
    st.caption("Direct Ultralytics detection with yolov8n.pt and the default 25% confidence threshold.")
    st.write("Upload an original image or a downloaded poisoned PNG to check what YOLO detects.")
    uploaded = st.file_uploader(
        "Upload image", type=["jpg", "jpeg", "png", "webp", "bmp"]
    )
    if uploaded is None:
        st.session_state.pop("yolo_result", None)
        st.info("Choose an image, then click Run YOLO detection.")
        return

    image_bytes = uploaded.getvalue()
    image_key = hashlib.sha256(image_bytes).hexdigest()
    previous = st.session_state.get("yolo_result")
    if previous and previous["image_key"] != image_key:
        st.session_state.pop("yolo_result", None)

    try:
        # Decode the uploaded bytes at native dimensions. OpenCV's normal color
        # reader honors EXIF orientation; PIL RGB makes the model input explicit.
        decoded = cv2.imdecode(np.frombuffer(image_bytes, dtype=np.uint8), cv2.IMREAD_COLOR)
        if decoded is None:
            raise ValueError("The uploaded file is not a readable image.")
        image = Image.fromarray(cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB))
    except (OSError, ValueError, cv2.error) as exc:
        st.session_state.pop("yolo_result", None)
        st.error(f"Could not read this image: {exc}")
        return

    if st.button("Run YOLO detection", type="primary"):
        st.session_state.pop("yolo_result", None)
        try:
            with st.spinner("Running the original YOLO model…"):
                model, lock = load_model()
                with lock:
                    # This is the direct Ultralytics API call being tested.
                    result = model.predict(source=image, conf=0.25, verbose=False)[0]
                    rows = []
                    if result.boxes is not None:
                        for box in result.boxes:
                            coordinates = box.xyxy[0].cpu().tolist()
                            rows.append({
                                "Object": result.names[int(box.cls[0])],
                                "Confidence": float(box.conf[0]),
                                "x1": coordinates[0], "y1": coordinates[1],
                                "x2": coordinates[2], "y2": coordinates[3],
                            })
                    rows.sort(key=lambda row: row["Confidence"], reverse=True)
                    # Ultralytics plot() returns BGR; Streamlit expects RGB.
                    annotated = result.plot()[..., ::-1].copy()
                st.session_state["yolo_result"] = {
                    "image_key": image_key, "rows": rows, "annotated": annotated,
                }
        except Exception as exc:
            st.error(f"YOLO detection failed: {exc}")

    original_column, result_column = st.columns(2)
    with original_column:
        st.image(image, caption="Uploaded image", use_container_width=True)
    prediction = st.session_state.get("yolo_result")
    if prediction is None:
        return
    with result_column:
        st.image(prediction["annotated"], caption="Original YOLO detections", use_container_width=True)
    rows = prediction["rows"]
    if rows:
        label_column, confidence_column = st.columns(2)
        label_column.metric("Top prediction", rows[0]["Object"])
        confidence_column.metric("Confidence", f"{rows[0]['Confidence']:.1%}")
        st.dataframe(rows, hide_index=True, use_container_width=True)
        st.caption("Confidence ranges from 0 to 1. Bounding boxes use the uploaded image's pixel coordinates.")
    else:
        st.info("YOLO detected no objects above 25% confidence.")


if __name__ == "__main__":
    main()
