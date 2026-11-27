"""Streamlit interface for MDIP. Run with: streamlit run app.py."""

import hashlib
import io
import logging
import math
from pathlib import Path
from threading import RLock
from uuid import uuid4

from PIL import Image
import streamlit as st

from src.attack_metrics import calculate_attack_metrics
from src.attack_evaluation import evaluate_attack
from src.detector import detect_image, load_detector
from src.targeted_attack import prepare_attack_image, targeted_attack
from src.utils import difference_map, format_yolo_predictions, load_image, save_image


PROJECT_ROOT = Path(__file__).resolve().parent
CONFIDENCE_THRESHOLD = 0.25
EPSILONS = {
    "2/255": 2 / 255,
    "4/255": 4 / 255,
    "8/255": 8 / 255,
    "16/255": 16 / 255,
    "32/255": 32 / 255
}
LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def get_detection_model(pipeline_version="rgb-native-v2"):
    """Cache the model and serialize access across Streamlit sessions."""
    return load_detector(), RLock()


@st.cache_resource(show_spinner=False)
def get_attack_model(pipeline_version="rgb-native-v2"):
    # YOLO prediction can fuse/freeze its model. Keep gradients on a separate copy.
    return load_detector(), RLock()


def predict(image, model, lock):
    """Convert model-specific outputs into UI data and an RGB annotation."""
    with lock:
        results = detect_image(image, model, confidence=CONFIDENCE_THRESHOLD)
        predictions = format_yolo_predictions(results)
        # YOLO's plotted NumPy image uses OpenCV's BGR channel order.
        annotated = results[0].plot()[..., ::-1].copy() if results else image.copy()
    return {"predictions": predictions, "annotated": annotated}


def top_prediction(predictions):
    return predictions[0] if predictions else None


def display_prediction(title, prediction):
    st.metric(title, prediction["label"] if prediction else "No detection")
    st.caption(
        f"Confidence: {prediction['confidence']:.1%}"
        if prediction else f"No object above {CONFIDENCE_THRESHOLD:.0%} confidence."
    )


def display_detections(predictions):
    if not predictions:
        st.info("No objects detected above the 25% confidence threshold.")
        return
    rows = [
        {
            "Object": item["label"],
            "Confidence": f"{item['confidence']:.1%}",
            "Bounding box (x1, y1, x2, y2)": ", ".join(
                f"{coordinate:.1f}" for coordinate in item["bbox"]
            ),
        }
        for item in predictions
    ]
    st.dataframe(rows, hide_index=True, use_container_width=True)


def png_bytes(image):
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def generate_attack(baseline, target_id, epsilon, model, lock):
    """Orchestrate existing backend functions without duplicating the attack."""
    source = top_prediction(baseline["predictions"])
    if source is None:
        raise ValueError("An original detection is needed to select the source class.")
    attack_model, attack_lock = get_attack_model()
    with attack_lock:
        poisoned = targeted_attack(
            baseline["reference"], model=attack_model, target_class_id=target_id,
            epsilon=epsilon, source_class_id=source["class_id"],
        )
    # Evaluate the exact PNG pixels that the user will download and reupload.
    download = png_bytes(poisoned)
    result = predict(load_image(download), model, lock)
    result["poisoned"] = poisoned
    result["metrics"] = calculate_attack_metrics(baseline["reference"], poisoned)
    result["difference"] = difference_map(baseline["reference"], poisoned)
    result["assessment"] = evaluate_attack(
        baseline["predictions"], baseline["reference_detection"]["predictions"],
        result["predictions"], baseline["original"].shape, target_id,
    )
    result["success"] = result["assessment"]["success"]
    # PNG preserves the measured pixels. Unique names avoid overwriting experiments.
    result["filename"] = f"mdip_{uuid4().hex}_target_{target_id}.png"
    result["download"] = download
    try:
        result["saved_path"] = save_image(
            poisoned, PROJECT_ROOT / "data" / "poisoned" / result["filename"]
        )
    except (OSError, ValueError) as exc:
        # A read-only output folder should not discard the computed result.
        LOGGER.exception("Could not save the generated image")
        result["save_error"] = str(exc)
    return result


def render_original(baseline):
    st.subheader("1. Original Image")
    image_column, detection_column = st.columns(2)
    with image_column:
        st.image(baseline["original"], caption="Uploaded image", use_container_width=True)
    with detection_column:
        display_prediction("Original prediction", top_prediction(baseline["predictions"]))
        display_detections(baseline["predictions"])
        st.caption("Normal YOLO detection on the uploaded image. Boxes use its original pixel coordinates.")
        with st.expander("Show detected bounding boxes", expanded=True):
            st.image(baseline["annotated"], use_container_width=True)


def render_attack(result, baseline, target_label):
    image_column, detail_column = st.columns(2)
    with image_column:
        st.image(result["poisoned"], caption="Poisoned image", use_container_width=True)
    with detail_column:
        display_prediction("Original prediction", top_prediction(baseline["predictions"]))
        assessment = result["assessment"]
        display_prediction("Attacked object prediction", assessment["attacked"])
        if assessment["status"] == "target_reached":
            st.success(f"Attack success: the original object is now labeled {target_label}.")
        elif assessment["status"] == "label_changed":
            st.warning("The object's label changed, but it did not become the selected target class.")
        elif assessment["status"] == "not_detected":
            st.warning("No matching object was detected. This is a missed detection, not a wrong label.")
        elif assessment["status"] == "baseline_changed":
            st.warning("Resizing changed the original detection. A label change cannot be attributed to this attack.")
        else:
            st.warning("Attack failed: YOLO still gives the original object the same label.")
        st.download_button(
            "Download poisoned image", data=result["download"],
            file_name=result["filename"], mime="image/png", use_container_width=True,
        )
        if "saved_path" in result:
            st.caption(f"Saved to data/poisoned/{result['filename']}")
        if "save_error" in result:
            st.warning(f"Image could not be saved locally: {result['save_error']}. Use the download button.")
        st.info("To verify: download this PNG, choose Detection in the sidebar, and upload the downloaded file.")
    with st.expander("Poisoned image detections"):
        display_detections(result["predictions"])
        st.image(result["annotated"], use_container_width=True)


def render_metrics(result, epsilon_label):
    st.subheader("3. Metrics")
    epsilon_column, psnr_column, ssim_column = st.columns(3)
    epsilon_column.metric("Epsilon", epsilon_label)
    psnr = result["metrics"]["psnr"]
    psnr_column.metric("PSNR", "∞ dB" if math.isinf(psnr) else f"{psnr:.2f} dB")
    ssim_column.metric("SSIM", f"{result['metrics']['ssim']:.4f}")
    st.caption("Metrics compare the uncompressed poisoned image with the 640 × 640 original used by the attack.")


def render_comparison(baseline, result):
    st.subheader("4. Comparison")
    original_column, poisoned_column, difference_column = st.columns(3)
    with original_column:
        st.markdown("**Original at attack size**")
        st.image(baseline["reference"], use_container_width=True)
        display_prediction("Original label", top_prediction(baseline["reference_detection"]["predictions"]))
    with poisoned_column:
        st.markdown("**Poisoned**")
        st.image(result["poisoned"], use_container_width=True)
        display_prediction("Poisoned object label", result["assessment"]["attacked"])
    with difference_column:
        st.markdown("**Difference map**")
        st.image(result["difference"], use_container_width=True)
        st.caption("Absolute RGB pixel difference amplified 10× for visibility.")


def render_detection(model, lock):
    """Run ordinary YOLO on any uploaded file, with no attack-dependent rules."""
    st.subheader("Detection")
    st.caption("Upload an original or poisoned image. Both use the same YOLO model and 25% confidence threshold.")
    uploaded = st.file_uploader(
        "Upload image for detection", type=["jpg", "jpeg", "png", "webp", "bmp"],
        key="detection_upload",
    )
    if uploaded is None:
        st.session_state.pop("detection_result", None)
        st.info("Choose an image to run normal detection. To create a poisoned image, select Generate attack in the sidebar.")
        return
    image_bytes = uploaded.getvalue()
    image_key = hashlib.sha256(b"rgb-native-v2" + image_bytes).hexdigest()
    detection = st.session_state.get("detection_result")
    if detection is None or detection["image_key"] != image_key:
        st.session_state.pop("detection_result", None)
        try:
            with st.spinner("Running YOLO detection…"):
                image = load_image(image_bytes)
                detection = predict(image, model, lock)
                detection.update(image=image, image_key=image_key)
                st.session_state["detection_result"] = detection
        except Exception as exc:
            LOGGER.exception("Could not detect objects in upload")
            st.error(f"Could not analyze this image: {exc}")
            return
    original_column, detected_column = st.columns(2)
    with original_column:
        st.image(detection["image"], caption="Uploaded image", use_container_width=True)
    with detected_column:
        st.image(detection["annotated"], caption="YOLO detections", use_container_width=True)
    display_prediction("Prediction", top_prediction(detection["predictions"]))
    display_detections(detection["predictions"])
    st.caption("Bounding boxes are in the uploaded image's pixel coordinates.")


def render_pending_sections(epsilon_label):
    st.subheader("3. Metrics")
    columns = st.columns(3)
    for column, label, value in zip(columns, ("Epsilon", "PSNR", "SSIM"), (epsilon_label, "—", "—")):
        column.metric(label, value)
    st.subheader("4. Comparison")
    st.info("Generate an adversarial image to view the metrics and side-by-side comparison.")


def main():
    st.set_page_config(page_title="MDIP | Image Poisoning & Defense", page_icon="🛡️", layout="wide")
    st.title("MDIP - Adversarial Image Poisoning & Defense Tool")
    st.caption("Run normal detection, generate a targeted adversarial image, and verify the downloaded result.")

    with st.sidebar:
        st.header("Workspace")
        workspace = st.radio("Choose a view", ["Detection", "Generate attack", "Defensive Restoration"], key="workspace")
        st.caption("Model: YOLOv8n · Detection threshold: 25%")
    try:
        with st.spinner("Loading YOLOv8…"):
            model, lock = get_detection_model()
    except Exception as exc:
        LOGGER.exception("Could not load YOLO")
        st.error(f"Could not load YOLOv8: {exc}")
        st.info("Install requirements.txt and place yolov8n.pt in the project root, then rerun.")
        return

    if workspace == "Detection":
        render_detection(model, lock)
        return

    if workspace == "Defensive Restoration":
        from src.restoration_ui import render_restoration

        render_restoration(lambda image: predict(image, model, lock), display_detections)
        return

    names = model.names
    class_ids = sorted(names) if isinstance(names, dict) else list(range(len(names)))
    default_target = next((index for index, class_id in enumerate(class_ids) if names[class_id] == "truck"), 0)
    with st.sidebar:
        st.header("Experiment settings")
        uploaded = st.file_uploader(
            "Upload original image", type=["jpg", "jpeg", "png", "webp", "bmp"], key="attack_upload"
        )
        target_id = st.selectbox(
            "Select target attack class", class_ids, index=default_target,
            format_func=lambda class_id: names[class_id], key="target_class",
        )
        epsilon_label = st.selectbox("Choose epsilon", list(EPSILONS), index=2, key="epsilon")
        st.divider()
        st.caption("Attack size: 640 × 640 · Targeted PGD · 10 steps")

    if uploaded is None:
        for key in ("baseline", "attack_result", "attack_key"):
            st.session_state.pop(key, None)
        st.subheader("1. Original Image")
        st.info("Upload an image in the sidebar to begin. YOLO detection runs automatically.")
        st.subheader("2. Attack")
        st.button("Generate Adversarial Image", type="primary", disabled=True)
        render_pending_sections(epsilon_label)
        return

    image_bytes = uploaded.getvalue()
    image_key = hashlib.sha256(b"rgb-native-v2" + image_bytes).hexdigest()
    baseline = st.session_state.get("baseline")
    if baseline is None or baseline["image_key"] != image_key:
        # Never show results from a previous upload if loading/detection fails.
        st.session_state.pop("baseline", None)
        st.session_state.pop("attack_result", None)
        try:
            with st.spinner("Reading image and running YOLO detection…"):
                original = load_image(image_bytes)
                reference = prepare_attack_image(original)
                # Normal detection uses the native upload; only the attack resizes.
                baseline = predict(original, model, lock)
                baseline["reference_detection"] = predict(reference, model, lock)
                baseline.update(original=original, reference=reference, image_key=image_key)
                st.session_state["baseline"] = baseline
        except Exception as exc:
            LOGGER.exception("Could not analyze upload")
            st.error(f"Could not analyze this image: {exc}")
            st.info("Try a valid PNG, JPEG, WebP, or BMP image.")
            return

    # Changing any input invalidates the old experiment, including its metrics.
    attack_key = (image_key, target_id, epsilon_label)
    if st.session_state.get("attack_key") != attack_key:
        st.session_state.pop("attack_result", None)
        st.session_state["attack_key"] = attack_key

    render_original(baseline)
    st.divider()
    st.subheader("2. Attack")
    st.caption(
        "The source is the original image's highest-confidence object. The attack tries to "
        "change its label to your selected target. Success requires a matching detection "
        "with that target label (bounding-box overlap of at least 30%). Some images resist the attack."
    )
    source = top_prediction(baseline["predictions"])
    can_attack = source is not None and source["class_id"] != target_id
    if source is None:
        st.info("No source object was detected. Upload an image with a detectable object to run a targeted attack.")
    elif source["class_id"] == target_id:
        st.info("The original top detection already matches the target. Select a different target class.")
    if st.button("Generate Adversarial Image", type="primary", disabled=not can_attack):
        st.session_state.pop("attack_result", None)
        try:
            with st.spinner("Generating the targeted attack and evaluating predictions…"):
                st.session_state["attack_result"] = generate_attack(
                    baseline, target_id, EPSILONS[epsilon_label], model, lock
                )
        except Exception as exc:
            LOGGER.exception("Targeted attack failed")
            st.error(f"Could not generate the adversarial image: {exc}")

    result = st.session_state.get("attack_result")
    if result is None:
        render_pending_sections(epsilon_label)
        return
    render_attack(result, baseline, names[target_id])
    st.divider()
    render_metrics(result, epsilon_label)
    st.divider()
    render_comparison(baseline, result)


if __name__ == "__main__":
    main()
