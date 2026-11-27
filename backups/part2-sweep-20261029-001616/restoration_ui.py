"""Separate Part 2 workspace: Java IPC, existing YOLO and existing metrics."""

import csv
import hashlib
import io
import json
import math
from pathlib import Path

import streamlit as st

from src.attack_metrics import calculate_attack_metrics
from src.java_restoration import OPERATIONS, process_image
from src.utils import load_image


ROOT = Path(__file__).resolve().parents[1]


def matching_object(predictions, source, clean_shape, output_shape):
    """Match the clean object by spatial overlap using the existing IoU rule."""
    from src.attack_evaluation import _intersection_over_union

    if source is None:
        return None
    sx, sy = output_shape[1] / clean_shape[1], output_shape[0] / clean_shape[0]
    x1, y1, x2, y2 = source["bbox"]
    box = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    candidate = max(predictions, key=lambda p: (_intersection_over_union(box, p["bbox"]), p["confidence"]), default=None)
    return candidate if candidate and _intersection_over_union(box, candidate["bbox"]) >= .3 else None


def recovery_assessment(clean, poisoned, filtered, clean_shape, output_shape, confidence):
    source = max(clean, key=lambda p: p["confidence"], default=None)
    before = matching_object(poisoned, source, clean_shape, output_shape)
    after = matching_object(filtered, source, clean_shape, output_shape)
    if source is None:
        status, eligible, recovered = "no_clean_detection", False, False
    elif source["confidence"] < confidence:
        status, eligible, recovered = "clean_below_recovery_confidence", False, False
    elif before and before["class_id"] == source["class_id"] and before["confidence"] >= confidence:
        status, eligible, recovered = "already_correct_before_filtering", False, False
    else:
        eligible = True
        recovered = bool(after and after["class_id"] == source["class_id"] and after["confidence"] >= confidence)
        status = "recovered" if recovered else "not_recovered"
    return {"status": status, "eligible": eligible, "recovered": recovered,
            "source": source, "before": before, "after": after,
            "minimum_confidence": confidence, "minimum_iou": .3}


def _json(value):
    # Strict JSON for future database import; identical images have infinite PSNR.
    if isinstance(value, dict):
        return {key: _json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _save_result(result):
    folder = ROOT / "data/restored"
    folder.mkdir(parents=True, exist_ok=True)
    name = result["log"]["run_id"]
    # UUID names and exclusive creation never replace uploads or earlier results.
    with (folder / f"{name}.png").open("xb") as output:
        output.write(result["download"])
    with (folder / f"{name}.json").open("x", encoding="utf-8") as output:
        json.dump(_json(result["log"]), output, indent=2, allow_nan=False)
    return name


def run_pipeline(poisoned_image, clean_image, poisoned_detection, clean_detection,
                 reference, alignment_log, operations, confidence, predict):
    result = process_image(poisoned_image, operations)
    detection = predict(result["image"])
    result.update(detection=detection)
    result["assessment"] = recovery_assessment(
        clean_detection["predictions"] if clean_detection else [], poisoned_detection["predictions"],
        detection["predictions"], clean_image.shape if clean_image is not None else poisoned_image.shape,
        poisoned_image.shape, confidence,
    ) if clean_image is not None else None
    result["metrics"] = calculate_attack_metrics(reference, result["image"]) if reference is not None and min(reference.shape[:2]) >= 7 else None
    result["log"].update({
        "detector": {"model": "yolov8n.pt", "confidence_threshold": .25, "service": "existing predict/detect_image"},
        "clean_reference_sha256": hashlib.sha256(_png(clean_image)).hexdigest() if clean_image is not None else None,
        "clean_reference_alignment": alignment_log,
        "clean_predictions": clean_detection["predictions"] if clean_detection else None,
        "poisoned_predictions": poisoned_detection["predictions"],
        "filtered_predictions": detection["predictions"],
        "recovery": result["assessment"], "metrics_to_clean": _json(result["metrics"]),
        "psnr_infinite": bool(result["metrics"] and math.isinf(result["metrics"]["psnr"])),
        "evaluation_sample_count": 1 if result["assessment"] and result["assessment"]["eligible"] else 0,
    })
    try:
        result["name"] = _save_result(result)
    except OSError as exc:
        result["name"] = result["log"]["run_id"]
        result["save_error"] = str(exc)
    return result


def _png(image):
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def _row(result):
    assessment = result["assessment"]
    after = assessment["after"] if assessment else None
    source = assessment["source"] if assessment else None
    metrics = result["metrics"]
    return {
        "Pipeline": " → ".join(item["operation"] for item in result["log"]["operations"]),
        "Parameters": json.dumps([item["parameters"] for item in result["log"]["operations"]]),
        "Clean label": source["label"] if source else None,
        "Matched filtered label": after["label"] if after else None,
        "Confidence": after["confidence"] if after else None,
        "Status": assessment["status"] if assessment else "clean_reference_required",
        "Eligible images": int(bool(assessment and assessment["eligible"])),
        "Recovery rate (%)": (100 if assessment["recovered"] else 0) if assessment and assessment["eligible"] else None,
        "SSIM to clean": metrics["ssim"] if metrics else None,
        "PSNR to clean (dB)": metrics["psnr"] if metrics else None,
        "Run ID": result["name"],
    }


def render_restoration(predict, display_detections):
    st.subheader("Defensive Restoration")
    st.caption("Java filtering with the existing YOLO detector. Upload a poisoned image and its matching clean original for recovery evaluation.")
    poisoned_upload = st.file_uploader("Poisoned image", type=["jpg", "jpeg", "png", "webp", "bmp"], key="restoration_poisoned")
    clean_upload = st.file_uploader("Matching clean original (required for recovery and SSIM)", type=["jpg", "jpeg", "png", "webp", "bmp"], key="restoration_clean")
    operations = st.multiselect("Operations in execution order", OPERATIONS, default=["gaussian"], key="restoration_operations")
    st.caption("Selection order is execution order. For contours, select Sobel or Laplacian, then opening, then closing. Edge maps are diagnostic outputs and may not restore YOLO detection.")
    settings = st.columns(3)
    kernel = settings[0].selectbox("Gaussian/median kernel size", [1, 3, 5, 7, 9, 11, 13, 15], index=1, key="restoration_kernel")
    sigma = settings[1].number_input("Gaussian sigma", min_value=.1, max_value=10., value=1., step=.1, key="restoration_sigma")
    morphology = settings[2].selectbox("Opening/closing kernel size", [1, 3, 5, 7, 9], index=1, key="restoration_morphology")
    confidence = st.slider("Minimum recovery confidence", min_value=.25, max_value=1., value=.25, step=.05, key="restoration_confidence")
    st.caption("Detection remains at 25%. The highest-confidence clean detection is the reference object; confirm its label is correct. Recovery requires that label on the matching object (IoU ≥ 0.30) at this confidence. An already-correct poisoned detection is excluded from recovery rate. Use the same scene and crop for both uploads.")
    apply = st.button("Apply Defensive Restoration", disabled=poisoned_upload is None or not operations, type="primary")
    sweep = st.button("Run parameter sweep", disabled=poisoned_upload is None or clean_upload is None)
    st.caption("Sweep: Gaussian kernels 3, 5, 7 × sigma 0.5, 1.0, 1.5; median windows 3, 5, 7 (12 pipelines). Rates use this one image pair, so each eligible result is 0% or 100%. Best point: recovered label first, then highest SSIM to clean. No recovery guarantee.")
    key = (hashlib.sha256(poisoned_upload.getvalue()).hexdigest() if poisoned_upload else None,
           hashlib.sha256(clean_upload.getvalue()).hexdigest() if clean_upload else None,
           tuple(operations), kernel, sigma, morphology, confidence)
    if st.session_state.get("restoration_key") != key:
        st.session_state.pop("restoration_results", None)
        st.session_state.pop("restoration_context", None)
        st.session_state["restoration_key"] = key
    if apply or sweep:
        st.session_state.pop("restoration_results", None)
        st.session_state.pop("restoration_context", None)
        try:
            with st.spinner("Running Java pipelines and existing YOLO detection..."):
                poisoned_image = load_image(poisoned_upload.getvalue())
                clean_image = load_image(clean_upload.getvalue()) if clean_upload else None
                poisoned_detection = predict(poisoned_image)
                clean_detection = predict(clean_image) if clean_image is not None else None
                reference, alignment_log = clean_image, None
                if clean_image is not None and clean_image.shape != poisoned_image.shape:
                    alignment = process_image(clean_image, [{"operation": "resize", "width": poisoned_image.shape[1], "height": poisoned_image.shape[0]}])
                    reference, alignment_log = alignment["image"], alignment["log"]
                pipelines = (
                    [[{"operation": "gaussian", "kernel_size": size, "sigma": value}] for size in (3, 5, 7) for value in (.5, 1., 1.5)]
                    + [[{"operation": "median", "kernel_size": size}] for size in (3, 5, 7)]
                ) if sweep else [[{"operation": name, "kernel_size": morphology if name in ("opening", "closing") else kernel, "sigma": sigma} for name in operations]]
                results = []
                progress = st.progress(0.)
                st.session_state["restoration_context"] = {"clean": clean_image, "poisoned": poisoned_image,
                    "clean_detection": clean_detection, "poisoned_detection": poisoned_detection, "sweep": sweep,
                    "aligned": alignment_log is not None}
                for index, pipeline in enumerate(pipelines):
                    result = run_pipeline(poisoned_image, clean_image, poisoned_detection, clean_detection,
                                          reference, alignment_log, pipeline, confidence, predict)
                    results.append(result)
                    # Keep completed runs reviewable even if a later pipeline fails.
                    st.session_state["restoration_results"] = results.copy()
                    progress.progress((index + 1) / len(pipelines))
                progress.empty()
        except Exception as exc:
            st.error(f"Defensive Restoration could not complete: {exc}")
    results = st.session_state.get("restoration_results", [])
    if not results:
        return
    context = st.session_state["restoration_context"]
    if context["aligned"]:
        st.info("For SSIM/PSNR only, Java bilinear resizing aligned the clean reference to the poisoned image dimensions. Clean YOLO detection uses its original pixels. Reference alignment is recorded in the log.")
    rows = [_row(result) for result in results]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    eligible = [result for result in results if result["assessment"] and result["assessment"]["eligible"] and result["metrics"]]
    if context["sweep"] and eligible:
        best = max(eligible, key=lambda result: (result["assessment"]["recovered"], result["metrics"]["ssim"]))
        if best["assessment"]["recovered"]:
            st.success(f"Best measured operating point: {_row(best)['Pipeline']} {_row(best)['Parameters']} (SSIM {best['metrics']['ssim']:.4f}). Single-pair result.")
        else:
            st.warning("None of the tested parameters recovered the matching clean label. No successful operating point was found.")
    report = {"schema_version": 1, "sample_pairs": int(context["clean"] is not None), "runs": [result["log"] for result in results]}
    st.download_button("Download filter logs (JSON)", json.dumps(_json(report), indent=2, allow_nan=False), "mdip_restoration_logs.json", "application/json")
    csv_buffer = io.StringIO()
    writer = csv.DictWriter(csv_buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    st.download_button("Download recovery table (CSV)", csv_buffer.getvalue(), "mdip_recovery.csv", "text/csv")
    for result in results:
        with st.expander(f"Comparison: {_row(result)['Pipeline']} — {result['name']}", expanded=len(results) == 1):
            columns = st.columns(3)
            for column, title, image, detection in (
                (columns[0], "Clean", context["clean"], context["clean_detection"]),
                (columns[1], "Poisoned", context["poisoned"], context["poisoned_detection"]),
                (columns[2], "Filtered", result["image"], result["detection"]),
            ):
                with column:
                    st.markdown(f"**{title}**")
                    if image is None:
                        st.info("Upload a matching clean original for evaluation.")
                    else:
                        st.image(image, caption=title, use_container_width=True)
                        st.image(detection["annotated"], caption=f"{title}: YOLO detections", use_container_width=True)
                        display_detections(detection["predictions"])
            st.download_button("Download filtered PNG", result["download"], f"mdip_restored_{result['name']}.png", "image/png", key=f"download_{result['name']}")
            if "save_error" in result:
                st.warning(f"Could not save output locally: {result['save_error']}. Downloads remain available.")
            else:
                st.caption(f"Saved PNG and JSON log in data/restored/{result['name']}.*")
            st.json(_json(result["log"]))
