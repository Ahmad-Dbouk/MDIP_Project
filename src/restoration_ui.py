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
SWEEP_PIPELINES = (
    [[{"operation": "gaussian", "kernel_size": size, "sigma": sigma}]
     for size in (3, 5, 7, 9) for sigma in (.5, 1., 1.5, 2.)]
    + [[{"operation": "median", "kernel_size": size}] for size in (3, 5, 7, 9, 11, 15)]
)


def object_candidates(predictions, source, clean_shape, output_shape):
    """Keep spatial correspondence separate from class/confidence judgments."""
    from src.attack_evaluation import _intersection_over_union

    if source is None:
        return []
    sx, sy = output_shape[1] / clean_shape[1], output_shape[0] / clean_shape[0]
    x1, y1, x2, y2 = source["bbox"]
    box = [x1 * sx, y1 * sy, x2 * sx, y2 * sy]
    return [dict(prediction, reference_iou=_intersection_over_union(box, prediction["bbox"]))
            for prediction in predictions if _intersection_over_union(box, prediction["bbox"]) >= .3]


def strongest_object(predictions, source, clean_shape, output_shape):
    candidates = object_candidates(predictions, source, clean_shape, output_shape)
    return max(candidates, key=lambda item: (item["confidence"], item["reference_iou"]), default=None)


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
    before = strongest_object(poisoned, source, clean_shape, output_shape)
    after = strongest_object(filtered, source, clean_shape, output_shape)
    candidates = object_candidates(filtered, source, clean_shape, output_shape)
    correct = max((item for item in candidates if item["class_id"] == source["class_id"]),
                  key=lambda item: item["confidence"], default=None) if source else None
    conflicts = [item for item in candidates if source and item["class_id"] != source["class_id"]]
    if source is None:
        status, eligible, recovered = "no_clean_detection", False, False
    elif source["confidence"] < confidence:
        status, eligible, recovered = "clean_below_recovery_confidence", False, False
    elif (before and before["class_id"] == source["class_id"] and before["confidence"] >= confidence
          and all(item["class_id"] == source["class_id"] or item["confidence"] < before["confidence"]
                  for item in object_candidates(poisoned, source, clean_shape, output_shape))):
        status, eligible, recovered = "already_correct_before_filtering", False, False
    else:
        eligible = True
        recovered = bool(correct and correct["confidence"] >= confidence
                         and all(item["confidence"] < correct["confidence"] for item in conflicts))
        status = "recovered" if recovered else (
            "conflicting_predictions" if correct and correct["confidence"] >= confidence else "not_recovered")
    return {"status": status, "eligible": eligible, "recovered": recovered,
            "source": source, "before": before, "after": after,
            "minimum_confidence": confidence, "minimum_iou": .3,
            "correct_label_candidate": correct, "overlapping_filtered_detections": candidates,
            "rule": "clean label must meet confidence and outrank every different label overlapping the reference at IoU >= 0.30"}


def verify_clean_reference(poisoned_image, clean_image, confirmed):
    """Check prior exact RGB identities; otherwise record explicit user verification."""
    clean_hash = hashlib.sha256(_png(clean_image)).hexdigest()
    input_hash = hashlib.sha256(_png(poisoned_image)).hexdigest()
    known_hashes = set()
    for path in (ROOT / "data/restored").glob("*.json"):
        try:
            log = json.loads(path.read_text(encoding="utf-8"))
            if log.get("input_sha256") == input_hash and log.get("clean_reference_sha256"):
                known_hashes.add(log["clean_reference_sha256"])
        except (OSError, ValueError):
            continue
    matched = clean_hash in known_hashes
    verified = bool(confirmed and (matched or not known_hashes))
    return {"verified": verified, "user_confirmed": bool(confirmed), "clean_sha256": clean_hash,
            "poisoned_sha256": input_hash, "prior_log_hash_match": matched,
            "known_clean_hashes": sorted(known_hashes),
            "method": "prior_log_hash_and_user_confirmation" if matched else "user_confirmation_only"}


def _save_reference(image):
    png = _png(image)
    digest = hashlib.sha256(png).hexdigest()
    path = ROOT / "data/restored/references" / f"{digest}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("xb") as output:
            output.write(png)
    except FileExistsError:
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError("Stored reference hash mismatch; existing file was left untouched.")
    return {"sha256": digest, "path": path.relative_to(ROOT).as_posix()}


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
                 reference, alignment_log, operations, confidence, predict,
                 verification=None, reference_detection=None):
    result = process_image(poisoned_image, operations)
    detection = predict(result["image"])
    result.update(detection=detection)
    verified = bool(clean_image is not None and verification and verification["verified"])
    result["assessment"] = recovery_assessment(
        clean_detection["predictions"] if clean_detection else [], poisoned_detection["predictions"],
        detection["predictions"], clean_image.shape if clean_image is not None else poisoned_image.shape,
        poisoned_image.shape, confidence,
    ) if verified else None
    result["metrics"] = calculate_attack_metrics(reference, result["image"]) if verified and reference is not None and min(reference.shape[:2]) >= 7 else None
    source = result["assessment"]["source"] if result["assessment"] else None
    resized_match = strongest_object(reference_detection["predictions"], source, clean_image.shape,
                                     poisoned_image.shape) if source and reference_detection else None
    baseline_stable = bool(resized_match and resized_match["class_id"] == source["class_id"]
                           and resized_match["confidence"] >= confidence) if source and reference_detection else None
    result["log"].update({
        "detector": {"model": "yolov8n.pt", "confidence_threshold": .25, "service": "existing predict/detect_image"},
        "clean_reference_sha256": hashlib.sha256(_png(clean_image)).hexdigest() if clean_image is not None else None,
        "clean_reference_alignment": alignment_log,
        "clean_verification": verification,
        "aligned_clean_predictions": reference_detection["predictions"] if reference_detection else None,
        "baseline_stable_at_processing_size": baseline_stable,
        "evaluation_version": "dominant-overlapping-label-v2",
        "clean_predictions": clean_detection["predictions"] if clean_detection else None,
        "poisoned_predictions": poisoned_detection["predictions"],
        "filtered_predictions": detection["predictions"],
        "recovery": result["assessment"], "metrics_to_clean": _json(result["metrics"]),
        "psnr_infinite": bool(result["metrics"] and math.isinf(result["metrics"]["psnr"])),
        "evaluation_sample_count": 1 if result["assessment"] and result["assessment"]["eligible"] else 0,
    })
    try:
        result["log"]["input_image"] = _save_reference(poisoned_image)
        if verified:
            result["log"]["clean_image"] = _save_reference(clean_image)
            result["log"]["metric_reference_image"] = _save_reference(reference)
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
        "Top detection": result["detection"]["predictions"][0]["label"] if result["detection"]["predictions"] else None,
        "Top confidence": result["detection"]["predictions"][0]["confidence"] if result["detection"]["predictions"] else None,
        "All detections": "; ".join(f"{item['label']} {item['confidence']:.1%}" for item in result["detection"]["predictions"]),
        "Reference IoU": after["reference_iou"] if after else None,
        "Recovery success": assessment["recovered"] if assessment and assessment["eligible"] else None,
        "Clean baseline stable at processing size": result["log"].get("baseline_stable_at_processing_size"),
        "Status": assessment["status"] if assessment else "verified_clean_reference_required",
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
    clean_preview = None
    confirmed = False
    if clean_upload is not None:
        clean_key = hashlib.sha256(clean_upload.getvalue()).hexdigest()
        try:
            cached = st.session_state.get("restoration_clean_preview")
            if cached is None or cached["key"] != clean_key:
                with st.spinner("Verifying the clean YOLO baseline..."):
                    clean_pixels = load_image(clean_upload.getvalue())
                    cached = {"key": clean_key, "image": clean_pixels, "detection": predict(clean_pixels)}
                    st.session_state["restoration_clean_preview"] = cached
            clean_preview = cached
            with st.expander("Verify clean original and baseline", expanded=True):
                st.image(cached["detection"]["annotated"], caption="Clean original: genuine YOLO detections", use_container_width=True)
                display_detections(cached["detection"]["predictions"])
                st.caption(f"Decoded RGB PNG SHA-256: {hashlib.sha256(_png(cached['image'])).hexdigest()}")
                if cached["detection"]["predictions"]:
                    source = max(cached["detection"]["predictions"], key=lambda item: item["confidence"])
                    pair_key = hashlib.sha256(poisoned_upload.getvalue()).hexdigest() if poisoned_upload else "none"
                    confirmed = st.checkbox(
                        f"I confirm this is the exact clean original and its reference label {source['label']} ({source['confidence']:.1%}) is correct.",
                        key=f"restoration_verified_{clean_key}_{pair_key}",
                    )
                else:
                    st.warning("No clean reference object was detected. Recovery cannot be verified.")
        except Exception as exc:
            st.error(f"Could not verify the clean original: {exc}")
    operations = st.multiselect("Operations in execution order", OPERATIONS, default=["gaussian"], key="restoration_operations")
    st.caption("Selection order is execution order. For contours, select Sobel or Laplacian, then opening, then closing. Edge maps are diagnostic outputs and may not restore YOLO detection.")
    settings = st.columns(3)
    kernel = settings[0].selectbox("Gaussian/median kernel size", [1, 3, 5, 7, 9, 11, 13, 15], index=1, key="restoration_kernel")
    sigma = settings[1].number_input("Gaussian sigma", min_value=.1, max_value=10., value=1., step=.1, key="restoration_sigma")
    morphology = settings[2].selectbox("Opening/closing kernel size", [1, 3, 5, 7, 9], index=1, key="restoration_morphology")
    confidence = st.slider("Minimum recovery confidence", min_value=.25, max_value=1., value=.25, step=.05, key="restoration_confidence")
    st.caption("Detection and NMS settings stay unchanged. Recovery requires the verified clean label to outrank every different label overlapping the original object at IoU ≥ 0.30, and meet this confidence. All genuine detections remain visible. An already-correct input is excluded from recovery rate.")
    apply = st.button("Apply Defensive Restoration", disabled=poisoned_upload is None or not operations or (clean_upload is not None and not confirmed), type="primary")
    sweep = st.button("Run parameter sweep", disabled=poisoned_upload is None or not confirmed)
    st.caption("Automatic sweep: Gaussian kernels 3, 5, 7, 9 × sigma 0.5, 1.0, 1.5, 2.0; median windows 3, 5, 7, 9, 11, 15 (22 pipelines). Each eligible row uses one image pair (0% or 100%). Best point: genuine recovery, then highest SSIM. No recovery guarantee.")
    key = (hashlib.sha256(poisoned_upload.getvalue()).hexdigest() if poisoned_upload else None,
           hashlib.sha256(clean_upload.getvalue()).hexdigest() if clean_upload else None,
           tuple(operations), kernel, sigma, morphology, confidence, confirmed, "dominant-overlapping-label-v2")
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
                clean_image = clean_preview["image"] if clean_preview else None
                poisoned_detection = predict(poisoned_image)
                clean_detection = clean_preview["detection"] if clean_preview else None
                verification = verify_clean_reference(poisoned_image, clean_image, confirmed) if clean_image is not None else None
                if verification and not verification["verified"]:
                    st.error("This clean image does not match the original-image hashes in earlier logs for this input. Upload the exact original; recovery and SSIM were not evaluated.")
                    return
                reference, alignment_log = clean_image, None
                reference_detection = clean_detection
                if clean_image is not None and clean_image.shape != poisoned_image.shape:
                    alignment = process_image(clean_image, [{"operation": "resize", "width": poisoned_image.shape[1], "height": poisoned_image.shape[0]}])
                    reference, alignment_log = alignment["image"], alignment["log"]
                    reference_detection = predict(reference)
                pipelines = SWEEP_PIPELINES if sweep else [[{"operation": name, "kernel_size": morphology if name in ("opening", "closing") else kernel, "sigma": sigma} for name in operations]]
                results = []
                progress = st.progress(0.)
                st.session_state["restoration_context"] = {"clean": clean_image, "poisoned": poisoned_image,
                    "clean_detection": clean_detection, "poisoned_detection": poisoned_detection, "sweep": sweep,
                    "aligned": alignment_log is not None, "verification": verification,
                    "reference_detection": reference_detection}
                for index, pipeline in enumerate(pipelines):
                    result = run_pipeline(poisoned_image, clean_image, poisoned_detection, clean_detection,
                                          reference, alignment_log, pipeline, confidence, predict,
                                          verification=verification, reference_detection=reference_detection)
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
        st.info("Java bilinear resizing aligned the verified clean reference for SSIM/PSNR. Native clean detection and a separate detection of the aligned clean image are both retained, so resize effects can be inspected.")
    if context.get("verification"):
        st.caption("Clean verification: " + context["verification"]["method"] + ". This confirms the supplied baseline; it is not automatic proof of attack provenance.")
    if any(result["log"].get("baseline_stable_at_processing_size") is False for result in results):
        st.warning("Resizing the clean original already changes its dominant object label or lowers it below the recovery confidence. Recovery below is relative to the verified native clean label; the original error cannot be attributed solely to poisoning.")
        with st.expander("Clean baseline at processing size: all detections"):
            st.image(context["reference_detection"]["annotated"], use_container_width=True)
            display_detections(context["reference_detection"]["predictions"])
    rows = [_row(result) for result in results]
    st.dataframe(rows, hide_index=True, use_container_width=True)
    eligible = [result for result in results if result["assessment"] and result["assessment"]["eligible"] and result["metrics"]]
    if context["sweep"] and eligible:
        best = max(eligible, key=lambda result: (result["assessment"]["recovered"], result["metrics"]["ssim"]))
        if best["assessment"]["recovered"]:
            st.success(f"Best measured operating point: {_row(best)['Pipeline']} {_row(best)['Parameters']} (SSIM {best['metrics']['ssim']:.4f}). Single-pair result.")
        else:
            st.warning("None of the tested parameters recovered the matching clean label. No successful operating point was found.")
    elif context["sweep"]:
        st.info("No eligible recovery comparison is available. Check clean baseline confidence and whether the input was already correctly detected.")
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
