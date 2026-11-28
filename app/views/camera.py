"""Camera capture workflows: still capture (stable) and live detection (opt-in)."""

from __future__ import annotations

import time

import streamlit as st

from app.components.detection_results import (
    detection_table,
    face_gallery,
    inference_error_notice,
    model_missing_notice,
    no_faces_notice,
    result_summary,
    run_details,
)
from app.components.image_preview import comparison, download_controls
from app.core.detector import build_detector
from app.core.errors import FaceDetectorError
from app.core.image_processing import resize_for_display
from app.core.logging_config import get_logger
from app.core.model_loader import ModelState
from app.core.validation import validate_image
from app.ui.state import clear_flow, get_result, get_settings, loaded_model, store_result
from app.ui.theme import empty_state, page_header, section_header, status_chip
from app.ui.workflow import run_detection

logger = get_logger("views.camera")


def _capture_still(state: ModelState) -> None:
    section_header(
        "Capture a photo",
        "Take a picture with your device camera. Nothing is recorded until you run detection.",
    )
    shot = st.camera_input("Camera", key="camera_input", label_visibility="collapsed")

    if shot is None:
        if get_result("camera") is None:
            empty_state(
                "◎",
                "Camera ready",
                "Grant camera access, frame your subject and take a photo. You can retake it as often as you like.",
            )
        return

    signature = f"{getattr(shot, 'name', 'capture')}:{getattr(shot, 'size', 0)}"
    if st.session_state.get("_camera_signature") != signature:
        st.session_state["_camera_signature"] = signature
        st.session_state.pop("camera_result", None)
        st.session_state.pop("camera_image_meta", None)

    try:
        validated = validate_image(
            shot.getvalue(),
            source_name="camera-capture.jpg",
            declared_mime="image/jpeg",
        )
    except FaceDetectorError as exc:
        st.error(exc.message)
        return

    left, right = st.columns([1, 1], gap="medium")
    with left:
        st.markdown('<div class="fd-panel-title">Captured photo</div>', unsafe_allow_html=True)
        st.image(resize_for_display(validated.image, 1100), use_container_width=True)
        st.caption(f"{validated.resolution_label} px · processed locally")

    result = get_result("camera")

    with right:
        if result is None:
            st.markdown('<div class="fd-panel-title">Run detection</div>', unsafe_allow_html=True)
            previous = get_settings()
            st.caption(
                f"Confidence {previous.confidence:.2f} · IoU {previous.iou:.2f} · "
                f"inference size {previous.imgsz}px — adjust these in Settings."
            )
            run = st.button(
                "Detect faces",
                type="primary",
                use_container_width=True,
                disabled=not state.available,
                key="camera_detect",
            )
            if not state.available:
                st.caption("Detection is disabled until a valid model is installed.")
            if run:
                with st.spinner("Analysing photo…"):
                    detected, error = run_detection(
                        validated.image,
                        source_label="Camera",
                        image_name="camera-capture.jpg",
                    )
                if error:
                    inference_error_notice(error)
                elif detected is not None:
                    store_result("camera", detected, "camera-capture.jpg")
                    st.rerun()
        else:
            st.markdown('<div class="fd-panel-title">Detected</div>', unsafe_allow_html=True)
            if result.annotated_image is not None:
                st.image(resize_for_display(result.annotated_image, 1100), use_container_width=True)
            st.caption(f"{result.count_label} · mean confidence {result.mean_confidence_percent:.1f}%")
            retake = st.button("Retake photo", use_container_width=True, key="camera_retake")
            if retake:
                clear_flow("camera")
                st.session_state.pop("_camera_signature", None)
                st.rerun()

    if result is not None:
        st.write("")
        result_summary(result)
        if not result.has_faces:
            no_faces_notice(result)
        st.write("")
        if result.annotated_image is not None:
            download_controls(
                result.annotated_image,
                filename_stem="camera-detected",
                key_prefix="camera_dl",
            )
        st.write("")
        comparison(validated.image, result.annotated_image, labels=("Captured photo", "Detected"))
        detection_table(result)
        face_gallery(validated.image, result)
        run_details(result)


def _live_detection(state: ModelState) -> None:
    section_header(
        "Live detection",
        "Experimental: analyses frames from your webcam in the browser. Streamlit re-runs the script "
        "for every frame, so expect a lower frame rate than still capture.",
    )
    st.markdown(
        status_chip("Live mode · experimental", "warning")
        + " "
        + status_chip("Frames are not stored", "neutral", dot=False),
        unsafe_allow_html=True,
    )
    st.caption(
        "Live frames are processed in memory only and are never added to history. "
        "Use still capture when you need a downloadable annotated image."
    )

    frame = st.camera_input("Live camera", key="camera_live", label_visibility="collapsed")
    if frame is None:
        empty_state(
            "▷",
            "Waiting for camera",
            "Enable the camera to stream frames. Each frame is analysed with the current thresholds.",
        )
        return

    if not state.available:
        st.caption("Detection is disabled until a valid model is installed.")
        return

    try:
        validated = validate_image(frame.getvalue(), source_name="live-frame.jpg", declared_mime="image/jpeg")
    except FaceDetectorError as exc:
        st.error(exc.message)
        return

    loaded = loaded_model(load=True)
    if loaded is None:
        st.error("The detection model is not available.")
        return

    current = get_settings()
    started = time.perf_counter()
    try:
        detector = build_detector(loaded, current.to_options())
        result = detector.detect(validated.image, source_label="Camera (live)")
    except FaceDetectorError as exc:
        st.error(exc.message)
        return

    elapsed_ms = (time.perf_counter() - started) * 1000
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown('<div class="fd-panel-title">Frame</div>', unsafe_allow_html=True)
        st.image(resize_for_display(validated.image, 900), use_container_width=True)
    with right:
        st.markdown('<div class="fd-panel-title">Analysed</div>', unsafe_allow_html=True)
        if result.annotated_image is not None:
            st.image(resize_for_display(result.annotated_image, 900), use_container_width=True)
    st.markdown(
        f'<div class="fd-metrics">'
        f'<div class="fd-metric"><div class="fd-metric-label">Faces</div>'
        f'<div class="fd-metric-value">{result.count}</div></div>'
        f'<div class="fd-metric"><div class="fd-metric-label">Mean confidence</div>'
        f'<div class="fd-metric-value">{result.mean_confidence_percent:.1f}%</div></div>'
        f'<div class="fd-metric"><div class="fd-metric-label">Inference</div>'
        f'<div class="fd-metric-value">{result.inference_label}</div></div>'
        f'<div class="fd-metric"><div class="fd-metric-label">Frame cycle</div>'
        f'<div class="fd-metric-value">{elapsed_ms:.0f} ms</div></div></div>',
        unsafe_allow_html=True,
    )
    if result.annotated_image is not None:
        download_controls(result.annotated_image, filename_stem="live-frame", key_prefix="live_dl")


def render(state: ModelState) -> None:
    page_header(
        "Camera",
        "Capture a still photograph with your device camera, or analyse a live frame.",
    )
    if not state.available:
        model_missing_notice(state, page="camera")

    tab_still, tab_live = st.tabs(["Still capture", "Live detection"])
    with tab_still:
        _capture_still(state)
    with tab_live:
        _live_detection(state)


__all__ = ["render"]
