"""Image upload and detection workflow."""

from __future__ import annotations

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
from app.components.image_preview import comparison, download_controls, preview, upload_surface
from app.core.config import SUPPORTED_EXTENSIONS_LABEL, settings
from app.core.errors import FaceDetectorError
from app.core.logging_config import get_logger
from app.core.model_loader import ModelState, detect_device
from app.core.validation import ValidatedImage, validate_upload
from app.ui.state import clear_flow, get_image_name, get_result, get_settings, store_result
from app.ui.theme import empty_state, page_header, section_header
from app.ui.workflow import run_detection

logger = get_logger("views.detection")


def resolve_device_label(preference: str) -> str:
    """Human label for the device that inference will use."""
    return detect_device(preference)[1]


def _sidebar_controls(state: ModelState) -> None:
    with st.sidebar:
        st.markdown('<div class="fd-sidebar-label">Detection</div>', unsafe_allow_html=True)
        current = get_settings()
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(current.confidence),
            step=0.01,
            key="image_confidence",
            disabled=not state.available,
            help="Detections below this score are discarded.",
        )
        if confidence != current.confidence:
            current.confidence = confidence

        with st.expander("Advanced settings", expanded=False):
            iou = st.slider(
                "IoU threshold",
                min_value=0.10,
                max_value=0.90,
                value=float(current.iou),
                step=0.01,
                key="image_iou",
                disabled=not state.available,
                help="Overlap threshold used to merge duplicate boxes.",
            )
            if iou != current.iou:
                current.iou = iou
            imgsz = st.select_slider(
                "Inference size",
                options=list(settings.imgsz_options),
                value=int(current.imgsz),
                key="image_imgsz",
                disabled=not state.available,
                help="Larger sizes find smaller faces but take longer.",
            )
            if imgsz != current.imgsz:
                current.imgsz = imgsz
            boxes = st.checkbox("Show bounding boxes", value=current.show_boxes, key="image_boxes")
            labels = st.checkbox("Show confidence labels", value=current.show_confidences, key="image_labels")
            current.show_boxes = boxes
            current.show_confidences = labels
            device_label = resolve_device_label(current.device)
            st.caption(f"Processing device: {device_label} · change in Settings")


def _preview_actions(validated: ValidatedImage, state: ModelState) -> None:
    """Primary action for a freshly uploaded image."""
    st.write("")
    left, right = st.columns([1, 2])
    with left:
        run_clicked = st.button(
            "Detect faces",
            type="primary",
            use_container_width=True,
            disabled=not state.available,
            key="run_upload_detection",
            help=None if state.available else "Install the detection model to enable this action.",
        )
    with right:
        if not state.available:
            st.caption("Detection is disabled until a valid model is installed.")
    if not run_clicked:
        return
    with st.spinner("Analysing image…"):
        detected, error = run_detection(
            validated.image,
            source_label="Upload",
            image_name=validated.source_name,
        )
    if error:
        inference_error_notice(error)
    elif detected is not None:
        store_result("upload", detected, validated.source_name)
        st.rerun()


def _render_preview_tab(validated: ValidatedImage) -> None:
    preview(validated.image, max_side=1500)
    st.caption(f"{validated.source_name} · {validated.resolution_label} px · {validated.size_bytes / 1024:.0f} KB")


def render(state: ModelState) -> None:
    page_header(
        "Image detection",
        "Upload a photograph, tune the thresholds and inspect every detected face.",
    )

    if not state.available:
        model_missing_notice(state, page="detection")

    _sidebar_controls(state)

    uploaded = upload_surface(key="uploader")

    # A new upload invalidates the previous result.
    if uploaded is not None:
        signature = f"{uploaded.name}:{getattr(uploaded, 'size', 0)}"
        if st.session_state.get("_upload_signature") != signature:
            st.session_state["_upload_signature"] = signature
            clear_flow("upload")
            st.session_state["_auto_run_pending"] = True

    if uploaded is None:
        if get_result("upload") is None:
            empty_state(
                "◫",
                "No image selected",
                f"Upload a {SUPPORTED_EXTENSIONS_LABEL} photograph to preview it and run face detection.",
            )
            return
        validated = None
    else:
        try:
            validated = validate_upload(uploaded)
        except FaceDetectorError as exc:
            st.error(exc.message)
            st.caption(f"Choose a different file. Accepted formats: {SUPPORTED_EXTENSIONS_LABEL}.")
            validated = None

    result = get_result("upload")

    auto_run_pending = st.session_state.pop("_auto_run_pending", False)
    if validated is not None and result is None and auto_run_pending and get_settings().auto_run and state.available:
        with st.spinner("Analysing image…"):
            detected, error = run_detection(
                validated.image,
                source_label="Upload",
                image_name=validated.source_name,
            )
        if error:
            inference_error_notice(error)
        elif detected is not None:
            store_result("upload", detected, validated.source_name)
            st.rerun()

    if validated is not None and result is None:
        section_header("Preview", "Confirm this is the photograph you want to analyse.")
        _render_preview_tab(validated)
        _preview_actions(validated, state)
    elif validated is not None and result is not None:
        tab_preview, tab_result = st.tabs(["Preview", "Detection result"])
        with tab_preview:
            _render_preview_tab(validated)
        with tab_result:
            _render_result(validated, result)

    if result is not None:
        st.write("")
        col_a, col_b = st.columns([1, 1])
        with col_a:
            rerun = st.button(
                "Run detection again", use_container_width=True, key="rerun_upload", disabled=not state.available
            )
        with col_b:
            clear = st.button("Clear & analyse another image", use_container_width=True, key="clear_upload")
        if rerun and validated is not None:
            with st.spinner("Analysing image…"):
                detected, error = run_detection(
                    validated.image,
                    source_label="Upload",
                    image_name=validated.source_name,
                )
            if error:
                inference_error_notice(error)
            elif detected is not None:
                store_result("upload", detected, validated.source_name)
                st.rerun()
        if clear:
            clear_flow("upload")
            st.rerun()


def _render_result(validated: ValidatedImage, result) -> None:
    if result.annotated_image is None:
        st.warning("No annotated image is available for this run.")
        return
    comparison(validated.image, result.annotated_image)
    st.write("")
    result_summary(result)
    if not result.has_faces:
        no_faces_notice(result)
    st.write("")
    download_controls(
        result.annotated_image,
        filename_stem=f"{get_image_name('upload') or 'image'}-detected",
        key_prefix="upload_dl",
    )
    st.write("")
    detection_table(result)
    face_gallery(validated.image, result)
    run_details(result)


__all__ = ["render"]
