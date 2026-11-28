"""Result presentation: summary metrics, per-face table, crops and notices."""

from __future__ import annotations

import streamlit as st
from PIL import Image

from app.core.detector import DetectionResult, crop_faces
from app.core.model_loader import ModelState, ModelStatus
from app.ui.theme import section_header, status_chip


def result_summary(result: DetectionResult) -> None:
    """Headline figures for a completed run."""
    tone = "success" if result.has_faces else "warning"
    label = result.count_label
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:0.6rem;margin-bottom:0.9rem">'
        f'<span style="font-size:1.02rem;font-weight:620">{label}</span>'
        f"{status_chip('Completed', tone, dot=True)}</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        _metrics_html(
            [
                ("Faces", str(result.count), "in this image"),
                (
                    "Mean confidence",
                    f"{result.mean_confidence_percent:.1f}%" if result.has_faces else "—",
                    "average of detections",
                ),
                ("Confidence range", result.confidence_range_label, "lowest – highest"),
                ("Inference", result.inference_label, result.device_label),
            ]
        ),
        unsafe_allow_html=True,
    )


def _metrics_html(items: list[tuple[str, str, str]]) -> str:
    cards = "".join(
        f'<div class="fd-metric"><div class="fd-metric-label">{label}</div>'
        f'<div class="fd-metric-value">{value}</div>'
        f'<div class="fd-metric-hint">{hint}</div></div>'
        for label, value, hint in items
    )
    return f'<div class="fd-metrics">{cards}</div>'


def detection_table(result: DetectionResult) -> None:
    """Per-face rows with confidence scores and box coordinates."""
    if not result.has_faces:
        return
    section_header("Detected faces", "Confidence is the model's score for each individual detection.")
    rows = result.table_rows()
    st.dataframe(
        rows,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Face": st.column_config.NumberColumn("Face", width="small"),
            "Confidence": st.column_config.TextColumn("Confidence", width="small"),
            "X1": st.column_config.NumberColumn("x1", width="small"),
            "Y1": st.column_config.NumberColumn("y1", width="small"),
            "X2": st.column_config.NumberColumn("x2", width="small"),
            "Y2": st.column_config.NumberColumn("y2", width="small"),
            "Width": st.column_config.NumberColumn("Width", width="small"),
            "Height": st.column_config.NumberColumn("Height", width="small"),
        },
    )


def face_gallery(original: Image.Image, result: DetectionResult, *, max_faces: int = 8) -> None:
    """Cropped previews of each detected face."""
    detections = result.detections[:max_faces]
    if not detections:
        return
    crops = crop_faces(original, detections)
    captions = [f"Face {d.index} · {d.confidence_percent:.1f}%" for d in detections]
    if not crops:
        return
    with st.expander(f"Face crops ({len(crops)})", expanded=False):
        columns = st.columns(min(4, len(crops)))
        for column, crop, caption in zip(_cycle(columns, len(crops)), crops, captions, strict=False):
            with column:
                st.image(crop, use_container_width=True, caption=caption)
        if result.count > max_faces:
            st.caption(f"Showing the {max_faces} highest-confidence faces of {result.count}.")


def _cycle(columns: list, count: int):
    return [columns[i % len(columns)] for i in range(count)]


def run_details(result: DetectionResult) -> None:
    """Technical details for the run, collapsed by default."""
    with st.expander("Run details", expanded=False):
        st.markdown(
            f'<div class="fd-row"><span class="fd-row-label">Image size</span>'
            f'<span class="fd-row-value">{result.original_size[0]} × {result.original_size[1]} px</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Confidence threshold</span>'
            f'<span class="fd-row-value">{result.confidence_threshold:.2f}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">IoU threshold</span>'
            f'<span class="fd-row-value">{result.iou_threshold:.2f}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Inference size</span>'
            f'<span class="fd-row-value">{result.imgsz} px</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Device</span>'
            f'<span class="fd-row-value">{result.device_label}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Inference time</span>'
            f'<span class="fd-row-value">{result.inference_label}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Model</span>'
            f'<span class="fd-row-value">{result.model_path.split("/")[-1].split(chr(92))[-1]}</span></div>',
            unsafe_allow_html=True,
        )
        for warning in result.warnings:
            st.caption(warning)


def no_faces_notice(result: DetectionResult) -> None:
    """Explain a zero-detection run without inventing results."""
    st.markdown(
        '<div class="fd-panel fd-panel--muted" style="margin-top:0.9rem">'
        '<div class="fd-panel-title">No faces found in this image</div>'
        '<p class="fd-panel-text">Every returned detection fell below the current confidence '
        f"threshold of {result.confidence_threshold:.2f}. Try lowering the confidence threshold "
        "in Advanced settings, or use a clearer, better-lit photograph.</p></div>",
        unsafe_allow_html=True,
    )


def model_missing_notice(state: ModelState, *, page: str = "detection") -> None:
    """Professional, actionable notice shown when the model is unavailable."""
    if state.status is ModelStatus.MISSING:
        title = "Detection model not installed"
        body = (
            "This application is ready, but it needs its trained YOLO weights before it can detect faces. "
            "Place your model file at <code>models/best.pt</code> and reload it from Settings — no code changes "
            "are required."
        )
        tone, chip = "warning", "Awaiting model"
    elif state.status is ModelStatus.INVALID:
        title = "The model file could not be used"
        body = (
            f"{state.message} Replace <code>models/best.pt</code> with a valid Ultralytics "
            "detection weight, then reload the model from Settings."
        )
        tone, chip = "danger", "Invalid model"
    else:
        title = "The model is temporarily unavailable"
        body = (
            "The model could not be initialised. Check the application log for details, then reload the "
            "model from Settings."
        )
        tone, chip = "danger", "Unavailable"

    st.markdown(
        f'<div class="fd-panel" style="border-color:{"#F2DFBE" if tone == "warning" else "#F6D3CE"}">'
        f'<div style="display:flex;justify-content:space-between;align-items:flex-start;gap:1rem;margin-bottom:0.5rem">'
        f'<div class="fd-panel-title" style="font-size:0.95rem">{title}</div>'
        f"{status_chip(chip, tone)}</div>"
        f'<p class="fd-panel-text">{body}</p>'
        f'<div style="margin-top:0.75rem;display:flex;gap:0.5rem;flex-wrap:wrap">'
        f"{status_chip(f'Expected path: {_relative(state.path)}', 'neutral', dot=False)}"
        f"{status_chip('Detection disabled', 'neutral', dot=False)}</div></div>",
        unsafe_allow_html=True,
    )

    if page == "detection":
        st.markdown(
            '<p class="fd-notice-caption" style="font-size:0.78rem;color:#8A929E">'
            "Previewing images stays available, but running detection requires a valid model."
            "</p>",
            unsafe_allow_html=True,
        )


def _relative(path) -> str:
    text = str(path)
    marker = "models"
    index = text.find(marker)
    return text[index:] if index >= 0 else text


def inference_error_notice(message: str) -> None:
    st.error(message)
    st.caption("No detection results were produced for this attempt.")


__all__ = [
    "detection_table",
    "face_gallery",
    "inference_error_notice",
    "model_missing_notice",
    "no_faces_notice",
    "result_summary",
    "run_details",
]
