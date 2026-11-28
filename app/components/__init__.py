"""Reusable Streamlit components."""

from app.components.detection_results import (
    detection_table,
    face_gallery,
    inference_error_notice,
    model_missing_notice,
    no_faces_notice,
    result_summary,
    run_details,
)
from app.components.image_preview import (
    comparison,
    download_controls,
    empty_upload_state,
    image_meta_line,
    preview,
    thumbnail_strip,
    upload_surface,
)
from app.components.navigation import inline_nav, primary_cta, sidebar

__all__ = [
    "comparison",
    "detection_table",
    "download_controls",
    "empty_upload_state",
    "face_gallery",
    "image_meta_line",
    "inference_error_notice",
    "inline_nav",
    "model_missing_notice",
    "no_faces_notice",
    "preview",
    "primary_cta",
    "result_summary",
    "run_details",
    "sidebar",
    "thumbnail_strip",
    "upload_surface",
]
