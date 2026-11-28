"""Image preview widgets: upload surface, comparison view and download."""

from __future__ import annotations

from collections.abc import Iterable

import streamlit as st
from PIL import Image

from app.core.config import SUPPORTED_EXTENSIONS_LABEL, settings
from app.core.image_processing import pil_to_jpeg_bytes, pil_to_png_bytes, resize_for_display
from app.core.validation import ValidatedImage
from app.ui.theme import empty_state, section_header


def upload_surface(*, key: str = "uploader", label: str = "Choose an image") -> object | None:
    """Render the file uploader and return the uploaded file (or ``None``)."""
    uploaded = st.file_uploader(
        label,
        type=[ext.lstrip(".") for ext in settings.allowed_extensions],
        accept_multiple_files=False,
        key=key,
        help=f"Accepted formats: {SUPPORTED_EXTENSIONS_LABEL}. Maximum {settings.max_upload_bytes // (1024 * 1024)} MB.",
        label_visibility="collapsed",
    )
    st.caption(
        f"{SUPPORTED_EXTENSIONS_LABEL} · up to {settings.max_upload_bytes // (1024 * 1024)} MB · "
        "processed locally, never uploaded to a third-party service"
    )
    return uploaded


def image_meta_line(validated: ValidatedImage) -> None:
    st.caption(
        f"{validated.source_name} · {validated.resolution_label} px · "
        f"{validated.size_bytes / 1024:.0f} KB · {validated.pillow_format}"
    )


def preview(image: Image.Image, *, caption: str | None = None, max_side: int = 1500) -> None:
    st.image(resize_for_display(image, max_side), use_container_width=True, caption=caption)


def comparison(
    original: Image.Image, annotated: Image.Image, *, labels: tuple[str, str] = ("Original", "Detected")
) -> None:
    """Side-by-side original vs annotated comparison."""
    left, right = st.columns(2, gap="medium")
    with left:
        st.markdown(f'<div class="fd-panel-title">{labels[0]}</div>', unsafe_allow_html=True)
        preview(original, max_side=1100)
    with right:
        st.markdown(f'<div class="fd-panel-title">{labels[1]}</div>', unsafe_allow_html=True)
        preview(annotated, max_side=1100)


def download_controls(
    image: Image.Image,
    *,
    filename_stem: str = "face-detection",
    key_prefix: str = "dl",
) -> None:
    """Offer PNG and JPEG downloads side by side."""
    stem = filename_stem.rsplit(".", 1)[0]
    col_png, col_jpg = st.columns(2)
    with col_png:
        st.download_button(
            "Download PNG",
            data=pil_to_png_bytes(image),
            file_name=f"{stem}.png",
            mime="image/png",
            key=f"{key_prefix}_png",
            use_container_width=True,
            type="primary",
        )
    with col_jpg:
        st.download_button(
            "Download JPEG",
            data=pil_to_jpeg_bytes(image),
            file_name=f"{stem}.jpg",
            mime="image/jpeg",
            key=f"{key_prefix}_jpg",
            use_container_width=True,
        )


def empty_upload_state() -> None:
    empty_state("◫", "No image selected", "Choose a photo to preview it here before running detection.")


def thumbnail_strip(images: Iterable[Image.Image], *, captions: Iterable[str] | None = None, columns: int = 4) -> None:
    """Render a grid of small images (used for face crops)."""
    items = list(images)
    caption_list = list(captions or [])
    if not items:
        return
    rows = [items[i : i + columns] for i in range(0, len(items), columns)]
    for row_index, row in enumerate(rows):
        cols = st.columns(columns)
        for offset, (col, item) in enumerate(zip(cols, row, strict=False)):
            index = row_index * columns + offset
            with col:
                st.image(
                    item, use_container_width=True, caption=caption_list[index] if index < len(caption_list) else None
                )


__all__ = [
    "comparison",
    "download_controls",
    "empty_upload_state",
    "image_meta_line",
    "preview",
    "section_header",
    "thumbnail_strip",
    "upload_surface",
]
