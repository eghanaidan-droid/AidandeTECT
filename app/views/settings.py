"""Detection defaults, model management and appearance settings."""

from __future__ import annotations

import streamlit as st

from app.core.config import settings as app_settings
from app.core.errors import ValidationError
from app.core.model_loader import ModelState, ModelStatus, inspect_model_file, list_devices
from app.core.validation import validate_confidence, validate_imgsz, validate_iou
from app.ui.state import get_settings, model_cache, reload_model, reset_settings
from app.ui.theme import BOX_COLOURS, page_header, section_header, status_chip


def _form_values(current) -> tuple:
    validate_confidence(current.confidence)
    validate_iou(current.iou)
    validate_imgsz(current.imgsz)
    return current


def _preview_html(colour: str, show_boxes: bool, show_labels: bool) -> str:
    """Small SVG mock that mirrors the current annotation settings."""
    faces = ((16, 22, 58, 44), (104, 16, 52, 50), (186, 24, 46, 42))
    parts = [
        '<div class="fd-panel fd-panel--muted" style="padding:0.7rem 0.85rem;margin-top:0.2rem">',
        '<div class="fd-panel-title" style="margin-bottom:0.4rem">Annotation preview</div>',
        '<svg width="100%" height="76" viewBox="0 0 260 76" xmlns="http://www.w3.org/2000/svg">',
    ]
    for index, (x, y, w, h) in enumerate(faces):
        if show_boxes:
            parts.append(
                f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" fill="none" '
                f'stroke="{colour}" stroke-width="2.5"/>'
            )
        if show_labels:
            score = 92 - index * 4
            parts.append(
                f'<rect x="{x}" y="{y - 14}" width="42" height="14" rx="3" fill="{colour}"/>'
                f'<text x="{x + 6}" y="{y - 3.5}" font-size="9.5" fill="#FFFFFF" '
                f'font-family="sans-serif">{score}%</text>'
            )
    parts.append("</svg></div>")
    return "".join(parts)


def _basic_section(current) -> None:
    section_header(
        "Detection defaults", "Applied to every new analysis. You can still override the confidence per image."
    )
    left, right = st.columns(2, gap="medium")
    with left:
        confidence = st.slider(
            "Confidence threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(current.confidence),
            step=0.01,
            key="settings_confidence",
            help="Detections scoring below this value are discarded.",
        )
        show_boxes = st.toggle("Show bounding boxes", value=current.show_boxes, key="settings_show_boxes")
        auto_run = st.toggle(
            "Run detection automatically after upload",
            value=current.auto_run,
            key="settings_auto_run",
            help="Skips the extra click on the image detection screen.",
        )
    with right:
        colour_name = st.selectbox(
            "Bounding box colour",
            options=list(BOX_COLOURS.keys()),
            index=list(BOX_COLOURS.keys()).index(current.colour_name()) if current.colour_name() in BOX_COLOURS else 0,
            key="settings_colour",
        )
        show_labels = st.toggle("Show confidence labels", value=current.show_confidences, key="settings_show_labels")
        st.markdown(_preview_html(BOX_COLOURS[colour_name], show_boxes, show_labels), unsafe_allow_html=True)
    return confidence, colour_name, show_boxes, show_labels, auto_run


def _advanced_section(current) -> dict:
    with st.expander("Advanced settings", expanded=False):
        left, right = st.columns(2, gap="medium")
        with left:
            iou = st.slider(
                "IoU threshold",
                min_value=0.10,
                max_value=0.90,
                value=float(current.iou),
                step=0.01,
                key="settings_iou",
                help="Overlap threshold used by non-maximum suppression.",
            )
            imgsz = st.select_slider(
                "Image inference size",
                options=list(app_settings.imgsz_options),
                value=int(current.imgsz),
                key="settings_imgsz",
                help="Higher values detect smaller faces at the cost of speed.",
            )
        with right:
            devices = list_devices()
            keys = [key for key, _ in devices]
            labels = dict(devices)
            index = keys.index(current.device) if current.device in keys else 0
            device = st.selectbox(
                "Processing device",
                options=keys,
                index=index,
                format_func=lambda key: labels[key],
                key="settings_device",
                help="Automatic selects a GPU when one is available.",
            )
            st.caption("Device changes take effect the next time the model is loaded.")
        return {"iou": iou, "imgsz": imgsz, "device": device}


def _model_section(state: ModelState) -> None:
    section_header("Detection model", "Load your trained Ultralytics weights from models/best.pt.")
    cache = model_cache()
    loaded = cache.loaded
    tone = {
        ModelStatus.READY: "success",
        ModelStatus.MISSING: "warning",
        ModelStatus.INVALID: "danger",
        ModelStatus.ERROR: "danger",
    }[state.status]

    left, right = st.columns([3, 2], gap="medium")
    with left:
        st.markdown(
            f'<div class="fd-panel">'
            f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem">'
            f'<div class="fd-panel-title">Model state</div>{status_chip(state.status.label, tone)}</div>'
            f'<div class="fd-row"><span class="fd-row-label">Path</span>'
            f'<span class="fd-row-value">models/{state.path.name}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Size</span>'
            f'<span class="fd-row-value">{state.size_label}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Last modified</span>'
            f'<span class="fd-row-value">{state.modified_label}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Loaded on</span>'
            f'<span class="fd-row-value">{loaded.device_label if loaded else "—"}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Load time</span>'
            f'<span class="fd-row-value">{f"{loaded.load_duration_ms:.0f} ms" if loaded else "—"}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Classes</span>'
            f'<span class="fd-row-value">{len(loaded.class_names) if loaded and loaded.class_names else "—"}</span></div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with right:
        st.write("")
        if st.button("Check for model", use_container_width=True, key="settings_check_model"):
            st.session_state["_model_check"] = inspect_model_file().message
        if st.button("Reload model", type="primary", use_container_width=True, key="settings_reload_model"):
            with st.spinner("Loading model…"):
                loaded_model, error = reload_model()
            if error:
                st.error(error)
                st.caption("Detection stays disabled until a valid model is available.")
            else:
                st.success(f"Model loaded on {loaded_model.device_label} in {loaded_model.load_duration_ms:.0f} ms.")
                st.rerun()
        if st.button("Unload model", use_container_width=True, key="settings_unload_model"):
            cache.clear()
            st.info("Model unloaded from memory. It will load again when needed.")
        check_message = st.session_state.get("_model_check")
        if check_message:
            st.caption(check_message)

    if state.status is ModelStatus.MISSING:
        st.caption(
            "Place the trained weights at models/best.pt, then press “Reload model”. "
            "No restart or code change is needed."
        )


def _info_section() -> None:
    with st.expander("Application limits", expanded=False):
        st.markdown(
            f'<div class="fd-row"><span class="fd-row-label">Maximum upload size</span>'
            f'<span class="fd-row-value">{app_settings.max_upload_bytes // (1024 * 1024)} MB</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Maximum image dimension</span>'
            f'<span class="fd-row-value">{app_settings.max_image_dimension} px</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Maximum pixels</span>'
            f'<span class="fd-row-value">{app_settings.max_image_pixels / 1_000_000:.0f} MP</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Accepted formats</span>'
            f'<span class="fd-row-value">JPG, JPEG, PNG, WebP</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">History limit</span>'
            f'<span class="fd-row-value">{app_settings.history_limit} runs per session</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Limits can be changed in the .env file before starting the application.")


def render(state: ModelState) -> None:
    page_header(
        "Settings",
        "Detection defaults for this session, plus model management. Changes apply to new analyses.",
    )

    current = get_settings()
    confidence, colour_name, show_boxes, show_labels, auto_run = _basic_section(current)
    advanced = _advanced_section(current)

    st.write("")
    col_save, col_reset = st.columns([1, 1])
    with col_save:
        if st.button("Save settings", type="primary", use_container_width=True, key="settings_save"):
            try:
                current.confidence = validate_confidence(confidence)
                current.iou = validate_iou(advanced["iou"])
                current.imgsz = validate_imgsz(advanced["imgsz"])
            except ValidationError as exc:
                st.error(exc.message)
            else:
                current.box_colour = BOX_COLOURS[colour_name]
                current.show_boxes = show_boxes
                current.show_confidences = show_labels
                current.device = advanced["device"]
                current.auto_run = auto_run
                st.success("Settings saved for this session.")
                st.rerun()
    with col_reset:
        if st.button("Reset to defaults", use_container_width=True, key="settings_reset"):
            reset_settings()
            for key in ("settings_confidence", "settings_iou", "settings_imgsz", "settings_colour", "settings_device"):
                st.session_state.pop(key, None)
            st.info("Settings restored to the application defaults.")
            st.rerun()

    st.markdown('<div class="fd-divider"></div>', unsafe_allow_html=True)
    _model_section(state)
    st.markdown('<div class="fd-divider"></div>', unsafe_allow_html=True)
    _info_section()


__all__ = ["render"]
