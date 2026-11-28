"""Streamlit session state: navigation, detection settings and session isolation.

All mutable UI state lives in ``st.session_state``, which Streamlit scopes to a
single browser session. Nothing is written to disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import streamlit as st

from app.core.config import settings
from app.core.detector import DetectionOptions, DetectionResult
from app.core.model_loader import ModelCache, get_model_cache
from app.ui.theme import BOX_COLOURS

NAV_KEY = "nav_page"
SETTINGS_KEY = "detection_settings"
# Per-session image state, kept small: we never persist the raw upload.
UPLOAD_RESULT_KEY = "upload_result"
UPLOAD_IMAGE_KEY = "upload_image_meta"
CAMERA_RESULT_KEY = "camera_result"
CAMERA_IMAGE_KEY = "camera_image_meta"
FLASH_KEY = "flash_message"


@dataclass
class DetectionSettings:
    """User-adjustable detection settings, persisted for the session."""

    confidence: float = settings.default_confidence
    iou: float = settings.default_iou
    imgsz: int = settings.default_imgsz
    show_boxes: bool = True
    show_confidences: bool = True
    box_colour: str = BOX_COLOURS["Indigo"]
    device: str = settings.device_preference
    auto_run: bool = False

    def to_options(self, *, max_det: int | None = None) -> DetectionOptions:
        return DetectionOptions(
            confidence=self.confidence,
            iou=self.iou,
            imgsz=self.imgsz,
            max_det=max_det or settings.max_detections,
            show_boxes=self.show_boxes,
            show_confidences=self.show_confidences,
            box_colour=self.box_colour,
        )

    def colour_name(self) -> str:
        for name, value in BOX_COLOURS.items():
            if value.lower() == str(self.box_colour).lower():
                return name
        return "Custom"


def init_session() -> None:
    """Initialise session keys exactly once per browser session."""
    if NAV_KEY not in st.session_state:
        st.session_state[NAV_KEY] = "home"
    if SETTINGS_KEY not in st.session_state:
        st.session_state[SETTINGS_KEY] = DetectionSettings()
    if "_session_started" not in st.session_state:
        import datetime

        st.session_state["_session_started"] = datetime.datetime.now().isoformat(timespec="seconds")


# --------------------------------------------------------------------------- #
# Navigation
# --------------------------------------------------------------------------- #
def current_page() -> str:
    return st.session_state.get(NAV_KEY, "home")


def go_to(page: str) -> None:
    """Navigate to a page. Safe to call from a button callback."""
    st.session_state[NAV_KEY] = page


def navigate(page: str) -> None:
    st.session_state[NAV_KEY] = page
    st.rerun()


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
def get_settings() -> DetectionSettings:
    current = st.session_state.get(SETTINGS_KEY)
    if not isinstance(current, DetectionSettings):
        current = DetectionSettings()
        st.session_state[SETTINGS_KEY] = current
    return current


def update_settings(**changes: Any) -> DetectionSettings:
    """Apply validated changes to the session settings."""
    current = get_settings()
    for key, value in changes.items():
        if hasattr(current, key):
            setattr(current, key, value)
    return current


def reset_settings() -> DetectionSettings:
    fresh = DetectionSettings()
    st.session_state[SETTINGS_KEY] = fresh
    return fresh


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
def model_cache() -> ModelCache:
    """Shared, process-wide model cache (one weights load per server)."""
    return get_model_cache()


def loaded_model(*, load: bool = True):
    """Return the cached loaded model, attempting a load when allowed."""
    cache = model_cache()
    if cache.loaded is not None:
        return cache.loaded
    if not load:
        return None
    current = get_settings()
    return cache.get(device=current.device)


def reload_model():
    """Force a fresh model load and return ``(loaded, error_message)``."""
    cache = model_cache()
    current = get_settings()
    try:
        loaded = cache.reload(device=current.device)
        return loaded, ""
    except Exception as exc:  # domain errors carry user-facing messages
        message = getattr(exc, "message", None) or "The model could not be loaded."
        return None, message


# --------------------------------------------------------------------------- #
# Per-flow image state
# --------------------------------------------------------------------------- #
def store_result(flow: str, result: DetectionResult, image_name: str) -> None:
    key = UPLOAD_RESULT_KEY if flow == "upload" else CAMERA_RESULT_KEY
    meta_key = UPLOAD_IMAGE_KEY if flow == "upload" else CAMERA_IMAGE_KEY
    st.session_state[key] = result
    st.session_state[meta_key] = {"name": image_name}


def get_result(flow: str) -> DetectionResult | None:
    key = UPLOAD_RESULT_KEY if flow == "upload" else CAMERA_RESULT_KEY
    value = st.session_state.get(key)
    return value if isinstance(value, DetectionResult) else None


def get_image_name(flow: str) -> str:
    key = UPLOAD_IMAGE_KEY if flow == "upload" else CAMERA_IMAGE_KEY
    meta = st.session_state.get(key) or {}
    return str(meta.get("name", "")) if isinstance(meta, dict) else ""


def clear_flow(flow: str) -> None:
    """Clear the current analysis so the user can start over."""
    if flow == "upload":
        for key in (UPLOAD_RESULT_KEY, UPLOAD_IMAGE_KEY, "uploader"):
            st.session_state.pop(key, None)
    else:
        for key in (CAMERA_RESULT_KEY, CAMERA_IMAGE_KEY, "camera_input"):
            st.session_state.pop(key, None)


def flash(message: str, tone: str = "success") -> None:
    st.session_state[FLASH_KEY] = {"message": message, "tone": tone}


def pop_flash() -> dict[str, str] | None:
    return st.session_state.pop(FLASH_KEY, None)
