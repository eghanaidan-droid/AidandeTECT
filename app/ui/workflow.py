"""Shared detection workflow used by both the upload and camera screens.

Keeping the run logic in one place guarantees identical behaviour, logging and
history recording regardless of how the image arrived.
"""

from __future__ import annotations

from typing import Any

from PIL import Image

from app.core.detector import build_detector
from app.core.errors import FaceDetectorError
from app.core.history import add_from_result
from app.core.logging_config import get_logger
from app.core.model_loader import ModelState
from app.ui.state import get_settings, loaded_model

logger = get_logger("workflow")


class ModelUnavailable(Exception):
    """Raised when a run is attempted without a usable model."""


def ensure_model(state: ModelState) -> Any:
    """Return a loaded model, or raise :class:`ModelUnavailable`."""
    if not state.available:
        raise ModelUnavailable(state.message or state.status.label)
    loaded = loaded_model(load=True)
    if loaded is None:
        raise ModelUnavailable("The model could not be loaded.")
    return loaded


def run_detection(image: Image.Image, *, source_label: str, image_name: str):
    """Execute detection with the active settings and record it in history.

    Returns ``(result, error_message)``. ``result`` is ``None`` when the run
    failed; ``error_message`` is a user-safe sentence.
    """
    current = get_settings()
    try:
        loaded = loaded_model(load=True)
        if loaded is None:
            return None, "The detection model is not available. Install models/best.pt and reload the model."
        detector = build_detector(loaded, current.to_options())
        result = detector.detect(image, source_label=source_label)
    except FaceDetectorError as exc:
        logger.warning("Detection failed (%s): %s", source_label, exc.message)
        return None, exc.message
    except Exception:  # pragma: no cover - unexpected failure, logged only
        logger.exception("Unexpected detection failure")
        return None, "Face detection could not be completed. Please try again."

    try:
        add_from_result(result, image_name=image_name)
    except Exception:  # pragma: no cover - history must never break a run
        logger.exception("Could not record detection history")

    return result, ""


def active_device_label() -> str:
    loaded = loaded_model(load=False)
    if loaded is None:
        return "—"
    return loaded.device_label


__all__ = ["ModelUnavailable", "active_device_label", "ensure_model", "run_detection"]
