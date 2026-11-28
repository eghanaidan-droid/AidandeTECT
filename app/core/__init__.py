"""Core package: configuration, validation, model handling, inference, history."""

from app.core.config import settings
from app.core.detector import Detection, DetectionOptions, DetectionResult, FaceDetector, build_detector, parse_results
from app.core.errors import (
    FaceDetectorError,
    FileTooLargeError,
    ImageDimensionError,
    InferenceError,
    InvalidImageError,
    ModelLoadError,
    ModelNotFoundError,
    UnsupportedFormatError,
    ValidationError,
)
from app.core.history import HistoryRecord, add_from_result, clear_history, get_history, to_csv, to_json
from app.core.model_loader import ModelCache, ModelState, ModelStatus, detect_device, inspect_model_file, load_model
from app.core.validation import ValidatedImage, validate_confidence, validate_image, validate_imgsz, validate_iou

__all__ = [
    "Detection",
    "DetectionOptions",
    "DetectionResult",
    "FaceDetector",
    "FaceDetectorError",
    "FileTooLargeError",
    "HistoryRecord",
    "ImageDimensionError",
    "InferenceError",
    "InvalidImageError",
    "ModelCache",
    "ModelLoadError",
    "ModelNotFoundError",
    "ModelState",
    "ModelStatus",
    "UnsupportedFormatError",
    "ValidatedImage",
    "ValidationError",
    "add_from_result",
    "build_detector",
    "clear_history",
    "detect_device",
    "get_history",
    "inspect_model_file",
    "load_model",
    "parse_results",
    "settings",
    "to_csv",
    "to_json",
    "validate_confidence",
    "validate_image",
    "validate_imgsz",
    "validate_iou",
]
