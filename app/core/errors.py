"""Domain exceptions.

Every error carries a short, user-facing ``message``. Internal details are
logged, never rendered in the interface.
"""

from __future__ import annotations


class FaceDetectorError(Exception):
    """Base class for all recoverable application errors."""

    default_message = "Something went wrong. Please try again."

    def __init__(self, message: str | None = None, *, detail: str | None = None) -> None:
        self.message = message or self.default_message
        self.detail = detail
        super().__init__(self.message)

    def __str__(self) -> str:  # pragma: no cover - trivial
        return self.message


class ModelNotFoundError(FaceDetectorError):
    default_message = "The detection model has not been installed."


class ModelLoadError(FaceDetectorError):
    default_message = "The detection model could not be loaded."


class InvalidImageError(FaceDetectorError):
    default_message = "This file could not be read as an image."


class UnsupportedFormatError(InvalidImageError):
    default_message = "Unsupported file format."


class FileTooLargeError(InvalidImageError):
    default_message = "The file exceeds the maximum allowed size."


class ImageDimensionError(InvalidImageError):
    default_message = "The image dimensions are outside the supported range."


class InferenceError(FaceDetectorError):
    default_message = "Face detection failed for this image."


class ValidationError(FaceDetectorError):
    default_message = "One or more settings are invalid."
