"""Input validation: settings values and uploaded/captured image payloads.

The validation layer is framework agnostic so that it can be unit tested and
reused by both the upload and the camera workflows.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.core.config import SUPPORTED_EXTENSIONS_LABEL, settings
from app.core.errors import (
    FileTooLargeError,
    ImageDimensionError,
    InvalidImageError,
    UnsupportedFormatError,
    ValidationError,
)
from app.core.logging_config import get_logger

logger = get_logger("validation")

# Pillow formats accepted for each extension. WebP and JPEG cover the bulk of
# real-world camera and phone uploads.
_EXTENSION_FORMATS: dict[str, tuple[str, ...]] = {
    ".jpg": ("JPEG", "MPO"),
    ".jpeg": ("JPEG", "MPO"),
    ".png": ("PNG",),
    ".webp": ("WEBP",),
}

_SAFE_MIME_FORMATS: dict[str, tuple[str, ...]] = {
    "image/jpeg": ("JPEG", "MPO"),
    "image/jpg": ("JPEG", "MPO"),
    "image/pjpeg": ("JPEG", "MPO"),
    "image/png": ("PNG",),
    "image/webp": ("WEBP",),
}


@dataclass(frozen=True)
class ValidatedImage:
    """A decoded, normalised image ready for preview and inference."""

    image: Image.Image
    width: int
    height: int
    mode: str
    pillow_format: str
    source_name: str
    size_bytes: int

    @property
    def resolution_label(self) -> str:
        return f"{self.width} × {self.height}"

    def to_rgb_array(self) -> np.ndarray:
        """Return the image as a contiguous RGB ``uint8`` NumPy array."""
        array = np.asarray(self.image.convert("RGB"), dtype=np.uint8)
        return np.ascontiguousarray(array)


def validate_threshold(value: Any, *, name: str, low: float = 0.0, high: float = 1.0) -> float:
    """Validate a probability-like threshold (confidence or IoU)."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f"{name} must be a number between {low:.2f} and {high:.2f}.") from exc
    if not np.isfinite(numeric):
        raise ValidationError(f"{name} must be a finite number.")
    if numeric < low or numeric > high:
        raise ValidationError(f"{name} must be between {low:.2f} and {high:.2f}.")
    return round(numeric, 4)


def validate_confidence(value: Any) -> float:
    return validate_threshold(value, name="Confidence threshold")


def validate_iou(value: Any) -> float:
    return validate_threshold(value, name="IoU threshold", low=0.05, high=0.95)


def validate_imgsz(value: Any) -> int:
    """Validate the inference size (must be a multiple of 32, within limits)."""
    try:
        numeric = int(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Inference size must be a whole number.") from exc
    if numeric < 320 or numeric > 1600:
        raise ValidationError("Inference size must be between 320 and 1600 pixels.")
    if numeric % 32 != 0:
        raise ValidationError("Inference size must be a multiple of 32.")
    return numeric


def validate_dimensions(width: int, height: int) -> None:
    """Reject images that are too small, too large or absurdly proportioned."""
    if width <= 0 or height <= 0:
        raise ImageDimensionError("The image has invalid dimensions.")
    if min(width, height) < settings.min_image_dimension:
        raise ImageDimensionError(
            f"The image is too small to analyse (minimum {settings.min_image_dimension} px per side)."
        )
    if max(width, height) > settings.max_image_dimension:
        raise ImageDimensionError(f"The image is too large (maximum {settings.max_image_dimension} px per side).")
    if width * height > settings.max_image_pixels:
        megapixels = settings.max_image_pixels / 1_000_000
        raise ImageDimensionError(f"The image exceeds the {megapixels:.0f} megapixel limit.")


def _check_extension(source_name: str) -> str:
    suffix = Path(source_name or "").suffix.lower()
    if not suffix:
        # Camera captures and pasted buffers may be unnamed; we still verify the
        # real format from the file header below.
        return ""
    if suffix not in settings.allowed_extensions:
        raise UnsupportedFormatError(f"Unsupported file type “{suffix.lstrip('.')}”. Use {SUPPORTED_EXTENSIONS_LABEL}.")
    return suffix


def _read_bytes(source: bytes | bytearray | BinaryIO | Any) -> tuple[bytes, str, int]:
    """Normalise supported input types into ``(payload, name, size)``."""
    if isinstance(source, (bytes, bytearray)):
        payload = bytes(source)
        return payload, "", len(payload)

    # Streamlit's UploadedFile behaves like a file object.
    name = getattr(source, "name", "") or ""
    if hasattr(source, "getvalue"):
        payload = bytes(source.getvalue())
        return payload, name or "upload", len(payload)
    if hasattr(source, "read"):
        payload = source.read()
        if isinstance(payload, str):  # pragma: no cover - defensive
            raise InvalidImageError("The uploaded file could not be read as binary data.")
        payload = bytes(payload)
        return payload, name or "upload", len(payload)

    raise InvalidImageError("No image data was provided.")


def validate_image(
    source: bytes | bytearray | BinaryIO | Any,
    *,
    source_name: str | None = None,
    declared_mime: str | None = None,
    max_bytes: int | None = None,
) -> ValidatedImage:
    """Validate and decode an image payload.

    Performs, in order: size check, extension check, declared MIME check, real
    format sniffing via Pillow, decompression-bomb protection, dimension limits,
    EXIF orientation correction and conversion to an RGB image.
    """
    payload, name, size = _read_bytes(source)
    name = source_name or name
    limit = max_bytes or settings.max_upload_bytes
    declared_mime = declared_mime or getattr(source, "type", None)

    if size == 0:
        raise InvalidImageError("The file is empty.")
    if size > limit:
        raise FileTooLargeError(
            f"The file is {size / (1024 * 1024):.1f} MB; the limit is {limit / (1024 * 1024):.0f} MB."
        )

    extension = _check_extension(name)

    mime = (declared_mime or "").split(";")[0].strip().lower()
    if mime and mime != "application/octet-stream" and mime not in settings.allowed_mime_types:
        raise UnsupportedFormatError(f"Unsupported content type “{mime}”. Use {SUPPORTED_EXTENSIONS_LABEL}.")

    try:
        with Image.open(io.BytesIO(payload)) as probe:
            detected_format = (probe.format or "").upper()
            width, height = probe.size
            probe.verify()
    except UnidentifiedImageError as exc:
        logger.info("Rejected file %s: unrecognised image data", name or "<inline>")
        raise InvalidImageError("The file is not a readable image or is corrupted.") from exc
    except Image.DecompressionBombError as exc:
        raise ImageDimensionError("The image is too large to process safely.") from exc
    except OSError as exc:
        raise InvalidImageError("The image file appears to be corrupted.") from exc

    expected_formats = _EXTENSION_FORMATS.get(extension, ())
    if not expected_formats and extension:
        expected_formats = ()
    if mime in _SAFE_MIME_FORMATS:
        expected_formats = tuple(set(expected_formats) | set(_SAFE_MIME_FORMATS[mime]))
    if detected_format not in {"JPEG", "MPO", "PNG", "WEBP"}:
        raise UnsupportedFormatError(f"Unsupported image format “{detected_format or 'unknown'}”.")
    if extension and expected_formats and detected_format not in expected_formats:
        raise UnsupportedFormatError(
            f"The file content ({detected_format}) does not match its extension ({extension.lstrip('.')})."
        )

    validate_dimensions(width, height)

    if not name:
        # Unnamed payload (raw bytes or a camera capture): derive a safe label
        # from the sniffed format instead of trusting the caller.
        extension_label = "jpg" if detected_format in {"JPEG", "MPO"} else detected_format.lower()
        name = f"image.{extension_label}"

    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            oriented = ImageOps.exif_transpose(image)
            normalised = oriented.convert("RGB")
    except Image.DecompressionBombError as exc:
        raise ImageDimensionError("The image is too large to process safely.") from exc
    except (OSError, ValueError) as exc:
        raise InvalidImageError("The image data could not be decoded.") from exc

    return ValidatedImage(
        image=normalised,
        width=normalised.width,
        height=normalised.height,
        mode=normalised.mode,
        pillow_format=detected_format,
        source_name=name or "image",
        size_bytes=size,
    )


def validate_upload(uploaded_file: Any) -> ValidatedImage:
    """Validate a Streamlit ``UploadedFile`` (or any file-like object)."""
    if uploaded_file is None:
        raise InvalidImageError("No image was provided.")
    return validate_image(
        uploaded_file,
        source_name=getattr(uploaded_file, "name", None),
        declared_mime=getattr(uploaded_file, "type", None),
    )
