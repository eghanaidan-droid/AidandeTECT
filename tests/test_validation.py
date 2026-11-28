"""Image validation, threshold validation and safety limits."""

from __future__ import annotations

import io

import pytest
from app.core.errors import (
    FileTooLargeError,
    ImageDimensionError,
    InvalidImageError,
    UnsupportedFormatError,
    ValidationError,
)
from app.core.validation import (
    validate_confidence,
    validate_dimensions,
    validate_image,
    validate_imgsz,
    validate_iou,
    validate_upload,
)
from PIL import Image


# --------------------------------------------------------------------------- #
# Thresholds
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("value", [0.0, 0.25, 0.5, 0.999, 1.0])
def test_valid_confidence_values(value):
    assert validate_confidence(value) == pytest.approx(round(value, 4))


@pytest.mark.parametrize("value", [-0.01, 1.01, 2, -5])
def test_invalid_confidence_values(value):
    with pytest.raises(ValidationError):
        validate_confidence(value)


@pytest.mark.parametrize("value", ["abc", None, [0.5], float("nan"), float("inf")])
def test_non_numeric_confidence(value):
    with pytest.raises(ValidationError):
        validate_confidence(value)


def test_confidence_rounds_to_four_places():
    assert validate_confidence(0.123456) == 0.1235


@pytest.mark.parametrize("value", [0.1, 0.45, 0.9])
def test_valid_iou_values(value):
    assert validate_iou(value) == pytest.approx(value)


@pytest.mark.parametrize("value", [0.0, 0.04, 0.96, 1.0])
def test_invalid_iou_values(value):
    with pytest.raises(ValidationError):
        validate_iou(value)


@pytest.mark.parametrize("value", [320, 416, 640, 1280, 1600])
def test_valid_imgsz(value):
    assert validate_imgsz(value) == value


@pytest.mark.parametrize("value", [100, 2000, 641, "big"])
def test_invalid_imgsz(value):
    with pytest.raises(ValidationError):
        validate_imgsz(value)


def test_error_messages_name_the_field():
    with pytest.raises(ValidationError) as excinfo:
        validate_confidence(3)
    assert "Confidence" in str(excinfo.value)


# --------------------------------------------------------------------------- #
# Dimensions
# --------------------------------------------------------------------------- #
def test_dimensions_accept_normal_image():
    validate_dimensions(1920, 1080)


@pytest.mark.parametrize(("width", "height"), [(0, 100), (100, 0), (-5, 100)])
def test_dimensions_reject_non_positive(width, height):
    with pytest.raises(ImageDimensionError):
        validate_dimensions(width, height)


def test_dimensions_reject_tiny_image():
    with pytest.raises(ImageDimensionError):
        validate_dimensions(10, 10)


def test_dimensions_reject_oversized(monkeypatch):
    from app.core import config as config_module

    monkeypatch.setattr(config_module.settings, "max_image_dimension", 500, raising=False)
    with pytest.raises(ImageDimensionError):
        validate_dimensions(600, 400)


def test_dimensions_reject_pixel_bomb(monkeypatch):
    from app.core import config as config_module

    monkeypatch.setattr(config_module.settings, "max_image_pixels", 1000, raising=False)
    with pytest.raises(ImageDimensionError) as excinfo:
        validate_dimensions(200, 200)
    assert "megapixel" in str(excinfo.value).lower()


# --------------------------------------------------------------------------- #
# Image payloads
# --------------------------------------------------------------------------- #
def test_valid_png(sample_png_bytes, make_upload):
    validated = validate_image(make_upload(sample_png_bytes, "photo.png", "image/png"))
    assert validated.width == 640 and validated.height == 480
    assert validated.pillow_format == "PNG"
    assert validated.resolution_label == "640 × 480"
    assert validated.mode == "RGB"


def test_valid_jpeg(sample_jpeg_bytes, make_upload):
    validated = validate_upload(make_upload(sample_jpeg_bytes, "photo.jpg", "image/jpeg"))
    assert validated.pillow_format == "JPEG"
    assert validated.source_name == "photo.jpg"


def test_valid_webp(sample_webp_bytes, make_upload):
    validated = validate_image(make_upload(sample_webp_bytes, "photo.webp", "image/webp"))
    assert validated.pillow_format == "WEBP"


def test_raw_bytes_accepted(sample_png_bytes):
    validated = validate_image(sample_png_bytes)
    assert validated.source_name == "image.png"
    assert validated.width == 640


def test_to_rgb_array_shape(sample_png_bytes, make_upload):
    validated = validate_image(make_upload(sample_png_bytes, "photo.png", "image/png"))
    array = validated.to_rgb_array()
    assert array.shape == (480, 640, 3)
    assert array.dtype.name == "uint8"


def test_unsupported_extension(sample_png_bytes, make_upload):
    with pytest.raises(UnsupportedFormatError):
        validate_image(make_upload(sample_png_bytes, "animation.gif", "image/gif"))


def test_unsupported_content_type(sample_png_bytes, make_upload):
    with pytest.raises(UnsupportedFormatError):
        validate_image(make_upload(sample_png_bytes, "photo.png", "application/pdf"))


def test_extension_mismatch(sample_png_bytes, make_upload):
    with pytest.raises(UnsupportedFormatError):
        validate_image(make_upload(sample_png_bytes, "photo.jpg", "image/jpeg"))


def test_corrupted_file(corrupted_bytes, make_upload):
    with pytest.raises(InvalidImageError):
        validate_image(make_upload(corrupted_bytes, "broken.jpg", "image/jpeg"))


def test_empty_file(make_upload):
    with pytest.raises(InvalidImageError) as excinfo:
        validate_image(make_upload(b"", "empty.png", "image/png"))
    assert "empty" in str(excinfo.value).lower()


def test_oversized_payload(sample_png_bytes, make_upload):
    with pytest.raises(FileTooLargeError):
        validate_image(make_upload(sample_png_bytes, "photo.png", "image/png"), max_bytes=10)


def test_none_input():
    with pytest.raises(InvalidImageError):
        validate_upload(None)


def test_truncated_jpeg(sample_jpeg_bytes, make_upload):
    truncated = sample_jpeg_bytes[: len(sample_jpeg_bytes) // 3]
    with pytest.raises(InvalidImageError):
        validate_image(make_upload(truncated, "cut.jpg", "image/jpeg"))


def test_exif_orientation_is_applied():
    image = Image.new("RGB", (120, 60), (10, 20, 30))
    exif = image.getexif()
    exif[274] = 6  # rotate 90° clockwise
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    validated = validate_image(buffer.getvalue(), source_name="rotated.jpg", declared_mime="image/jpeg")
    assert validated.width == 60
    assert validated.height == 120


def test_grayscale_image_is_converted_to_rgb():
    image = Image.new("L", (100, 100), 128)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    validated = validate_image(buffer.getvalue(), source_name="grey.png", declared_mime="image/png")
    assert validated.mode == "RGB"


def test_rgba_png_is_flattened_to_rgb():
    image = Image.new("RGBA", (80, 80), (255, 0, 0, 120))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    validated = validate_image(buffer.getvalue(), source_name="alpha.png", declared_mime="image/png")
    assert validated.mode == "RGB"


def test_minimum_dimension_enforced():
    image = Image.new("RGB", (16, 16), (0, 0, 0))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    with pytest.raises(ImageDimensionError):
        validate_image(buffer.getvalue(), source_name="tiny.png", declared_mime="image/png")
