"""Image processing helpers and preprocessing behaviour."""

from __future__ import annotations

import numpy as np
import pytest
from app.core.image_processing import (
    bgr_to_hex,
    bgr_to_pil,
    box_area,
    box_iou,
    pil_to_bgr,
    pil_to_jpeg_bytes,
    pil_to_png_bytes,
    resize_for_display,
    scale_box,
    square_pad,
)
from PIL import Image


def test_pil_bgr_roundtrip():
    image = Image.new("RGB", (40, 30), (200, 100, 50))
    array = pil_to_bgr(image)
    assert array.shape == (30, 40, 3)
    back = bgr_to_pil(array)
    assert np.array_equal(np.asarray(back), np.asarray(image))


def test_bgr_to_pil_grayscale():
    array = np.full((10, 10), 128, dtype=np.uint8)
    image = bgr_to_pil(array)
    assert image.mode == "L"


def test_png_bytes_are_decodable():
    image = Image.new("RGB", (20, 20), (1, 2, 3))
    payload = pil_to_png_bytes(image)
    assert payload.startswith(b"\x89PNG")
    assert Image.open(__import__("io").BytesIO(payload)).size == (20, 20)


def test_jpeg_bytes_are_decodable():
    image = Image.new("RGB", (20, 20), (1, 2, 3))
    payload = pil_to_jpeg_bytes(image)
    assert payload.startswith(b"\xff\xd8")


def test_bgr_to_hex_roundtrip():
    assert bgr_to_hex((255, 0, 0)) == "#0000FF"
    assert bgr_to_hex((-5, 300, 128)) == "#80FF00"


def test_box_area_and_iou():
    assert box_area((0, 0, 10, 10)) == 100
    assert box_iou((0, 0, 10, 10), (0, 0, 10, 10)) == pytest.approx(1.0)
    assert box_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert box_iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)


def test_box_iou_handles_zero_union():
    assert box_iou((0, 0, 0, 0), (0, 0, 0, 0)) == 0.0


def test_scale_box():
    assert scale_box((10, 10, 20, 20), 2.0, 0.5) == (20, 5, 40, 10)


def test_resize_for_display_downscales_large_images():
    image = Image.new("RGB", (4000, 2000), (0, 0, 0))
    resized = resize_for_display(image, max_side=1000)
    assert max(resized.size) == 1000


def test_resize_for_display_keeps_small_images():
    image = Image.new("RGB", (100, 80), (0, 0, 0))
    assert resize_for_display(image, max_side=1000) is image


def test_square_pad_output_shape():
    frame = np.zeros((100, 200, 3), dtype=np.uint8)
    padded = square_pad(frame, 64)
    assert padded.shape == (64, 64, 3)
