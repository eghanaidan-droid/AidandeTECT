"""Image processing helpers: numpy conversion, annotation and encoding."""

from __future__ import annotations

import io
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from app.core.logging_config import get_logger

logger = get_logger("image_processing")

# Default annotation palette (hex). Chosen for contrast on light and dark photos.
DEFAULT_BOX_HEX = "#2563EB"
PALETTE: tuple[str, ...] = ("#2563EB", "#0F766E", "#B45309", "#7C3AED", "#BE123C", "#0369A1")

_FONT = cv2.FONT_HERSHEY_SIMPLEX


def hex_to_bgr(hex_colour: str) -> tuple[int, int, int]:
    """Convert ``#RRGGBB`` to an OpenCV BGR tuple."""
    value = (hex_colour or DEFAULT_BOX_HEX).strip().lstrip("#")
    if len(value) == 3:
        value = "".join(ch * 2 for ch in value)
    if len(value) != 6:
        value = DEFAULT_BOX_HEX.lstrip("#")
    try:
        r, g, b = (int(value[i : i + 2], 16) for i in (0, 2, 4))
    except ValueError:
        r, g, b = (37, 99, 235)
    return (b, g, r)


def bgr_to_hex(colour: Sequence[int]) -> str:
    b, g, r = (int(max(0, min(255, c))) for c in colour[:3])
    return f"#{r:02X}{g:02X}{b:02X}"


def pil_to_bgr(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(array: np.ndarray) -> Image.Image:
    if array.ndim == 2:
        return Image.fromarray(array.astype(np.uint8), mode="L")
    rgb = cv2.cvtColor(np.ascontiguousarray(array, dtype=np.uint8), cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def pil_to_png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def pil_to_jpeg_bytes(image: Image.Image, quality: int = 92) -> bytes:
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality, optimize=True)
    return buffer.getvalue()


def clamp_box(box: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    """Clamp a float box to integer pixel coordinates inside the image."""
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    x1 = int(max(0, min(round(x1), width)))
    y1 = int(max(0, min(round(y1), height)))
    x2 = int(max(0, min(round(x2), width)))
    y2 = int(max(0, min(round(y2), height)))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return x1, y1, x2, y2


def box_area(box: Sequence[float]) -> float:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def box_iou(first: Sequence[float], second: Sequence[float]) -> float:
    ax1, ay1, ax2, ay2 = (float(v) for v in first[:4])
    bx1, by1, bx2, by2 = (float(v) for v in second[:4])
    inter_w = max(0.0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0.0, min(ay2, by2) - max(ay1, by1))
    intersection = inter_w * inter_h
    union = box_area(first) + box_area(second) - intersection
    return 0.0 if union <= 0 else intersection / union


def scale_box(box: Sequence[float], scale_x: float, scale_y: float) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(v) for v in box[:4])
    return (
        int(round(x1 * scale_x)),
        int(round(y1 * scale_y)),
        int(round(x2 * scale_x)),
        int(round(y2 * scale_y)),
    )


@dataclass(frozen=True)
class DrawingOptions:
    """Controls how detections are rendered on the output image."""

    box_colour: str = DEFAULT_BOX_HEX
    show_boxes: bool = True
    show_confidences: bool = True
    thickness: int | None = None
    font_scale: float | None = None


def _resolve_thickness(width: int, height: int) -> int:
    return max(2, int(round(max(width, height) / 400)))


def draw_detections(
    image_bgr: np.ndarray,
    boxes: Iterable[Sequence[float]],
    confidences: Iterable[float],
    options: DrawingOptions | None = None,
) -> np.ndarray:
    """Draw boxes and optional confidence labels on a copy of the image."""
    opts = options or DrawingOptions()
    canvas = image_bgr.copy()
    if canvas.ndim == 2:
        canvas = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)

    height, width = canvas.shape[:2]
    thickness = opts.thickness or _resolve_thickness(width, height)
    font_scale = opts.font_scale or max(0.45, min(1.6, max(width, height) / 1100))
    colour = hex_to_bgr(opts.box_colour)

    for box, score in zip(boxes, confidences, strict=False):
        if not opts.show_boxes:
            break
        x1, y1, x2, y2 = clamp_box(box, width, height)
        if x2 <= x1 or y2 <= y1:
            continue
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, thickness, cv2.LINE_AA)

        if not opts.show_confidences:
            continue

        label = f"{float(score) * 100:.0f}%"
        (text_w, text_h), baseline = cv2.getTextSize(label, _FONT, font_scale, thickness)
        pad = max(4, thickness + 2)
        label_h = text_h + baseline + pad
        if label_h % 2:
            label_h += 1

        # Place the label inside the box when there is no room above it.
        top = y1 - label_h - pad
        if top < 0:
            top = y1 + pad
        top = min(top, max(0, height - label_h))
        right = min(x1 + text_w + 2 * pad, width)

        overlay = canvas.copy()
        cv2.rectangle(overlay, (x1, top), (right, top + label_h), colour, cv2.FILLED)
        cv2.addWeighted(overlay, 0.92, canvas, 0.08, 0, canvas)

        text_colour = (255, 255, 255)
        text_y = top + text_h + pad // 2
        cv2.putText(canvas, label, (x1 + pad, text_y), _FONT, font_scale, text_colour, thickness, cv2.LINE_AA)

    return canvas


def annotate_image(
    image: Image.Image,
    boxes: Iterable[Sequence[float]],
    confidences: Iterable[float],
    options: DrawingOptions | None = None,
) -> Image.Image:
    """Convenience wrapper: PIL in, annotated PIL out."""
    bgr = pil_to_bgr(image)
    annotated = draw_detections(bgr, boxes, confidences, options)
    return bgr_to_pil(annotated)


def resize_for_display(image: Image.Image, max_side: int = 1600) -> Image.Image:
    """Downscale very large images for smoother preview rendering."""
    if max(image.size) <= max_side:
        return image
    ratio = max_side / max(image.size)
    size = (max(1, int(image.width * ratio)), max(1, int(image.height * ratio)))
    return image.resize(size, Image.LANCZOS)


def square_pad(image_bgr: np.ndarray, target: int) -> np.ndarray:
    """Letterbox an image into a ``target`` square (useful for thumbnails)."""
    height, width = image_bgr.shape[:2]
    scale = min(target / max(width, 1), target / max(height, 1))
    new_w, new_h = max(1, int(width * scale)), max(1, int(height * scale))
    resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.full((target, target, 3), 15, dtype=np.uint8)
    top = (target - new_h) // 2
    left = (target - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas
