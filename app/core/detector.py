"""Face detection engine built on Ultralytics YOLO.

The engine is UI-agnostic: it accepts a Pillow image and returns a structured
result object. Every number it reports comes from the model output.
"""

from __future__ import annotations

import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from PIL import Image

from app.core.errors import InferenceError, ValidationError
from app.core.image_processing import (
    DrawingOptions,
    annotate_image,
    bgr_to_pil,
    clamp_box,
    pil_to_bgr,
)
from app.core.logging_config import get_logger
from app.core.model_loader import LoadedModel
from app.core.validation import validate_confidence, validate_imgsz, validate_iou

logger = get_logger("detector")


@dataclass(frozen=True)
class Detection:
    """A single detected face."""

    index: int
    box: tuple[float, float, float, float]
    confidence: float
    class_id: int = 0
    class_name: str = "face"

    @property
    def confidence_percent(self) -> float:
        return round(self.confidence * 100, 1)

    @property
    def label(self) -> str:
        return f"Face {self.index}"

    @property
    def width(self) -> float:
        return max(0.0, self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return max(0.0, self.box[3] - self.box[1])

    def as_row(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.box
        return {
            "Face": self.index,
            "Confidence": f"{self.confidence_percent:.1f}%",
            "X1": int(round(x1)),
            "Y1": int(round(y1)),
            "X2": int(round(x2)),
            "Y2": int(round(y2)),
            "Width": int(round(self.width)),
            "Height": int(round(self.height)),
        }


@dataclass
class DetectionResult:
    """Structured output of a single detection run."""

    detections: list[Detection] = field(default_factory=list)
    annotated_image: Image.Image | None = None
    original_size: tuple[int, int] = (0, 0)
    inference_ms: float = 0.0
    total_ms: float = 0.0
    confidence_threshold: float = 0.0
    iou_threshold: float = 0.0
    imgsz: int = 640
    device_label: str = "CPU"
    source_label: str = "Image"
    model_path: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def count(self) -> int:
        return len(self.detections)

    @property
    def has_faces(self) -> bool:
        return self.count > 0

    @property
    def status(self) -> str:
        if self.count == 0:
            return "No faces"
        return "Detected" if self.count else "Failed"

    @property
    def count_label(self) -> str:
        if self.count == 1:
            return "1 face detected"
        return f"{self.count} faces detected"

    @property
    def mean_confidence(self) -> float:
        """Mean confidence across detections in the 0-1 range (0 when empty)."""
        if not self.detections:
            return 0.0
        return sum(d.confidence for d in self.detections) / len(self.detections)

    @property
    def mean_confidence_percent(self) -> float:
        return round(self.mean_confidence * 100, 1)

    @property
    def highest_confidence(self) -> float:
        if not self.detections:
            return 0.0
        return max(d.confidence for d in self.detections)

    @property
    def inference_label(self) -> str:
        if self.inference_ms >= 1000:
            return f"{self.inference_ms / 1000:.2f} s"
        return f"{self.inference_ms:.0f} ms"

    @property
    def confidence_range_label(self) -> str:
        if not self.detections:
            return "—"
        scores = [d.confidence_percent for d in self.detections]
        if len(scores) == 1:
            return f"{scores[0]:.1f}%"
        return f"{min(scores):.1f}% – {max(scores):.1f}%"

    def to_history_record(self) -> dict[str, Any]:
        return {
            "faces": self.count,
            "average_confidence": self.mean_confidence_percent,
            "inference_ms": round(self.inference_ms, 1),
            "status": self.status,
            "source": self.source_label,
        }

    def table_rows(self) -> list[dict[str, Any]]:
        return [d.as_row() for d in self.detections]


# --------------------------------------------------------------------------- #
# Result parsing
# --------------------------------------------------------------------------- #
def _to_numpy(value: Any) -> np.ndarray:
    """Convert torch tensors, lists or arrays to a 2-D float NumPy array."""
    if value is None:
        return np.empty((0, 4), dtype=np.float32)
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    array = np.asarray(value, dtype=np.float32)
    if array.ndim == 0:
        return array.reshape(1, 1)
    if array.ndim == 1:
        # A single box -> [[x1, y1, x2, y2]]
        return array.reshape(1, -1)
    return array


def _extract_boxes(result: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pull xyxy, confidence and class arrays out of one result object."""
    boxes = getattr(result, "boxes", None)
    if boxes is None:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    xyxy = getattr(boxes, "xyxy", None)
    if xyxy is None:
        data = getattr(boxes, "data", None)
        if data is None:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        matrix = _to_numpy(data)
        if matrix.size == 0:
            return (
                np.empty((0, 4), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
            )
        return matrix[:, :4], matrix[:, 4], matrix[:, 5] if matrix.shape[1] > 5 else np.zeros(len(matrix))

    xyxy_array = _to_numpy(xyxy)
    conf = _to_numpy(getattr(boxes, "conf", None)).reshape(-1)
    cls = _to_numpy(getattr(boxes, "cls", None)).reshape(-1)

    if xyxy_array.size == 0:
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
            np.empty((0,), dtype=np.float32),
        )

    count = xyxy_array.shape[0]
    if conf.size < count:
        conf = np.concatenate([conf, np.ones(count - conf.size, dtype=np.float32)])
    if cls.size < count:
        cls = np.concatenate([cls, np.zeros(count - cls.size, dtype=np.float32)])
    return xyxy_array[:, :4], conf[:count], cls[:count]


def parse_results(
    results: Iterable[Any],
    *,
    width: int,
    height: int,
    confidence_threshold: float | None = None,
    class_names: dict[int, str] | None = None,
) -> list[Detection]:
    """Convert raw Ultralytics results into validated :class:`Detection` objects.

    Boxes are clamped to the image bounds, degenerate boxes are dropped, optional
    confidence filtering is applied and detections are ordered by confidence.
    """
    names = class_names or {}
    collected: list[tuple[float, float, float, float, float, int, str]] = []

    for result in results or []:
        xyxy, conf, cls = _extract_boxes(result)
        for box, score, class_id in zip(xyxy, conf, cls, strict=False):
            score_value = float(score)
            if not np.isfinite(score_value):
                continue
            if confidence_threshold is not None and score_value < confidence_threshold:
                continue
            x1, y1, x2, y2 = clamp_box(box, width, height)
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue
            class_index = int(class_id)
            collected.append(
                (
                    float(x1),
                    float(y1),
                    float(x2),
                    float(y2),
                    score_value,
                    class_index,
                    names.get(class_index, "face"),
                )
            )

    collected.sort(key=lambda item: item[4], reverse=True)

    detections: list[Detection] = []
    for position, (x1, y1, x2, y2, score, class_index, class_name) in enumerate(collected, start=1):
        detections.append(
            Detection(
                index=position,
                box=(x1, y1, x2, y2),
                confidence=min(1.0, max(0.0, score)),
                class_id=class_index,
                class_name=class_name,
            )
        )
    return detections


@dataclass(frozen=True)
class DetectionOptions:
    """Runtime options for a detection run."""

    confidence: float = 0.35
    iou: float = 0.45
    imgsz: int = 640
    max_det: int = 300
    show_boxes: bool = True
    show_confidences: bool = True
    box_colour: str = "#2563EB"

    def validated(self) -> DetectionOptions:
        return DetectionOptions(
            confidence=validate_confidence(self.confidence),
            iou=validate_iou(self.iou),
            imgsz=validate_imgsz(self.imgsz),
            max_det=int(max(1, min(int(self.max_det), 3000))),
            show_boxes=bool(self.show_boxes),
            show_confidences=bool(self.show_confidences),
            box_colour=self.box_colour,
        )

    def drawing(self) -> DrawingOptions:
        return DrawingOptions(
            box_colour=self.box_colour,
            show_boxes=self.show_boxes,
            show_confidences=self.show_confidences,
        )


class FaceDetector:
    """Wraps a loaded Ultralytics model with a predictable detection contract."""

    def __init__(self, loaded_model: LoadedModel, options: DetectionOptions | None = None) -> None:
        self.loaded = loaded_model
        self.options = (options or DetectionOptions()).validated()

    # -- helpers ----------------------------------------------------------- #
    def _infer(self, image: Image.Image) -> list[Any]:
        opts = self.options
        return self.loaded.model.predict(
            source=np.asarray(image.convert("RGB")),
            conf=opts.confidence,
            iou=opts.iou,
            imgsz=opts.imgsz,
            max_det=opts.max_det,
            device=self.loaded.device,
            verbose=False,
        )

    def detect(self, image: Image.Image, *, source_label: str = "Upload") -> DetectionResult:
        """Run detection on a Pillow image and return an annotated result."""
        if image is None:
            raise ValidationError("No image was provided for detection.")

        started = time.perf_counter()
        try:
            raw_results = self._infer(image)
        except Exception as exc:
            logger.exception("Inference failed for %s image", source_label)
            raise InferenceError(
                "Face detection could not be completed for this image. Try a different image or a lower inference size."
            ) from exc
        inference_ms = (time.perf_counter() - started) * 1000

        width, height = image.size
        detections = parse_results(
            raw_results,
            width=width,
            height=height,
            confidence_threshold=self.options.confidence,
            class_names=self.loaded.class_names,
        )

        annotated = annotate_image(
            image,
            [d.box for d in detections],
            [d.confidence for d in detections],
            self.options.drawing(),
        )
        total_ms = (time.perf_counter() - started) * 1000

        warnings: list[str] = []
        if len(self.loaded.class_names) > 1:
            warnings.append(
                "This model reports more than one class; every detection is treated and labelled as a face."
            )

        logger.info(
            "Detection complete: %d face(s), %.1f ms, source=%s",
            len(detections),
            inference_ms,
            source_label,
        )

        return DetectionResult(
            detections=detections,
            annotated_image=annotated,
            original_size=(width, height),
            inference_ms=inference_ms,
            total_ms=total_ms,
            confidence_threshold=self.options.confidence,
            iou_threshold=self.options.iou,
            imgsz=self.options.imgsz,
            device_label=self.loaded.device_label,
            source_label=source_label,
            model_path=str(self.loaded.path),
            warnings=warnings,
        )

    def detect_bgr(self, image_bgr: Sequence[np.ndarray], *, source_label: str = "Camera") -> DetectionResult:
        """Detect on an OpenCV BGR frame."""
        if image_bgr is None:
            raise ValidationError("No frame was provided for detection.")
        rgb = image_bgr[:, :, ::-1] if image_bgr.ndim == 3 else image_bgr
        pil_image = Image.fromarray(np.ascontiguousarray(rgb.astype(np.uint8)))
        return self.detect(pil_image, source_label=source_label)


def warm_up(detector: FaceDetector) -> None:
    """Run a tiny inference so the first real request is not slowed by setup."""
    try:
        canvas = np.full((320, 320, 3), 118, dtype=np.uint8)
        detector.loaded.model.predict(
            source=canvas,
            conf=0.5,
            imgsz=320,
            device=detector.loaded.device,
            verbose=False,
        )
    except Exception:  # pragma: no cover - warm-up is best effort
        logger.debug("Model warm-up skipped.")


def build_detector(loaded: LoadedModel | None, options: DetectionOptions | None = None) -> FaceDetector:
    """Create a detector or raise a clear error when the model is unavailable."""
    from app.core.errors import ModelNotFoundError

    if loaded is None:
        raise ModelNotFoundError(
            "The detection model has not been installed. Place best.pt in the models folder and reload."
        )
    return FaceDetector(loaded, options)


def crop_faces(image: Image.Image, detections: Iterable[Detection]) -> list[Image.Image]:
    """Return cropped face thumbnails (used in the results gallery)."""
    crops: list[Image.Image] = []
    width, height = image.size
    for detection in detections:
        x1, y1, x2, y2 = clamp_box(detection.box, width, height)
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        crops.append(image.crop((x1, y1, x2, y2)))
    return crops


__all__ = [
    "Detection",
    "DetectionOptions",
    "DetectionResult",
    "FaceDetector",
    "bgr_to_pil",
    "build_detector",
    "crop_faces",
    "parse_results",
    "pil_to_bgr",
    "warm_up",
]
