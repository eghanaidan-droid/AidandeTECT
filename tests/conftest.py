"""Shared pytest fixtures.

Detections used in tests are synthetic fixtures. They exist only to exercise the
parsing/rendering code paths and are never shown to application users.
"""

from __future__ import annotations

import io
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------------------------------- #
# Image fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture
def rgb_image() -> Image.Image:
    return Image.new("RGB", (640, 480), (128, 140, 160))


@pytest.fixture
def sample_png_bytes(rgb_image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    rgb_image.save(buffer, format="PNG")
    return buffer.getvalue()


@pytest.fixture
def sample_jpeg_bytes(rgb_image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    rgb_image.save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


@pytest.fixture
def sample_webp_bytes(rgb_image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    rgb_image.save(buffer, format="WEBP")
    return buffer.getvalue()


@pytest.fixture
def corrupted_bytes() -> bytes:
    return b"this is definitely not an image" * 8


class FakeUpload:
    """Minimal stand-in for Streamlit's ``UploadedFile``."""

    def __init__(self, payload: bytes, name: str = "photo.jpg", mime: str = "image/jpeg") -> None:
        self._payload = payload
        self.name = name
        self.type = mime
        self.size = len(payload)

    def getvalue(self) -> bytes:
        return self._payload

    def read(self) -> bytes:
        return self._payload


@pytest.fixture
def make_upload():
    def _make(payload: bytes, name: str = "photo.jpg", mime: str = "image/jpeg") -> FakeUpload:
        return FakeUpload(payload, name, mime)

    return _make


# --------------------------------------------------------------------------- #
# Mocked inference output
# --------------------------------------------------------------------------- #
class FakeTensor:
    """Small torch-tensor look-alike exposing ``.cpu().numpy()``."""

    def __init__(self, array: Any) -> None:
        self._array = np.asarray(array, dtype=np.float32)

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self._array


@dataclass
class FakeBoxes:
    xyxy: FakeTensor
    conf: FakeTensor
    cls: FakeTensor
    data: FakeTensor | None = None


@dataclass
class FakeResult:
    boxes: FakeBoxes | None


def make_boxes(boxes: list[list[float]], confidences: list[float], classes: list[int] | None = None) -> FakeBoxes:
    classes = classes or [0] * len(boxes)
    return FakeBoxes(
        xyxy=FakeTensor(boxes),
        conf=FakeTensor(confidences),
        cls=FakeTensor(classes),
    )


@pytest.fixture
def fake_result_factory():
    def _factory(boxes: list[list[float]], confidences: list[float], classes: list[int] | None = None) -> FakeResult:
        return FakeResult(boxes=make_boxes(boxes, confidences, classes))

    return _factory


@pytest.fixture
def two_face_results(fake_result_factory) -> list[FakeResult]:
    return [fake_result_factory([[10, 20, 110, 140], [200, 60, 320, 210]], [0.91, 0.72])]


@pytest.fixture
def single_face_results(fake_result_factory) -> list[FakeResult]:
    return [fake_result_factory([[50, 50, 150, 150]], [0.88])]


@pytest.fixture
def empty_results() -> list[FakeResult]:
    return [FakeResult(boxes=None)]


# --------------------------------------------------------------------------- #
# Mocked model + detector
# --------------------------------------------------------------------------- #
class FakeYOLO:
    """Captures predict() calls and returns pre-baked results."""

    def __init__(self, results: list[Any] | None = None, *, task: str = "detect", names: dict | None = None) -> None:
        self.results = results if results is not None else []
        self.task = task
        self.names = names if names is not None else {0: "face"}
        self.predict_calls: list[dict[str, Any]] = []
        self.raise_on_predict = False

    def predict(self, **kwargs: Any):
        if self.raise_on_predict:
            raise RuntimeError("simulated inference failure")
        self.predict_calls.append(kwargs)
        return self.results

    def to(self, device: str):  # pragma: no cover - exercised via load_model mock
        self.device = device
        return self


@pytest.fixture
def fake_yolo(two_face_results):
    return FakeYOLO(two_face_results)


@pytest.fixture
def loaded_model_stub(fake_yolo):
    from app.core.model_loader import LoadedModel

    return LoadedModel(
        model=fake_yolo,
        path=PROJECT_ROOT / "models" / "best.pt",
        device="cpu",
        device_label="CPU",
        load_duration_ms=12.0,
        class_names={0: "face"},
        task="detect",
    )


@pytest.fixture
def detector(loaded_model_stub):
    from app.core.detector import DetectionOptions, FaceDetector

    return FaceDetector(loaded_model_stub, DetectionOptions(confidence=0.3, iou=0.45, imgsz=640))


# --------------------------------------------------------------------------- #
# Fake Streamlit session state
# --------------------------------------------------------------------------- #
class FakeSessionState(dict):
    """Dictionary that also supports attribute access, like st.session_state."""

    def __getattr__(self, item: str) -> Any:
        try:
            return self[item]
        except KeyError as exc:  # pragma: no cover - mirrors Streamlit
            raise AttributeError(item) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    def __delattr__(self, item: str) -> None:
        self.pop(item, None)


@pytest.fixture
def fake_state(monkeypatch):
    """Patch ``streamlit.session_state`` with an isolated dict per test."""
    import streamlit as st

    state = FakeSessionState()
    monkeypatch.setattr(st, "session_state", state, raising=False)
    return state


@pytest.fixture
def temp_model_dir(tmp_path, monkeypatch):
    """Point the application at a temporary models directory."""
    from app.core import config as config_module

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    model_path = models_dir / "best.pt"
    monkeypatch.setattr(config_module.settings, "model_path", model_path, raising=False)
    monkeypatch.setattr(config_module, "DEFAULT_MODEL_PATH", model_path, raising=False)
    return model_path


@pytest.fixture
def valid_weight_file(temp_model_dir) -> Path:
    """A fake weight file with a valid Ultralytics header (NOT a real model)."""
    temp_model_dir.write_bytes(b"PK\x03\x04" + b"\x00" * 2048)
    return temp_model_dir
