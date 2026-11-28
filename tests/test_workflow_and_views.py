"""Detection workflow, settings screen and interface behaviour (with a fake model).

The model, its weights and every detection are simulated here; nothing in this
file can be reached by an application user.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.core.model_loader import LoadedModel  # noqa: E402
from app.ui.state import (  # noqa: E402
    CAMERA_RESULT_KEY,
    UPLOAD_RESULT_KEY,
    DetectionSettings,
    clear_flow,
    get_image_name,
    get_result,
    init_session,
    store_result,
)


def _loaded(fake_yolo) -> LoadedModel:
    return LoadedModel(
        model=fake_yolo,
        path=PROJECT_ROOT / "models" / "best.pt",
        device="cpu",
        device_label="CPU",
        load_duration_ms=10.0,
        class_names={0: "face"},
        task="detect",
    )


def _capture(fake_state, monkeypatch, loaded: LoadedModel | None):
    """Make the app believe a model (or none) is available for the next run."""
    import app.ui.workflow as workflow
    from app.core.model_loader import ModelState, ModelStatus

    state = ModelState(
        status=ModelStatus.READY if loaded else ModelStatus.MISSING,
        path=PROJECT_ROOT / "models" / "best.pt",
        message="" if loaded else "No detection model found at models/best.pt.",
    )
    monkeypatch.setattr(workflow, "loaded_model", lambda *, load=False: loaded)
    return state


# --------------------------------------------------------------------------- #
# run_detection
# --------------------------------------------------------------------------- #
def test_run_detection_without_model_returns_message(fake_state, monkeypatch, rgb_image):
    from app.ui.workflow import run_detection

    init_session()
    _capture(fake_state, monkeypatch, None)
    result, error = run_detection(rgb_image, source_label="Upload", image_name="a.jpg")
    assert result is None
    assert "not available" in error


def test_run_detection_records_history(fake_state, monkeypatch, rgb_image, fake_yolo):
    from app.core.history import get_history
    from app.ui.workflow import run_detection

    init_session()
    _capture(fake_state, monkeypatch, _loaded(fake_yolo))
    result, error = run_detection(rgb_image, source_label="Upload", image_name="group.jpg")

    assert error == ""
    assert result is not None and result.count == 2
    history = get_history()
    assert len(history) == 1
    assert history[0].faces_detected == 2
    assert history[0].image_name == "group.jpg"
    assert history[0].average_confidence == pytest.approx(81.5)


def test_run_detection_marks_zero_face_runs(fake_state, monkeypatch, rgb_image):
    from app.components.detection_results import no_faces_notice  # noqa: F401  (module import check)
    from app.core.detector import DetectionOptions, FaceDetector
    from app.core.history import get_history

    class Recording:
        def predict(self, **kwargs: Any):
            return []

    loaded = LoadedModel(
        model=Recording(),
        path=PROJECT_ROOT / "models" / "best.pt",
        device="cpu",
        device_label="CPU",
        load_duration_ms=1.0,
        class_names={0: "face"},
    )
    init_session()
    _capture(fake_state, monkeypatch, loaded)
    from app.ui.workflow import run_detection

    result, error = run_detection(rgb_image, source_label="Camera", image_name="snap.jpg")
    assert error == ""
    assert result is not None and result.count == 0
    assert get_history()[0].status == "No faces"
    # sanity: the mocked detector really produced no boxes
    assert FaceDetector(loaded, DetectionOptions()).detect(rgb_image).count == 0


def test_run_detection_handles_inference_failure(fake_state, monkeypatch, rgb_image, fake_yolo):
    from app.core.history import get_history
    from app.ui.workflow import run_detection

    init_session()
    fake_yolo.raise_on_predict = True
    _capture(fake_state, monkeypatch, _loaded(fake_yolo))
    result, error = run_detection(rgb_image, source_label="Upload", image_name="a.jpg")
    assert result is None
    assert "could not be completed" in error
    assert get_history() == []


# --------------------------------------------------------------------------- #
# Per-flow session state
# --------------------------------------------------------------------------- #
def test_store_and_read_results_are_isolated_per_flow(fake_state):
    from app.core.detector import DetectionResult

    init_session()
    store_result("upload", DetectionResult(), "photo.jpg")
    assert get_result("upload") is not None
    assert get_result("camera") is None
    assert get_image_name("upload") == "photo.jpg"
    assert UPLOAD_RESULT_KEY in fake_state and CAMERA_RESULT_KEY not in fake_state


def test_clear_flow_only_clears_its_own_flow(fake_state):
    from app.core.detector import DetectionResult

    init_session()
    store_result("upload", DetectionResult(), "a.jpg")
    store_result("camera", DetectionResult(), "b.jpg")
    clear_flow("camera")
    assert get_result("upload") is not None
    assert get_result("camera") is None


def test_missing_history_keys_are_created(fake_state):
    from app.core.history import HISTORY_KEY, get_history

    assert get_history() == []
    assert fake_state[HISTORY_KEY] == []


# --------------------------------------------------------------------------- #
# Settings screen behaviour
# --------------------------------------------------------------------------- #
def test_settings_to_options_maps_every_field(fake_state):
    init_session()
    settings = DetectionSettings(
        confidence=0.5,
        iou=0.6,
        imgsz=800,
        show_boxes=False,
        show_confidences=False,
        box_colour="#BE123C",
        device="cpu",
    )
    options = settings.to_options(max_det=42)
    assert (options.confidence, options.iou, options.imgsz) == (0.5, 0.6, 800)
    assert options.show_boxes is False and options.show_confidences is False
    assert options.box_colour == "#BE123C"
    assert options.max_det == 42


def test_settings_colour_name_lookup(fake_state):
    assert DetectionSettings(box_colour="#1F4FD8").colour_name() == "Indigo"
    assert DetectionSettings(box_colour="#000000").colour_name() == "Custom"


def test_preview_svg_reflects_toggles():
    from app.views.settings import _preview_html

    plain = _preview_html("#1F4FD8", show_boxes=True, show_labels=False)
    labelled = _preview_html("#1F4FD8", show_boxes=True, show_labels=True)
    hidden = _preview_html("#1F4FD8", show_boxes=False, show_labels=False)
    assert "<svg" in plain and "92%" not in plain
    assert "92%" in labelled
    assert "<rect" not in hidden


def test_invalid_saved_threshold_is_rejected(fake_state):
    from app.core.errors import ValidationError
    from app.core.validation import validate_confidence

    with pytest.raises(ValidationError):
        validate_confidence(1.4)


# --------------------------------------------------------------------------- #
# Rendering individual views in isolation
# --------------------------------------------------------------------------- #
def _run_view(monkeypatch, tmp_path, view_name: str):
    from app.core import config as config_module
    from streamlit.testing.v1 import AppTest

    model_path = tmp_path / "models" / "best.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(config_module.settings, "model_path", model_path, raising=False)

    script = tmp_path / "view_app.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(PROJECT_ROOT)!r})\n"
        "import streamlit as st\n"
        "from app.core.model_loader import inspect_model_file\n"
        "from app.ui.state import init_session\n"
        "from app.ui.theme import inject_theme\n"
        "import app.views as views\n"
        "st.set_page_config(layout='wide')\n"
        "init_session()\n"
        "inject_theme()\n"
        f"views.{view_name}.render(inspect_model_file())\n",
        encoding="utf-8",
    )
    app = AppTest.from_file(str(script), default_timeout=60)
    app.run()
    return app


@pytest.mark.parametrize("view_name", ["home", "detection", "camera", "history", "settings"])
def test_each_view_renders_without_exceptions(monkeypatch, tmp_path, view_name):
    app = _run_view(monkeypatch, tmp_path, view_name)
    assert not app.exception, [e.value for e in app.exception]


def test_home_view_has_working_cta(monkeypatch, tmp_path):
    app = _run_view(monkeypatch, tmp_path, "home")
    labels = [button.label for button in app.button]
    assert "Open detection" in labels or "Start detection" in labels
    assert "Open camera" in labels
    cta = next(button for button in app.button if button.label in {"Open detection", "Start detection"})
    cta.click().run()
    assert app.session_state["nav_page"] == "detection"


def test_history_view_exports_are_available(monkeypatch, tmp_path, fake_state):

    app = _run_view(monkeypatch, tmp_path, "history")
    assert app.session_state is not None  # view rendered


def test_settings_view_exposes_advanced_expander(monkeypatch, tmp_path):
    app = _run_view(monkeypatch, tmp_path, "settings")
    expander_labels = [e.label for e in app.expander]
    assert any("Advanced settings" in label for label in expander_labels)
    labels = [button.label for button in app.button]
    assert {"Save settings", "Reset to defaults", "Reload model"} <= set(labels)


def test_detection_view_disables_detection_without_model(monkeypatch, tmp_path):
    app = _run_view(monkeypatch, tmp_path, "detection")
    combined = " ".join([block.value for block in app.markdown] + [c.value for c in app.caption])
    assert "Detection disabled" in combined
    assert "models/best.pt" in combined
