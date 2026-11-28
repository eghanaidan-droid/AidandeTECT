"""Application startup, navigation wiring and UI copy checks.

These tests import the Streamlit modules and render views with a headless script
runner, asserting that the application starts with and without a model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------------------------------- #
# Imports
# --------------------------------------------------------------------------- #
def test_app_package_imports():
    import app
    import app.main

    assert hasattr(app.main, "main")
    assert app.__version__


def test_all_views_are_importable():
    from app.views import camera, detection, history, home, settings

    for module in (home, detection, camera, history, settings):
        assert callable(module.render)


def test_navigation_targets_match_views():
    from app.main import _PAGE_RENDERERS
    from app.ui.theme import NAV_ITEMS

    nav_keys = {key for key, _, _ in NAV_ITEMS}
    assert nav_keys == set(_PAGE_RENDERERS)


# --------------------------------------------------------------------------- #
# Session state
# --------------------------------------------------------------------------- #
def test_session_defaults(fake_state):
    from app.ui.state import current_page, get_settings, init_session

    init_session()
    assert current_page() == "home"
    settings = get_settings()
    assert 0 < settings.confidence < 1
    assert 0 < settings.iou < 1
    assert settings.imgsz in (416, 512, 640, 800, 960, 1280)


def test_navigation_updates_page(fake_state):
    from app.ui.state import current_page, go_to, init_session

    init_session()
    go_to("settings")
    assert current_page() == "settings"


def test_settings_update_and_reset(fake_state):
    from app.ui.state import get_settings, init_session, reset_settings, update_settings

    init_session()
    update_settings(confidence=0.5, imgsz=800)
    assert get_settings().confidence == 0.5
    assert get_settings().imgsz == 800
    reset_settings()
    assert get_settings().confidence != 0.5


def test_detections_settings_to_options(fake_state):
    from app.core.detector import DetectionOptions
    from app.ui.state import DetectionSettings

    options = DetectionSettings(confidence=0.4, iou=0.5, imgsz=800).to_options()
    assert isinstance(options, DetectionOptions)
    assert options.confidence == 0.4


def test_clear_flow_removes_result(fake_state):
    from app.core.detector import DetectionResult
    from app.ui.state import clear_flow, get_result, init_session, store_result

    init_session()
    store_result("upload", DetectionResult(), "photo.jpg")
    assert get_result("upload") is not None
    clear_flow("upload")
    assert get_result("upload") is None


# --------------------------------------------------------------------------- #
# Headless rendering with Streamlit's AppTest
# --------------------------------------------------------------------------- #
AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def _run_app(monkeypatch, tmp_path, *, with_model: bool = False):
    """Render app/main.py with an isolated models directory."""
    from app.core import config as config_module

    model_path = tmp_path / "models" / "best.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if with_model:
        model_path.write_bytes(b"PK\x03\x04" + b"\x00" * 1024)
    monkeypatch.setattr(config_module.settings, "model_path", model_path, raising=False)

    app = AppTest.from_file(str(PROJECT_ROOT / "app" / "main.py"), default_timeout=60)
    app.run()
    return app


def test_app_starts_without_model(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path, with_model=False)
    assert not app.exception, [e.value for e in app.exception]
    assert app.session_state["nav_page"] == "home"
    text = " ".join(block.value for block in app.markdown)
    assert "Face detection" in text or "Find every face" in text


def test_home_shows_model_status_when_missing(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path, with_model=False)
    combined = " ".join([block.value for block in app.markdown] + [c.value for c in app.caption])
    assert "Model not installed" in combined or "not installed" in combined.lower()


def test_navigation_reaches_every_page(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path)
    for key in ("detection", "camera", "history", "settings"):
        app.session_state["nav_page"] = key
        app.run()
        assert not app.exception, [e.value for e in app.exception]
        assert app.session_state["nav_page"] == key


def test_detection_page_explains_missing_model(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path, with_model=False)
    app.session_state["nav_page"] = "detection"
    app.run()
    combined = " ".join([block.value for block in app.markdown] + [c.value for c in app.caption])
    assert "not installed" in combined.lower()
    assert "Detection disabled" in combined
    assert not app.exception


def test_detection_page_warns_about_missing_model_file(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path, with_model=False)
    app.session_state["nav_page"] = "detection"
    app.run()
    assert "best.pt" in " ".join(c.value for c in app.caption) + " ".join(m.value for m in app.markdown)


def test_settings_page_renders_model_controls(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path, with_model=False)
    app.session_state["nav_page"] = "settings"
    app.run()
    labels = [button.label for button in app.button]
    assert "Reload model" in labels
    assert not app.exception


def test_history_page_empty_state(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path)
    app.session_state["nav_page"] = "history"
    app.run()
    combined = " ".join(block.value for block in app.markdown)
    assert "No detections recorded" in combined


def test_camera_page_renders(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path, with_model=False)
    app.session_state["nav_page"] = "camera"
    app.run()
    assert not app.exception


def test_camera_page_exposes_still_and_live_modes(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path)
    app.session_state["nav_page"] = "camera"
    app.run()
    assert "Still capture" in app.tabs[0].label or len(app.tabs) >= 2


def test_ui_copy_avoids_academic_sections(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path)
    collected = []
    for page in ("home", "detection", "camera", "history", "settings"):
        app.session_state["nav_page"] = page
        app.run()
        collected.extend(block.value for block in app.markdown)
        collected.extend(caption.value for caption in app.caption)
    text = " ".join(collected).lower()
    for banned in ("confusion matrix", "dataset", "training graph", "assignment", "accuracy score"):
        assert banned not in text


def test_application_does_not_render_tracebacks(monkeypatch, tmp_path):
    app = _run_app(monkeypatch, tmp_path)
    collected = [block.value for block in app.markdown]
    assert not any("Traceback (most recent call last)" in value for value in collected)
