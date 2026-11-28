"""Model discovery, validation, device selection and caching."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest
from app.core import model_loader
from app.core.errors import ModelLoadError, ModelNotFoundError
from app.core.model_loader import (
    ModelCache,
    ModelStatus,
    detect_device,
    inspect_model_file,
    list_devices,
    load_model,
    resolve_model_path,
)


# --------------------------------------------------------------------------- #
# inspect_model_file
# --------------------------------------------------------------------------- #
def test_missing_model_reports_missing(temp_model_dir):
    state = inspect_model_file()
    assert state.status is ModelStatus.MISSING
    assert state.available is False
    assert "models" in state.path.name or state.path.name == "best.pt"
    assert state.size_label == "—"
    assert state.modified_label == "—"


def test_valid_header_reports_ready(valid_weight_file):
    state = inspect_model_file()
    assert state.status is ModelStatus.READY
    assert state.available is True
    assert state.size_bytes > 0


def test_empty_file_is_invalid(temp_model_dir):
    temp_model_dir.write_bytes(b"")
    state = inspect_model_file()
    assert state.status is ModelStatus.INVALID
    assert "empty" in state.message.lower()


def test_garbage_file_is_invalid(temp_model_dir):
    temp_model_dir.write_bytes(b"not a checkpoint at all")
    state = inspect_model_file()
    assert state.status is ModelStatus.INVALID
    assert state.available is False


def test_oversized_file_is_rejected(valid_weight_file, monkeypatch):
    from app.core import config as config_module

    monkeypatch.setattr(config_module.settings, "model_max_bytes", 16, raising=False)
    state = inspect_model_file()
    assert state.status is ModelStatus.INVALID
    assert "limit" in state.message.lower()


def test_directory_path_is_invalid(temp_model_dir):
    directory = temp_model_dir.parent / "a_directory.pt"
    directory.mkdir()
    state = inspect_model_file(directory)
    assert state.status is ModelStatus.INVALID


def test_resolve_model_path_absolute_and_relative():
    absolute = resolve_model_path(Path("/tmp/custom/best.pt"))
    assert absolute.is_absolute() and absolute.name == "best.pt"
    relative = resolve_model_path("weights/custom.pt")
    assert relative.name == "custom.pt"
    assert relative.is_absolute()


def test_size_label_formatting(valid_weight_file):
    valid_weight_file.write_bytes(b"PK\x03\x04" + b"\x00" * 4096)
    state = inspect_model_file()
    assert state.size_label.endswith("KB") or state.size_label.endswith("MB")


# --------------------------------------------------------------------------- #
# Device selection
# --------------------------------------------------------------------------- #
def test_detect_device_cpu_is_forced():
    device, label = detect_device("cpu")
    assert device == "cpu"
    assert "CPU" in label


def test_detect_device_auto_returns_known_device():
    device, label = detect_device("auto")
    assert device in {"cpu", "cuda:0", "mps"}
    assert label


def test_detect_device_cuda_falls_back_without_gpu():
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():  # pragma: no cover - GPU machines
        pytest.skip("CUDA available on this machine")
    device, label = detect_device("cuda")
    assert device == "cpu"
    assert "CUDA" in label


def test_list_devices_includes_cpu_and_auto():
    options = dict(list_devices())
    assert "auto" in options
    assert options["cpu"] == "CPU"


# --------------------------------------------------------------------------- #
# load_model
# --------------------------------------------------------------------------- #
def _stub_ultralytics(monkeypatch, model_factory):
    module = types.SimpleNamespace(YOLO=model_factory)
    monkeypatch.setitem(sys.modules, "ultralytics", module)


def test_load_model_raises_when_missing(temp_model_dir):
    with pytest.raises(ModelNotFoundError) as excinfo:
        load_model()
    assert "not been installed" in str(excinfo.value)


def test_load_model_raises_on_invalid_file(temp_model_dir):
    temp_model_dir.write_bytes(b"garbage")
    with pytest.raises(ModelLoadError):
        load_model()


def test_load_model_success(valid_weight_file, monkeypatch, fake_yolo):
    calls: list[str] = []

    def factory(path: str):
        calls.append(path)
        return fake_yolo

    _stub_ultralytics(monkeypatch, factory)
    loaded = load_model(device="cpu")
    assert loaded.model is fake_yolo
    assert loaded.device == "cpu"
    assert loaded.device_label == "CPU"
    assert loaded.task == "detect"
    assert loaded.class_names == {0: "face"}
    assert loaded.load_duration_ms >= 0
    assert calls and calls[0].endswith("best.pt")


def test_load_model_rejects_non_detection_task(valid_weight_file, monkeypatch):
    fake = types.SimpleNamespace(task="classify", names={0: "cat"}, to=lambda device: None)
    _stub_ultralytics(monkeypatch, lambda path: fake)
    with pytest.raises(ModelLoadError) as excinfo:
        load_model(device="cpu")
    assert "detect" in str(excinfo.value).lower()


def test_load_model_rejects_incompatible_weights(valid_weight_file, monkeypatch):
    def factory(path: str):
        raise RuntimeError("unsupported checkpoint")

    _stub_ultralytics(monkeypatch, factory)
    with pytest.raises(ModelLoadError):
        load_model(device="cpu")


def test_load_model_reports_missing_ultralytics(valid_weight_file, monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)
    import builtins

    real_import = builtins.__import__

    def guard(name, *args, **kwargs):
        if name == "ultralytics":
            raise ImportError("no ultralytics")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    with pytest.raises(ModelLoadError) as excinfo:
        load_model(device="cpu")
    assert "requirements-model" in str(excinfo.value)


def test_load_model_handles_list_class_names(valid_weight_file, monkeypatch):
    fake = types.SimpleNamespace(task="detect", names=["face"], to=lambda device: None)
    _stub_ultralytics(monkeypatch, lambda path: fake)
    loaded = load_model(device="cpu")
    assert loaded.class_names == {0: "face"}


def test_load_model_falls_back_to_cpu_when_move_fails(valid_weight_file, monkeypatch):
    def boom(device):
        raise RuntimeError("device unavailable")

    fake = types.SimpleNamespace(task="detect", names={0: "face"}, to=boom)
    _stub_ultralytics(monkeypatch, lambda path: fake)
    loaded = load_model(device="cpu")
    assert loaded.device == "cpu"


# --------------------------------------------------------------------------- #
# ModelCache
# --------------------------------------------------------------------------- #
def test_cache_returns_none_and_records_error_when_missing(temp_model_dir):
    cache = ModelCache()
    assert cache.get() is None
    assert cache.loaded is None
    assert "not been installed" in cache.last_error


def test_cache_loads_once_and_reuses(valid_weight_file, monkeypatch, fake_yolo):
    created: list[str] = []

    def factory(path: str):
        created.append(path)
        return fake_yolo

    _stub_ultralytics(monkeypatch, factory)
    cache = ModelCache()
    first = cache.get(device="cpu")
    second = cache.get(device="cpu")
    assert first is second
    assert len(created) == 1


def test_cache_invalidates_when_file_changes(valid_weight_file, monkeypatch, fake_yolo):
    created: list[str] = []

    def factory(path: str):
        created.append(path)
        return fake_yolo

    _stub_ultralytics(monkeypatch, factory)
    cache = ModelCache()
    cache.get(device="cpu")
    valid_weight_file.write_bytes(b"PK\x03\x04" + b"\x00" * 9000)
    cache.get(device="cpu")
    assert len(created) == 2


def test_cache_reload_forces_new_instance(valid_weight_file, monkeypatch):
    instances = iter(
        [
            types.SimpleNamespace(task="detect", names={0: "face"}, to=lambda d: None),
            types.SimpleNamespace(task="detect", names={0: "face"}, to=lambda d: None),
        ]
    )
    _stub_ultralytics(monkeypatch, lambda path: next(instances))
    cache = ModelCache()
    first = cache.get(device="cpu")
    second = cache.reload(device="cpu")
    assert first is not second


def test_cache_reload_raises_when_model_missing(temp_model_dir):
    cache = ModelCache()
    with pytest.raises(ModelNotFoundError):
        cache.reload(device="cpu")


def test_cache_clear_removes_model(valid_weight_file, monkeypatch, fake_yolo):
    _stub_ultralytics(monkeypatch, lambda path: fake_yolo)
    cache = ModelCache()
    assert cache.get(device="cpu") is not None
    cache.clear()
    assert cache.loaded is None


def test_cache_status_reports_ready_after_load(valid_weight_file, monkeypatch, fake_yolo):
    _stub_ultralytics(monkeypatch, lambda path: fake_yolo)
    cache = ModelCache()
    cache.get(device="cpu")
    state = cache.status()
    assert state.available
    assert "CPU" in state.message


def test_get_model_cache_is_process_wide_singleton():
    cache = model_loader.get_model_cache()
    assert isinstance(cache, ModelCache)
    assert model_loader.get_model_cache() is cache
    assert model_loader.reset_model_cache() is not cache
