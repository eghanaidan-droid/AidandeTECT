"""Model discovery, validation and caching.

The application never downloads or trains a model. It only loads a user-supplied
Ultralytics weight file from ``models/best.pt`` (configurable).
"""

from __future__ import annotations

import gc
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from app.core.config import settings
from app.core.errors import ModelLoadError, ModelNotFoundError
from app.core.logging_config import get_logger

logger = get_logger("model_loader")

# Ultralytics ``YOLO`` weights are ZIP archives; the PyTorch checkpoints that
# live inside are documented to start with the ZIP local file header.
_ZIP_MAGIC = b"PK\x03\x04"
_PICKLE_MAGIC = b"\x80\x02"


class ModelStatus(str, Enum):
    """High level availability state of the detection model."""

    READY = "ready"
    MISSING = "missing"
    INVALID = "invalid"
    ERROR = "error"

    @property
    def label(self) -> str:
        return {
            ModelStatus.READY: "Model ready",
            ModelStatus.MISSING: "Model not installed",
            ModelStatus.INVALID: "Model file invalid",
            ModelStatus.ERROR: "Model unavailable",
        }[self]


@dataclass
class ModelState:
    """Result of probing the model file on disk."""

    status: ModelStatus
    path: Path
    message: str = ""
    detail: str = ""
    size_bytes: int = 0
    modified_at: float | None = None

    @property
    def available(self) -> bool:
        return self.status is ModelStatus.READY

    @property
    def size_label(self) -> str:
        if not self.size_bytes:
            return "—"
        megabytes = self.size_bytes / (1024 * 1024)
        return f"{megabytes:.1f} MB" if megabytes >= 1 else f"{self.size_bytes / 1024:.0f} KB"

    @property
    def modified_label(self) -> str:
        if not self.modified_at:
            return "—"
        return time.strftime("%d %b %Y, %H:%M", time.localtime(self.modified_at))


@dataclass
class LoadedModel:
    """A validated, loaded Ultralytics model plus device metadata."""

    model: Any
    path: Path
    device: str
    device_label: str
    load_duration_ms: float
    class_names: dict[int, str] = field(default_factory=dict)
    task: str = "detect"

    @property
    def accelerator(self) -> str:
        return "GPU" if self.device.startswith("cuda") else "CPU"


def resolve_model_path(path: str | Path | None = None) -> Path:
    """Resolve the configured model path to an absolute ``Path``."""
    if path is None:
        return Path(settings.model_path).expanduser().resolve()
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = (settings.model_path.parent / candidate).resolve()
    return candidate.resolve()


def inspect_model_file(path: str | Path | None = None, *, max_bytes: int | None = None) -> ModelState:
    """Check that a model file exists, is non-empty and looks like a YOLO weight."""
    model_path = resolve_model_path(path)
    limit = max_bytes or settings.model_max_bytes

    if not model_path.exists():
        return ModelState(
            status=ModelStatus.MISSING,
            path=model_path,
            message="No detection model found at models/best.pt.",
        )
    if not model_path.is_file():
        return ModelState(
            status=ModelStatus.INVALID,
            path=model_path,
            message="The configured model path is not a file.",
        )

    try:
        stat = model_path.stat()
        size = stat.st_size
        modified = stat.st_mtime
    except OSError as exc:  # pragma: no cover - filesystem dependent
        logger.warning("Could not stat model file %s: %s", model_path, exc)
        return ModelState(status=ModelStatus.ERROR, path=model_path, message="The model file could not be read.")

    if size == 0:
        return ModelState(
            status=ModelStatus.INVALID,
            path=model_path,
            message="The model file is empty.",
            size_bytes=size,
            modified_at=modified,
        )
    if size > limit:
        return ModelState(
            status=ModelStatus.INVALID,
            path=model_path,
            message="The model file is larger than the configured limit.",
            size_bytes=size,
            modified_at=modified,
        )

    try:
        with model_path.open("rb") as handle:
            header = handle.read(4)
    except OSError as exc:  # pragma: no cover
        logger.warning("Could not read model header %s: %s", model_path, exc)
        return ModelState(status=ModelStatus.ERROR, path=model_path, message="The model file could not be read.")

    if header not in {_ZIP_MAGIC, _PICKLE_MAGIC}:
        return ModelState(
            status=ModelStatus.INVALID,
            path=model_path,
            message="This file does not appear to be an Ultralytics weight (.pt).",
            size_bytes=size,
            modified_at=modified,
        )

    return ModelState(
        status=ModelStatus.READY,
        path=model_path,
        message="Detection model available.",
        size_bytes=size,
        modified_at=modified,
    )


def detect_device(preference: str | None = None) -> tuple[str, str]:
    """Resolve ``auto``/``cpu``/``cuda``/``mps`` into a concrete torch device."""
    choice = (preference or settings.device_preference or "auto").strip().lower()

    try:
        import torch
    except Exception:  # pragma: no cover - torch is part of requirements-model
        return "cpu", "CPU"

    cuda_available = bool(getattr(torch, "cuda", None) and torch.cuda.is_available())
    mps_available = bool(getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available())

    if choice.startswith("cuda"):
        if cuda_available:
            index = choice.split(":")[-1] if ":" in choice else "0"
            try:
                name = torch.cuda.get_device_name(int(index))
            except Exception:  # pragma: no cover
                name = "CUDA GPU"
            return f"cuda:{index}", f"GPU · {name}"
        return "cpu", "CPU (no CUDA device detected)"

    if choice == "mps":
        if mps_available:
            return "mps", "GPU · Apple Silicon (MPS)"
        return "cpu", "CPU (MPS unavailable)"

    if choice == "cpu":
        return "cpu", "CPU"

    # auto
    if cuda_available:
        try:
            name = torch.cuda.get_device_name(0)
        except Exception:  # pragma: no cover
            name = "CUDA GPU"
        return "cuda:0", f"GPU · {name}"
    if mps_available:
        return "mps", "GPU · Apple Silicon (MPS)"
    return "cpu", "CPU"


def list_devices() -> list[tuple[str, str]]:
    """Available device options for the settings screen."""
    options = [("auto", "Automatic"), ("cpu", "CPU")]
    try:
        import torch

        if getattr(torch, "cuda", None) and torch.cuda.is_available():
            for index in range(torch.cuda.device_count()):
                try:
                    name = torch.cuda.get_device_name(index)
                except Exception:  # pragma: no cover
                    name = "CUDA GPU"
                options.append((f"cuda:{index}", f"GPU {index} · {name}"))
        if getattr(getattr(torch, "backends", None), "mps", None) and torch.backends.mps.is_available():
            options.append(("mps", "GPU · Apple Silicon (MPS)"))
    except Exception:  # pragma: no cover
        pass
    return options


def load_model(
    path: str | Path | None = None,
    *,
    device: str | None = None,
    force: bool = False,
) -> LoadedModel:
    """Load and validate the Ultralytics model.

    Raises :class:`ModelNotFoundError` when the weights file is absent and
    :class:`ModelLoadError` when it exists but cannot be used.
    """
    model_path = resolve_model_path(path)
    state = inspect_model_file(model_path)

    if state.status is ModelStatus.MISSING:
        raise ModelNotFoundError("The detection model has not been installed. Place best.pt in the models folder.")
    if state.status is ModelStatus.INVALID:
        raise ModelLoadError(state.message or "The model file is not a valid Ultralytics weight.")

    try:
        from ultralytics import YOLO
    except Exception as exc:  # pragma: no cover - dependency guard
        logger.error("Ultralytics is not installed: %s", exc)
        raise ModelLoadError(
            "The Ultralytics runtime is not installed. Run: pip install -r requirements-model.txt"
        ) from exc

    resolved_device, device_label = detect_device(device)
    started = time.perf_counter()
    try:
        model = YOLO(str(model_path))
    except Exception as exc:
        logger.exception("Failed to initialise YOLO from %s", model_path)
        raise ModelLoadError("The model file could not be initialised. It may be corrupted or incompatible.") from exc

    try:
        model.to(resolved_device)
    except Exception:
        # Some models/backends reject explicit device moves; inference still works.
        logger.warning("Could not move model to %s; falling back to default placement.", resolved_device)
        resolved_device, device_label = "cpu", "CPU"

    load_ms = (time.perf_counter() - started) * 1000

    names: dict[int, str] = {}
    raw_names = getattr(model, "names", None)
    if isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    elif isinstance(raw_names, (list, tuple)):
        names = {i: str(v) for i, v in enumerate(raw_names)}

    task = getattr(model, "task", "detect") or "detect"
    if str(task) != "detect":
        raise ModelLoadError(f"The supplied model is a “{task}” model. A detection model (YOLO detect) is required.")

    logger.info(
        "Loaded model %s on %s in %.0f ms (task=%s, classes=%s)",
        model_path,
        resolved_device,
        load_ms,
        task,
        len(names) or "unknown",
    )
    return LoadedModel(
        model=model,
        path=model_path,
        device=resolved_device,
        device_label=device_label,
        load_duration_ms=load_ms,
        class_names=names,
        task=str(task),
    )


class ModelCache:
    """Caches the loaded model so inference does not reload weights each run."""

    def __init__(self) -> None:
        self._loaded: LoadedModel | None = None
        self._key: tuple[str, float, int, str] | None = None
        self._last_error: str = ""

    @property
    def loaded(self) -> LoadedModel | None:
        return self._loaded

    @property
    def last_error(self) -> str:
        return self._last_error

    @staticmethod
    def _fingerprint(path: Path) -> tuple[str, float, int, str]:
        try:
            stat = path.stat()
            return (str(path), stat.st_mtime, stat.st_size, settings.device_preference)
        except OSError:
            return (str(path), 0.0, 0, settings.device_preference)

    def get(self, path: str | Path | None = None, *, device: str | None = None) -> LoadedModel | None:
        """Return a cached model, or ``None`` when it cannot be loaded."""
        model_path = resolve_model_path(path)
        if self._loaded is not None and self._key == self._fingerprint(model_path):
            return self._loaded
        try:
            self._loaded = load_model(model_path, device=device, force=True)
            self._key = self._fingerprint(model_path)
            self._last_error = ""
            return self._loaded
        except (ModelNotFoundError, ModelLoadError) as exc:
            self._last_error = str(exc)
            self._loaded = None
            self._key = None
            return None

    def reload(self, path: str | Path | None = None, *, device: str | None = None) -> LoadedModel:
        """Force a reload; raises a domain error when the model is unusable."""
        self.clear()
        loaded = load_model(path, device=device, force=True)
        self._loaded = loaded
        self._key = self._fingerprint(resolve_model_path(path))
        self._last_error = ""
        return loaded

    def clear(self) -> None:
        self._loaded = None
        self._key = None
        gc.collect()
        try:  # pragma: no cover - optional VRAM release
            import torch

            if getattr(torch, "cuda", None) and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def status(self, path: str | Path | None = None) -> ModelState:
        state = inspect_model_file(path)
        if state.available and self._loaded is not None:
            state.message = f"Detection model ready on {self._loaded.device_label}."
        return state


_PROCESS_CACHE: ModelCache | None = None


def get_model_cache() -> ModelCache:
    """Return the process-wide model cache.

    A single instance is shared by every browser session so weights are loaded
    from disk once per server process instead of once per user.
    """
    global _PROCESS_CACHE
    if _PROCESS_CACHE is None:
        _PROCESS_CACHE = ModelCache()
    return _PROCESS_CACHE


def reset_model_cache() -> ModelCache:
    """Drop and recreate the shared cache (used by tests and manual recovery)."""
    global _PROCESS_CACHE
    if _PROCESS_CACHE is not None:
        _PROCESS_CACHE.clear()
    _PROCESS_CACHE = ModelCache()
    return _PROCESS_CACHE
