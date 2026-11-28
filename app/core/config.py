"""Application-wide configuration and paths.

Values are read from environment variables (optionally via a ``.env`` file) so
that the same code base can run locally, in a container or behind Streamlit
Cloud without modification.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_MODEL_PATH = MODELS_DIR / "best.pt"
LOG_DIR = PROJECT_ROOT / "logs"
DOCS_DIR = PROJECT_ROOT / "docs"


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if not raw:
        return default
    candidate = Path(raw).expanduser()
    return candidate if candidate.is_absolute() else (PROJECT_ROOT / candidate)


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader (no external dependency required)."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv(PROJECT_ROOT / ".env")


@dataclass
class Settings:
    """Runtime settings for the application.

    Mutable so that tests and advanced deployments can adjust limits at runtime;
    application code treats it as read-only.
    """

    app_name: str = "Face Detector"
    app_tagline: str = "Precise face detection for still images"
    version: str = "1.0.0"

    # Model
    model_path: Path = field(default_factory=lambda: _env_path("FACE_MODEL_PATH", DEFAULT_MODEL_PATH))
    model_max_bytes: int = field(default_factory=lambda: _env_int("FACE_MODEL_MAX_BYTES", 512 * 1024 * 1024))

    # Upload / image limits
    max_upload_bytes: int = field(default_factory=lambda: _env_int("FACE_MAX_UPLOAD_BYTES", 20 * 1024 * 1024))
    max_image_pixels: int = field(default_factory=lambda: _env_int("FACE_MAX_IMAGE_PIXELS", 50_000_000))
    max_image_dimension: int = field(default_factory=lambda: _env_int("FACE_MAX_IMAGE_DIMENSION", 12_000))
    min_image_dimension: int = field(default_factory=lambda: _env_int("FACE_MIN_IMAGE_DIMENSION", 32))
    allowed_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".webp")
    allowed_mime_types: tuple[str, ...] = (
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/jpg",
        "image/pjpeg",
    )

    # Detection defaults
    default_confidence: float = field(default_factory=lambda: _env_float("FACE_DEFAULT_CONFIDENCE", 0.35))
    default_iou: float = field(default_factory=lambda: _env_float("FACE_DEFAULT_IOU", 0.45))
    default_imgsz: int = field(default_factory=lambda: _env_int("FACE_DEFAULT_IMGSZ", 640))
    imgsz_options: tuple[int, ...] = (416, 512, 640, 800, 960, 1280)
    device_preference: str = field(default_factory=lambda: os.getenv("FACE_DEVICE", "auto").strip().lower())
    max_detections: int = field(default_factory=lambda: _env_int("FACE_MAX_DETECTIONS", 300))

    # Interface limits
    history_limit: int = field(default_factory=lambda: _env_int("FACE_HISTORY_LIMIT", 100))

    # Logging
    log_level: str = field(default_factory=lambda: os.getenv("FACE_LOG_LEVEL", "INFO").strip().upper())
    log_dir: Path = field(default_factory=lambda: LOG_DIR)

    # Product links
    docs_url: str = field(default_factory=lambda: os.getenv("FACE_DOCS_URL", ""))


settings = Settings()

SUPPORTED_EXTENSIONS_LABEL = ", ".join(ext.lstrip(".").upper() for ext in settings.allowed_extensions)
