"""Application logging.

A rotating file handler is always attached so that failures can be diagnosed
without exposing technical detail inside the user interface.
"""

from __future__ import annotations

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from app.core.config import settings

_CONFIGURED = False
LOGGER_NAME = "facedetector"


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure and return the application logger (idempotent)."""
    global _CONFIGURED
    logger = logging.getLogger(LOGGER_NAME)
    if _CONFIGURED:
        return logger

    resolved_level = getattr(logging, (level or settings.log_level), logging.INFO)
    logger.setLevel(resolved_level)
    logger.propagate = False

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    try:
        log_dir: Path = settings.log_dir
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_dir / "face_detector.log",
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:  # read-only filesystem: console logging is enough
        logger.debug("File logging unavailable; continuing with console logging only.")

    _CONFIGURED = True
    return logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger of the application logger."""
    configure_logging()
    base = logging.getLogger(LOGGER_NAME)
    return base if not name else base.getChild(name)
