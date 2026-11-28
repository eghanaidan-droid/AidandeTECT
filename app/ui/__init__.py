"""User interface package: theme, styles and session state."""

from app.ui.state import (
    DetectionSettings,
    clear_flow,
    current_page,
    get_result,
    get_settings,
    go_to,
    init_session,
    loaded_model,
    model_cache,
    navigate,
    reload_model,
    reset_settings,
    store_result,
    update_settings,
)
from app.ui.theme import BOX_COLOURS, PALETTE, inject_theme, page_header, section_header

__all__ = [
    "BOX_COLOURS",
    "PALETTE",
    "DetectionSettings",
    "clear_flow",
    "current_page",
    "get_result",
    "get_settings",
    "go_to",
    "init_session",
    "inject_theme",
    "loaded_model",
    "model_cache",
    "navigate",
    "page_header",
    "reload_model",
    "reset_settings",
    "section_header",
    "store_result",
    "update_settings",
]
