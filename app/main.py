"""Unified Streamlit entry point.

Run with:
    python -m streamlit run app/main.py
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

# Allow ``python -m streamlit run app/main.py`` from the project root.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.navigation import sidebar
from app.core.config import settings
from app.core.logging_config import configure_logging, get_logger
from app.core.model_loader import inspect_model_file
from app.ui.state import (
    current_page,
    get_settings,
    init_session,
    model_cache,
    pop_flash,
)
from app.ui.theme import inject_theme
from app.views import camera, detection, history, home
from app.views import settings as settings_view

logger = get_logger("main")

_PAGE_RENDERERS = {
    "home": home.render,
    "detection": detection.render,
    "camera": camera.render,
    "history": history.render,
    "settings": settings_view.render,
}


def _configure_page() -> None:
    st.set_page_config(
        page_title=f"{settings.app_name} · Face detection",
        page_icon="◉",
        layout="wide",
        initial_sidebar_state="expanded",
        menu_items={
            "Get help": None,
            "Report a bug": None,
            "About": f"{settings.app_name} v{settings.version} — on-device face detection with Ultralytics YOLO.",
        },
    )


def _try_load_model():
    """Best-effort background load so status is accurate on first paint."""
    cache = model_cache()
    if cache.loaded is not None:
        return cache.loaded
    state = inspect_model_file()
    if not state.available:
        return None
    try:
        return cache.get(device=get_settings().device)
    except Exception:  # pragma: no cover - status surfaces the failure
        logger.exception("Model load failed during startup")
        return None


def _flash_banner() -> None:
    message = pop_flash()
    if not message:
        return
    tone = message.get("tone", "success")
    renderer = {"success": st.success, "info": st.info, "warning": st.warning, "error": st.error}.get(tone, st.info)
    renderer(message.get("message", ""))


def _footer() -> None:
    st.markdown(
        '<div style="margin-top:2.6rem;padding-top:1rem;border-top:1px solid #E4E6EB;'
        "display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;"
        'font-size:0.74rem;color:#8A929E">'
        f"<span>{settings.app_name} · v{settings.version}</span>"
        "<span>Face detection only — no identity recognition. Images are processed locally.</span>"
        "</div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    configure_logging()
    _configure_page()
    init_session()
    inject_theme()

    state = inspect_model_file()
    if state.available:
        _try_load_model()

    sidebar(state)
    _flash_banner()

    page = current_page()
    renderer = _PAGE_RENDERERS.get(page, home.render)
    try:
        renderer(state)
    except Exception:
        logger.exception("Unhandled error while rendering page '%s'", page)
        st.error("This page could not be displayed. Please reload the application.")
        with st.expander("Technical details (for developers)", expanded=False):
            st.code(traceback.format_exc(limit=3), language="text")

    _footer()


if __name__ == "__main__":
    main()
