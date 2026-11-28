"""Compatibility module for the documented ``app.ui.styles`` entry point."""

from __future__ import annotations

import streamlit as st

from app.ui.theme import _STYLESHEET, empty_state, page_header, section_header, status_chip

__all__ = ["_STYLESHEET", "apply_base_styles", "empty_state", "page_header", "section_header", "status_chip"]


def apply_base_styles() -> None:
    """Inject the global stylesheet (alias of :func:`app.ui.theme.inject_theme`)."""
    st.markdown(_STYLESHEET, unsafe_allow_html=True)
