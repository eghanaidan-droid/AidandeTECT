"""Sidebar navigation and global status indicators."""

from __future__ import annotations

import streamlit as st

from app.core.config import settings
from app.core.model_loader import ModelState, ModelStatus
from app.ui.state import current_page, get_settings, go_to, navigate
from app.ui.theme import NAV_ITEMS, logo_mark, status_chip


def _render_brand() -> None:
    st.markdown(
        f'<div class="fd-brand">{logo_mark(30)}'
        f'<div><div class="fd-brand-name">{settings.app_name}</div>'
        '<div class="fd-brand-sub">Ultralytics YOLO · on-device</div>'
        "</div></div>",
        unsafe_allow_html=True,
    )


def _render_model_status(state: ModelState) -> None:
    tone = {
        ModelStatus.READY: "success",
        ModelStatus.MISSING: "warning",
        ModelStatus.INVALID: "danger",
        ModelStatus.ERROR: "danger",
    }[state.status]
    st.markdown(
        f'<div class="fd-sidebar-label">Model</div>{status_chip(state.status.label, tone)}',
        unsafe_allow_html=True,
    )


def sidebar(state: ModelState) -> None:
    """Render the primary navigation and the model status indicator."""
    with st.sidebar:
        _render_brand()
        active = current_page()

        st.markdown('<div class="fd-sidebar-label">Workspace</div>', unsafe_allow_html=True)
        for key, label, _description in NAV_ITEMS:
            # Every page stays reachable; detection pages show their own
            # model-missing notice instead of hiding the control.
            st.button(
                label,
                key=f"nav_{key}",
                use_container_width=True,
                type="primary" if key == active else "secondary",
                on_click=go_to,
                args=(key,),
            )

        _render_model_status(state)

        current = get_settings()
        st.markdown('<div class="fd-sidebar-label">Active defaults</div>', unsafe_allow_html=True)
        st.markdown(
            f'<div class="fd-panel fd-panel--muted" style="padding:0.7rem 0.8rem">'
            f'<div class="fd-row" style="padding:0.15rem 0">'
            f'<span class="fd-row-label">Confidence</span>'
            f'<span class="fd-row-value">{current.confidence:.2f}</span></div>'
            f'<div class="fd-row" style="padding:0.15rem 0">'
            f'<span class="fd-row-label">IoU</span>'
            f'<span class="fd-row-value">{current.iou:.2f}</span></div>'
            f'<div class="fd-row" style="padding:0.15rem 0">'
            f'<span class="fd-row-label">Inference size</span>'
            f'<span class="fd-row-value">{current.imgsz}px</span></div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div style="margin-top:1.2rem;font-size:0.71rem;color:#8A929E;line-height:1.5">'
            f"v{settings.version} · images processed locally</div>",
            unsafe_allow_html=True,
        )


def primary_cta(label: str, target: str, *, key: str, use_container_width: bool = False) -> None:
    """A prominent call-to-action button that navigates to ``target``."""
    st.button(
        label,
        key=key,
        type="primary",
        use_container_width=use_container_width,
        on_click=go_to,
        args=(target,),
    )


def inline_nav(pairs: tuple[tuple[str, str], ...]) -> None:
    """Render a row of secondary navigation buttons."""
    columns = st.columns(len(pairs))
    for column, (label, target) in zip(columns, pairs, strict=False):
        with column:
            st.button(
                label, key=f"inline_nav_{target}_{label}", use_container_width=True, on_click=go_to, args=(target,)
            )


__all__ = ["inline_nav", "navigate", "primary_cta", "sidebar"]
