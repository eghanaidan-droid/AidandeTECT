"""Landing page: branding, product description, status and entry points."""

from __future__ import annotations

import streamlit as st

from app.components.navigation import primary_cta
from app.core.config import settings
from app.core.history import get_history, history_stats
from app.core.model_loader import ModelState, ModelStatus
from app.ui.state import get_settings
from app.ui.theme import logo_mark, page_header, section_header, status_chip

_FEATURES = (
    (
        "◎",
        "Custom-trained YOLO inference",
        "Runs your own Ultralytics detector locally — no third-party vision API involved.",
    ),
    (
        "⚲",
        "Single images or camera capture",
        "Upload a photograph or take one with your device camera, then refine thresholds per image.",
    ),
    (
        "≡",
        "Traceable results",
        "Per-face confidence scores, run timing and a session history you can export.",
    ),
)


def _hero(state: ModelState) -> None:
    cta_label = "Start detection" if state.available else "Open detection"

    badge = status_chip("On-device processing", "accent", dot=False)
    st.markdown(
        f'<div class="fd-hero"><div style="display:flex;align-items:center;gap:0.65rem;margin-bottom:0.2rem">'
        f'{logo_mark(34)}<span style="font-size:0.82rem;font-weight:600;letter-spacing:0.06em;'
        f'text-transform:uppercase;color:#8A929E">Face detection</span></div>'
        f"<h1>Find every face in a photograph, precisely.</h1>"
        f"<p>{settings.app_name} analyses still images with your own trained YOLO model and returns "
        "annotated results, per-face confidence scores and timing — processed entirely on this device.</p>"
        f'<div class="fd-hero-badges">{badge}</div></div>',
        unsafe_allow_html=True,
    )

    left, right = st.columns([1, 1], gap="medium")
    with left:
        primary_cta(cta_label, "detection", key="home_cta_primary", use_container_width=True)
    with right:
        st.button(
            "Open camera",
            key="home_cta_camera",
            use_container_width=True,
            on_click=_go,
            args=("camera",),
        )
    if not state.available:
        st.caption(
            "Detection is disabled until models/best.pt is installed. The rest of the workspace remains available."
        )


def _go(page: str) -> None:
    st.session_state["nav_page"] = page


def _model_card(state: ModelState) -> None:
    current = get_settings()
    tone = {
        ModelStatus.READY: "success",
        ModelStatus.MISSING: "warning",
        ModelStatus.INVALID: "danger",
        ModelStatus.ERROR: "danger",
    }[state.status]
    device = "—"
    from app.ui.state import model_cache

    loaded = model_cache().loaded
    if loaded is not None:
        device = loaded.device_label

    st.markdown(
        f'<div class="fd-panel">'
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem">'
        f'<div class="fd-panel-title">Detection model</div>{status_chip(state.status.label, tone)}</div>'
        f'<div class="fd-row"><span class="fd-row-label">File size</span>'
        f'<span class="fd-row-value">{state.size_label}</span></div>'
        f'<div class="fd-row"><span class="fd-row-label">Installed</span>'
        f'<span class="fd-row-value">{state.modified_label}</span></div>'
        f'<div class="fd-row"><span class="fd-row-label">Device</span>'
        f'<span class="fd-row-value">{device}</span></div>'
        f'<div class="fd-row"><span class="fd-row-label">Confidence / IoU</span>'
        f'<span class="fd-row-value">{current.confidence:.2f} / {current.iou:.2f}</span></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _session_card() -> None:
    stats = history_stats(get_history())
    if stats["total"] == 0:
        body = (
            '<p class="fd-panel-text">No analyses yet in this session. Detection results will appear '
            "here as you work.</p>"
        )
    else:
        body = (
            f'<div class="fd-row"><span class="fd-row-label">Analyses</span>'
            f'<span class="fd-row-value">{stats["total"]}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Faces detected</span>'
            f'<span class="fd-row-value">{stats["faces"]}</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Mean confidence</span>'
            f'<span class="fd-row-value">{stats["average_confidence"]:.1f}%</span></div>'
            f'<div class="fd-row"><span class="fd-row-label">Mean inference</span>'
            f'<span class="fd-row-value">{stats["average_inference_ms"]:.0f} ms</span></div>'
        )
    st.markdown(
        f'<div class="fd-panel"><div style="margin-bottom:0.35rem" class="fd-panel-title">This session</div>'
        f"{body}</div>",
        unsafe_allow_html=True,
    )
    if stats["total"]:
        st.button("View history", key="home_view_history", use_container_width=True, on_click=_go, args=("history",))


def render(state: ModelState) -> None:
    page_header(
        "Workspace",
        "Everything you need to analyse a photograph and read the results.",
    )
    _hero(state)

    section_header("What this application does")
    columns = st.columns(3, gap="medium")
    for column, (icon, title, text) in zip(columns, _FEATURES, strict=False):
        with column:
            st.markdown(
                f'<div class="fd-panel" style="height:100%">'
                f'<div class="fd-feature-icon" style="margin-bottom:0.65rem">{icon}</div>'
                f'<div class="fd-feature-title">{title}</div>'
                f'<div class="fd-feature-text">{text}</div></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    left, right = st.columns(2, gap="medium")
    with left:
        _model_card(state)
    with right:
        _session_card()

    st.write("")
    st.markdown(
        '<div class="fd-panel fd-panel--muted">'
        '<div class="fd-panel-title">Privacy</div>'
        '<p class="fd-panel-text">Images stay in this session and are never written to disk or sent to an '
        "external service. Detected faces are described by bounding boxes and confidence scores only — "
        "no identity recognition is performed.</p></div>",
        unsafe_allow_html=True,
    )


__all__ = ["render"]
