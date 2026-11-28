"""Session detection history with export and clear actions."""

from __future__ import annotations

import streamlit as st

from app.core.config import settings
from app.core.history import (
    clear_history,
    export_filename,
    get_history,
    history_stats,
    to_csv,
    to_json,
)
from app.core.model_loader import ModelState
from app.ui.state import go_to
from app.ui.theme import empty_state, page_header, section_header, status_chip


def _metrics(stats: dict) -> None:
    st.markdown(
        f'<div class="fd-metrics">'
        f'<div class="fd-metric"><div class="fd-metric-label">Analyses</div>'
        f'<div class="fd-metric-value">{stats["total"]}</div>'
        f'<div class="fd-metric-hint">this session</div></div>'
        f'<div class="fd-metric"><div class="fd-metric-label">Faces</div>'
        f'<div class="fd-metric-value">{stats["faces"]}</div>'
        f'<div class="fd-metric-hint">across all runs</div></div>'
        f'<div class="fd-metric"><div class="fd-metric-label">Mean confidence</div>'
        f'<div class="fd-metric-value">{stats["average_confidence"]:.1f}%</div>'
        f'<div class="fd-metric-hint">runs with detections</div></div>'
        f'<div class="fd-metric"><div class="fd-metric-label">Mean inference</div>'
        f'<div class="fd-metric-value">{stats["average_inference_ms"]:.0f} ms</div>'
        f'<div class="fd-metric-hint">per image</div></div></div>',
        unsafe_allow_html=True,
    )


def render(state: ModelState) -> None:
    page_header(
        "Detection history",
        "A record of every analysis in this session. Stored in memory only and cleared when the session ends.",
    )

    history = get_history()
    stats = history_stats(history)

    if not history:
        empty_state(
            "≡",
            "No detections recorded yet",
            "Run detection on an uploaded image or a camera capture and it will appear here.",
        )
        st.write("")
        col_a, col_b = st.columns(2)
        with col_a:
            st.button("Go to image detection", use_container_width=True, on_click=go_to, args=("detection",))
        with col_b:
            st.button("Open camera", use_container_width=True, on_click=go_to, args=("camera",))
        return

    _metrics(stats)

    st.write("")
    section_header("Runs", "Newest first. Confidence figures describe individual detections, not model accuracy.")
    st.dataframe(
        [record.as_row() for record in history],
        use_container_width=True,
        hide_index=True,
        column_config={
            "Time": st.column_config.TextColumn("Time", width="medium"),
            "Source": st.column_config.TextColumn("Source", width="small"),
            "Image": st.column_config.TextColumn("Image", width="medium"),
            "Faces": st.column_config.NumberColumn("Faces", width="small"),
            "Avg. confidence": st.column_config.TextColumn("Avg. confidence", width="small"),
            "Inference": st.column_config.TextColumn("Inference", width="small"),
            "Status": st.column_config.TextColumn("Status", width="small"),
        },
    )

    st.write("")
    section_header("Export", "Downloads are generated from the records above.")
    col_csv, col_json, col_clear = st.columns(3)
    with col_csv:
        st.download_button(
            "Export CSV",
            data=to_csv(history).encode("utf-8"),
            file_name=export_filename("csv"),
            mime="text/csv",
            use_container_width=True,
            key="history_csv",
        )
    with col_json:
        st.download_button(
            "Export JSON",
            data=to_json(history).encode("utf-8"),
            file_name=export_filename("json"),
            mime="application/json",
            use_container_width=True,
            key="history_json",
        )
    with col_clear:
        confirm = st.session_state.get("_confirm_clear_history", False)
        if not confirm:
            if st.button("Clear history", use_container_width=True, key="history_clear"):
                st.session_state["_confirm_clear_history"] = True
                st.rerun()
        else:
            if st.button("Confirm clear", type="primary", use_container_width=True, key="history_clear_confirm"):
                clear_history()
                st.session_state["_confirm_clear_history"] = False
                st.session_state.pop("_confirm_clear_history", None)
                st.rerun()

    if st.session_state.get("_confirm_clear_history"):
        st.caption("Clearing removes every record in this session. Export first if you need to keep them.")
    else:
        st.caption(f"History keeps up to {settings.history_limit} runs for the current session.")

    with st.expander("Records detail", expanded=False):
        for record in history:
            tone = "success" if record.faces_detected else "warning"
            st.markdown(
                f'<div class="fd-row" style="border-bottom:1px solid #E4E6EB">'
                f'<div><div style="font-size:0.87rem;font-weight:560">{record.display_time}</div>'
                f'<div style="font-size:0.78rem;color:#8A929E">{record.source} · {record.image_name or "—"}'
                f" · {record.image_size or '—'}</div></div>"
                f'<div style="display:flex;gap:0.4rem;align-items:center">'
                f"{status_chip(record.faces_label, tone, dot=False)}"
                f"{status_chip(record.confidence_label, 'neutral', dot=False)}"
                f"{status_chip(record.inference_label, 'neutral', dot=False)}</div></div>",
                unsafe_allow_html=True,
            )


__all__ = ["render"]
