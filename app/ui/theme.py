"""Design tokens and global stylesheet injection.

The visual language is deliberately restrained: a near-white canvas, a single
indigo accent, neutral typography and generous spacing. No external fonts or
assets are loaded, so the interface renders identically offline.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st


@dataclass(frozen=True)
class Palette:
    background: str = "#FAFAFB"
    surface: str = "#FFFFFF"
    surface_muted: str = "#F4F5F7"
    border: str = "#E4E6EB"
    border_strong: str = "#D3D7DE"
    text: str = "#12161C"
    text_muted: str = "#5F6875"
    text_subtle: str = "#8A929E"
    accent: str = "#1F4FD8"
    accent_hover: str = "#173FB0"
    accent_soft: str = "#EDF1FE"
    success: str = "#0E7C66"
    success_soft: str = "#E7F5F1"
    warning: str = "#A15C07"
    warning_soft: str = "#FDF3E3"
    danger: str = "#B42318"
    danger_soft: str = "#FDECEA"


PALETTE = Palette()

BOX_COLOURS: dict[str, str] = {
    "Indigo": "#1F4FD8",
    "Teal": "#0F766E",
    "Amber": "#B45309",
    "Violet": "#6D28D9",
    "Crimson": "#BE123C",
    "Slate": "#334155",
}

NAV_ITEMS: tuple[tuple[str, str, str], ...] = (
    ("home", "Home", "Overview and status"),
    ("detection", "Image detection", "Upload and analyse a photo"),
    ("camera", "Camera", "Capture a photo and analyse it"),
    ("history", "History", "Review this session"),
    ("settings", "Settings", "Detection defaults"),
)

PAGES = {key: label for key, label, _ in NAV_ITEMS}


def inject_theme() -> None:
    """Apply the global stylesheet once per rerun."""
    st.markdown(_STYLESHEET, unsafe_allow_html=True)


def page_header(title: str, subtitle: str = "", *, eyebrow: str | None = None) -> None:
    """Consistent page title block."""
    parts = ['<div class="fd-page-header">']
    if eyebrow:
        parts.append(f'<div class="fd-eyebrow">{eyebrow}</div>')
    parts.append(f'<h1 class="fd-page-title">{title}</h1>')
    if subtitle:
        parts.append(f'<p class="fd-page-subtitle">{subtitle}</p>')
    parts.append("</div>")
    st.markdown("".join(parts), unsafe_allow_html=True)


def section_header(title: str, description: str = "") -> None:
    parts = [f'<div class="fd-section-title">{title}</div>']
    if description:
        parts.append(f'<p class="fd-section-description">{description}</p>')
    st.markdown("".join(parts), unsafe_allow_html=True)


def logo_mark(size: int = 30) -> str:
    """Inline SVG product mark (no network access required)."""
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 32 32" fill="none" '
        'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        '<rect width="32" height="32" rx="9" fill="#1F4FD8"/>'
        '<path d="M10 12V10.5A2.5 2.5 0 0 1 12.5 8H14M18 8h1.5A2.5 2.5 0 0 1 22 10.5V12'
        'M22 20v1.5A2.5 2.5 0 0 1 19.5 24H18M14 24h-1.5A2.5 2.5 0 0 1 10 21.5V20"'
        ' stroke="white" stroke-width="1.7" stroke-linecap="round"/>'
        '<circle cx="16" cy="14.6" r="2.4" stroke="white" stroke-width="1.7"/>'
        '<path d="M11.9 20.4c.7-1.9 2.3-2.9 4.1-2.9s3.4 1 4.1 2.9" '
        'stroke="white" stroke-width="1.7" stroke-linecap="round"/></svg>'
    )


def status_chip(label: str, tone: str = "neutral", *, dot: bool = True) -> str:
    """Return HTML for a small status pill. Tone: neutral|success|warning|danger|accent."""
    dot_html = '<span class="fd-chip-dot"></span>' if dot else ""
    return f'<span class="fd-chip fd-chip--{tone}">{dot_html}{label}</span>'


def empty_state(icon: str, title: str, description: str) -> None:
    st.markdown(
        f'<div class="fd-empty"><div class="fd-empty-icon">{icon}</div>'
        f'<div class="fd-empty-title">{title}</div>'
        f'<div class="fd-empty-text">{description}</div></div>',
        unsafe_allow_html=True,
    )


def divider() -> None:
    st.markdown('<div class="fd-divider"></div>', unsafe_allow_html=True)


_STYLESHEET = f"""
<style>
  :root {{
    --fd-bg: {PALETTE.background};
    --fd-surface: {PALETTE.surface};
    --fd-surface-muted: {PALETTE.surface_muted};
    --fd-border: {PALETTE.border};
    --fd-border-strong: {PALETTE.border_strong};
    --fd-text: {PALETTE.text};
    --fd-text-muted: {PALETTE.text_muted};
    --fd-text-subtle: {PALETTE.text_subtle};
    --fd-accent: {PALETTE.accent};
    --fd-accent-hover: {PALETTE.accent_hover};
    --fd-accent-soft: {PALETTE.accent_soft};
    --fd-success: {PALETTE.success};
    --fd-success-soft: {PALETTE.success_soft};
    --fd-warning: {PALETTE.warning};
    --fd-warning-soft: {PALETTE.warning_soft};
    --fd-danger: {PALETTE.danger};
    --fd-danger-soft: {PALETTE.danger_soft};
    --fd-radius: 12px;
    --fd-shadow: 0 1px 2px rgba(16, 24, 40, 0.04), 0 1px 3px rgba(16, 24, 40, 0.06);
  }}

  html, body, [class*="css"], .stApp {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, "Helvetica Neue",
                 Arial, sans-serif;
    color: var(--fd-text);
    -webkit-font-smoothing: antialiased;
  }}

  .stApp {{ background: var(--fd-bg); }}

  /* ---------- Layout ---------- */
  [data-testid="stAppViewContainer"] > .main {{ background: var(--fd-bg); }}
  [data-testid="stHeader"] {{ background: transparent; height: 0; }}
  [data-testid="stToolbar"] {{ right: 0.75rem; }}
  [data-testid="stDecoration"] {{ display: none; }}
  [data-testid="stMainBlockContainer"], .block-container {{
    padding: 2.4rem 2.6rem 4rem;
    max-width: 1180px;
  }}
  [data-testid="stBottomBlockContainer"] {{ background: var(--fd-bg); }}
  footer {{ visibility: hidden; }}
  #MainMenu {{ visibility: hidden; }}

  /* ---------- Sidebar ---------- */
  [data-testid="stSidebar"] {{
    background: var(--fd-surface);
    border-right: 1px solid var(--fd-border);
  }}
  [data-testid="stSidebar"] > div:first-child {{ padding-top: 0.4rem; }}
  [data-testid="stSidebarContent"] {{ padding: 1.1rem 1rem 2rem; }}
  [data-testid="stSidebarCollapseButton"] button {{ color: var(--fd-text-muted); }}
  [data-testid="stSidebar"] .stButton > button {{
    justify-content: center;
    text-align: center;
    font-weight: 500;
    font-size: 0.925rem;
    padding: 0.5rem 0.7rem;
    border-radius: 9px;
    min-height: 2.35rem;
  }}

  .fd-brand {{
    display: flex; align-items: center; gap: 0.6rem;
    padding: 0.35rem 0.15rem 1rem;
  }}
  .fd-brand-name {{ font-size: 1rem; font-weight: 650; letter-spacing: -0.01em; }}
  .fd-brand-sub {{ font-size: 0.72rem; color: var(--fd-text-subtle); margin-top: -2px; }}
  .fd-sidebar-label {{
    font-size: 0.68rem; font-weight: 650; letter-spacing: 0.09em;
    text-transform: uppercase; color: var(--fd-text-subtle);
    margin: 1.1rem 0 0.45rem;
  }}

  /* ---------- Typography ---------- */
  .fd-page-header {{ margin-bottom: 1.6rem; }}
  .fd-eyebrow {{
    font-size: 0.7rem; font-weight: 650; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--fd-accent); margin-bottom: 0.5rem;
  }}
  .fd-page-title {{
    font-size: 1.85rem; font-weight: 650; letter-spacing: -0.022em;
    line-height: 1.2; margin: 0 0 0.45rem; color: var(--fd-text);
  }}
  .fd-page-subtitle {{
    font-size: 0.95rem; color: var(--fd-text-muted); margin: 0;
    max-width: 62ch; line-height: 1.55;
  }}
  .fd-section-title {{
    font-size: 0.98rem; font-weight: 640; letter-spacing: -0.01em;
    margin: 0.2rem 0 0.25rem;
  }}
  .fd-section-description {{
    font-size: 0.85rem; color: var(--fd-text-muted); margin: 0 0 0.6rem;
  }}
  h1, h2, h3, h4 {{
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, "Helvetica Neue", Arial, sans-serif !important;
  }}
  h2 {{ font-size: 1.2rem !important; font-weight: 650 !important; letter-spacing: -0.018em; }}
  h3 {{ font-size: 1rem !important; font-weight: 620 !important; letter-spacing: -0.01em; }}
  p, li {{ line-height: 1.6; }}

  /* ---------- Chips & badges ---------- */
  .fd-chip {{
    display: inline-flex; align-items: center; gap: 0.4rem;
    font-size: 0.76rem; font-weight: 560; line-height: 1;
    padding: 0.34rem 0.62rem; border-radius: 999px;
    border: 1px solid var(--fd-border); background: var(--fd-surface-muted);
    color: var(--fd-text-muted); white-space: nowrap;
  }}
  .fd-chip-dot {{ width: 6px; height: 6px; border-radius: 50%; background: currentColor; opacity: 0.9; }}
  .fd-chip--success {{ background: var(--fd-success-soft); color: var(--fd-success); border-color: #CBE8DF; }}
  .fd-chip--warning {{ background: var(--fd-warning-soft); color: var(--fd-warning); border-color: #F2DFBE; }}
  .fd-chip--danger {{ background: var(--fd-danger-soft); color: var(--fd-danger); border-color: #F6D3CE; }}
  .fd-chip--accent {{ background: var(--fd-accent-soft); color: var(--fd-accent); border-color: #D8E1FC; }}

  /* ---------- Panels ---------- */
  .fd-panel {{
    background: var(--fd-surface); border: 1px solid var(--fd-border);
    border-radius: var(--fd-radius); padding: 1.15rem 1.25rem;
    box-shadow: var(--fd-shadow);
  }}
  .fd-panel--muted {{ background: var(--fd-surface-muted); box-shadow: none; }}
  .fd-panel-title {{
    font-size: 0.83rem; font-weight: 620; letter-spacing: 0.01em;
    color: var(--fd-text); margin-bottom: 0.15rem;
  }}
  .fd-panel-text {{ font-size: 0.84rem; color: var(--fd-text-muted); line-height: 1.55; margin: 0; }}
  .fd-divider {{ height: 1px; background: var(--fd-border); margin: 1.4rem 0; border: 0; }}

  /* ---------- Hero ---------- */
  .fd-hero {{
    background: var(--fd-surface); border: 1px solid var(--fd-border);
    border-radius: 16px; padding: 2.3rem 2.4rem; box-shadow: var(--fd-shadow);
    margin-bottom: 1.5rem;
  }}
  .fd-hero h1 {{
    font-size: 2.25rem; font-weight: 660; letter-spacing: -0.03em;
    line-height: 1.15; margin: 0.9rem 0 0.7rem; max-width: 24ch;
  }}
  .fd-hero p {{ font-size: 1rem; color: var(--fd-text-muted); max-width: 54ch; margin: 0 0 1.3rem; }}
  .fd-hero-badges {{ display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1.4rem; }}

  /* ---------- Capability list ---------- */
  .fd-feature {{ display: flex; gap: 0.8rem; padding: 0.9rem 0; border-bottom: 1px solid var(--fd-border); }}
  .fd-feature:last-child {{ border-bottom: 0; }}
  .fd-feature-icon {{
    width: 34px; height: 34px; flex: 0 0 34px; border-radius: 9px;
    background: var(--fd-accent-soft); color: var(--fd-accent);
    display: flex; align-items: center; justify-content: center;
  }}
  .fd-feature-title {{ font-size: 0.9rem; font-weight: 600; margin-bottom: 0.15rem; }}
  .fd-feature-text {{ font-size: 0.84rem; color: var(--fd-text-muted); line-height: 1.5; }}

  /* ---------- Metrics ---------- */
  .fd-metrics {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 0.75rem; }}
  .fd-metric {{
    background: var(--fd-surface); border: 1px solid var(--fd-border);
    border-radius: var(--fd-radius); padding: 0.85rem 0.95rem; box-shadow: var(--fd-shadow);
  }}
  .fd-metric-label {{
    font-size: 0.72rem; font-weight: 600; letter-spacing: 0.06em;
    text-transform: uppercase; color: var(--fd-text-subtle); margin-bottom: 0.3rem;
  }}
  .fd-metric-value {{ font-size: 1.45rem; font-weight: 640; letter-spacing: -0.02em; line-height: 1.15; }}
  .fd-metric-hint {{ font-size: 0.76rem; color: var(--fd-text-subtle); margin-top: 0.2rem; }}

  /* ---------- Settings rows ---------- */
  .fd-row {{ display: flex; justify-content: space-between; align-items: center; gap: 1rem; padding: 0.55rem 0; }}
  .fd-row-label {{ font-size: 0.86rem; color: var(--fd-text-muted); }}
  .fd-row-value {{ font-size: 0.86rem; font-weight: 550; }}

  /* ---------- Empty state ---------- */
  .fd-empty {{
    border: 1px dashed var(--fd-border-strong); border-radius: var(--fd-radius);
    background: var(--fd-surface); padding: 2.4rem 1.5rem; text-align: center;
  }}
  .fd-empty-icon {{
    width: 44px; height: 44px; margin: 0 auto 0.8rem; border-radius: 12px;
    background: var(--fd-surface-muted); color: var(--fd-text-subtle);
    display: flex; align-items: center; justify-content: center; font-size: 1.15rem;
  }}
  .fd-empty-title {{ font-size: 0.94rem; font-weight: 600; margin-bottom: 0.3rem; }}
  .fd-empty-text {{ font-size: 0.84rem; color: var(--fd-text-muted); max-width: 46ch; margin: 0 auto; }}

  .fd-notice-caption {{ margin: 0.55rem 0 1.1rem; }}

  /* ---------- Controls ---------- */
  .stButton > button, .stDownloadButton > button {{
    font-family: inherit; font-weight: 560; font-size: 0.9rem;
    border-radius: 9px; border: 1px solid var(--fd-border-strong);
    background: var(--fd-surface); color: var(--fd-text);
    padding: 0.5rem 1rem; min-height: 2.5rem;
    transition: background 120ms ease, border-color 120ms ease, color 120ms ease;
    box-shadow: none;
  }}
  .stButton > button:hover, .stDownloadButton > button:hover {{
    border-color: var(--fd-border-strong); background: var(--fd-surface-muted); color: var(--fd-text);
  }}
  .stButton > button:focus-visible, .stDownloadButton > button:focus-visible {{
    outline: 2px solid var(--fd-accent); outline-offset: 2px;
  }}
  .stButton > button[kind="primary"], .stDownloadButton > button[kind="primary"] {{
    background: var(--fd-accent); border-color: var(--fd-accent); color: #fff;
  }}
  .stButton > button[kind="primary"]:hover, .stDownloadButton > button[kind="primary"]:hover {{
    background: var(--fd-accent-hover); border-color: var(--fd-accent-hover); color: #fff;
  }}
  .stButton > button:disabled, .stDownloadButton > button:disabled {{
    opacity: 0.5; cursor: not-allowed;
  }}

  /* Sidebar nav: active item uses the primary style */
  [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
    background: var(--fd-accent-soft); color: var(--fd-accent);
    border-color: #D8E1FC; font-weight: 620;
  }}
  [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
    background: #E4EAFD; color: var(--fd-accent); border-color: #CBD8FB;
  }}
  [data-testid="stSidebar"] .stButton > button:hover {{
    background: var(--fd-surface-muted);
  }}

  /* Inputs */
  .stTextInput input, .stNumberInput input, .stTextArea textarea, [data-baseweb="select"] > div {{
    border-radius: 8px !important; border-color: var(--fd-border-strong) !important;
    font-family: inherit !important; font-size: 0.88rem !important;
  }}
  [data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label {{
    font-size: 0.84rem !important; font-weight: 560 !important; color: var(--fd-text) !important;
  }}
  [data-testid="stCaptionContainer"] p {{ font-size: 0.78rem !important; color: var(--fd-text-subtle) !important; }}

  /* Sliders */
  .stSlider {{ padding-top: 0.1rem; }}
  [data-testid="stSliderTickBar"] {{ display: none; }}

  /* File uploader */
  [data-testid="stFileUploaderDropzone"] {{
    background: var(--fd-surface); border: 1px dashed var(--fd-border-strong);
    border-radius: var(--fd-radius); padding: 1.2rem;
  }}
  [data-testid="stFileUploaderDropzone"]:hover {{ border-color: var(--fd-accent); background: #FCFDFF; }}
  [data-testid="stFileUploaderDropzoneInstructions"] div span {{ font-size: 0.88rem !important; }}
  [data-testid="stFileUploaderDropzoneInstructions"] small {{ font-size: 0.76rem !important; color: var(--fd-text-subtle) !important; }}

  /* Expanders */
  [data-testid="stExpander"] {{
    border: 1px solid var(--fd-border); border-radius: var(--fd-radius);
    background: var(--fd-surface); box-shadow: none; overflow: hidden;
  }}
  [data-testid="stExpander"] summary {{
    font-size: 0.87rem; font-weight: 570; color: var(--fd-text); padding: 0.65rem 0.95rem;
  }}
  [data-testid="stExpander"] summary:hover {{ color: var(--fd-accent); }}
  [data-testid="stExpanderDetails"] {{ padding: 0.35rem 0.95rem 0.9rem; }}

  /* Tabs */
  .stTabs [data-baseweb="tab-list"] {{ gap: 0.25rem; border-bottom: 1px solid var(--fd-border); }}
  .stTabs [data-baseweb="tab"] {{
    font-size: 0.87rem; font-weight: 560; color: var(--fd-text-muted);
    padding: 0.45rem 0.7rem; background: transparent;
  }}
  .stTabs [aria-selected="true"] {{ color: var(--fd-accent) !important; }}
  .stTabs [data-baseweb="tab-highlight"] {{ background: var(--fd-accent); }}

  /* Dataframe */
  [data-testid="stDataFrame"] {{ border: 1px solid var(--fd-border); border-radius: 10px; }}

  /* Alerts */
  [data-testid="stAlert"] {{ border-radius: 10px; border: 1px solid var(--fd-border); }}

  /* Images: keep large photos inside a comfortable viewing area */
  [data-testid="stImage"] img {{
    border-radius: 10px; max-height: 620px; width: 100%; object-fit: contain;
    background: var(--fd-surface-muted);
  }}
  [data-testid="stImageCaption"] {{ font-size: 0.78rem !important; color: var(--fd-text-subtle) !important; }}

  /* Progress / spinner */
  .stSpinner > div {{ border-top-color: var(--fd-accent) !important; }}

  /* Camera input */
  [data-testid="stCameraInput"] video, [data-testid="stCameraInput"] img {{ border-radius: 10px; }}

  @media (max-width: 900px) {{
    [data-testid="stMainBlockContainer"], .block-container {{ padding: 1.4rem 1.1rem 3rem; }}
    .fd-hero {{ padding: 1.5rem 1.3rem; }}
    .fd-hero h1 {{ font-size: 1.75rem; }}
    .fd-page-title {{ font-size: 1.55rem; }}
  }}
</style>
"""
