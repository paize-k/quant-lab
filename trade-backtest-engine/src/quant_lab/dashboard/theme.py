"""Visual system for the dashboard: Tabler's admin palette and type scale,
adapted to Streamlit.

Design rules (see docs/theory/milestone-4b-dashboard.md section 11):

* one accent colour (Tabler blue) for interaction only; green and red are
  reserved for money going up or down, amber for "needs a look";
* soft status badges (tinted background + darker text of the same hue), never
  solid blocks, so a page full of statuses stays calm;
* small uppercase labels, larger tabular numbers: the eye goes to the value;
* white cards on a light grey page (dark: navy cards on a darker page).

Streamlit's own widgets are themed by ``.streamlit/config.toml``. This module
covers the few things config can't: card surfaces, badges, KPI tiles and
chart styling. Colours are picked from ``st.context.theme.type`` so light and
dark mode both hold contrast.
"""

from __future__ import annotations

from html import escape
from typing import Dict, Optional

import altair as alt

LIGHT: Dict[str, str] = {
    "page": "#f6f8fb", "card": "#ffffff", "border": "#e2e6ec", "text": "#182433", "muted": "#66758a",
    "primary": "#066fd1", "up": "#2fb344", "down": "#d63939", "warn": "#f59f00", "grid": "#eef1f5",
    # soft badge pairs: (background, text)
    "b_primary": "#e6f0fa|#04498a", "b_success": "#e9f7ec|#1d6e2b", "b_danger": "#fbebeb|#8f2121",
    "b_warning": "#fff4e0|#8a5a00", "b_neutral": "#eef1f5|#3d4b5c", "b_info": "#e8f4fb|#145a80",
}
DARK: Dict[str, str] = {
    "page": "#111a26", "card": "#182433", "border": "#26364a", "text": "#e3e8ef", "muted": "#8a9bb0",
    "primary": "#4a9ff0", "up": "#4cc764", "down": "#ef6b6b", "warn": "#ffb938", "grid": "#223144",
    "b_primary": "#16324f|#a9d0f7", "b_success": "#173a24|#9fe0ad", "b_danger": "#46202a|#f5b1b1",
    "b_warning": "#45351a|#ffd98a", "b_neutral": "#26364a|#c3cfdc", "b_info": "#173445|#a5d8f2",
}

# bot state -> (badge style, label)
STATE_BADGE = {
    "flat": ("neutral", "Flat"), "in_position": ("primary", "In position"),
    "entry_pending": ("warning", "Entry pending"), "exiting": ("warning", "Exiting"),
    "starting": ("info", "Starting"), "reconciling": ("info", "Reconciling"),
    "halted": ("danger", "Halted"), "stopped": ("neutral", "Stopped"),
}


# strategy-search status -> (badge style, chart colour key). Green only for a credible edge.
SEARCH_BADGE = {
    "queued": "neutral", "testing": "primary", "blocked": "neutral",
    "no_edge": "danger", "weak": "warning", "promising": "info", "credible": "success",
}
SEARCH_COLOUR = {"no_edge": "down", "weak": "warn", "promising": "primary", "credible": "up"}


def palette(theme_type: Optional[str]) -> Dict[str, str]:
    return DARK if theme_type == "dark" else LIGHT


def css(p: Dict[str, str]) -> str:
    return f"""<style>
:root {{ --ql-card:{p['card']}; --ql-border:{p['border']}; --ql-muted:{p['muted']};
        --ql-up:{p['up']}; --ql-down:{p['down']}; --ql-text:{p['text']}; --ql-primary:{p['primary']}; }}
.stApp {{ background:{p['page']}; }}
.block-container {{ padding-top:4.4rem !important; max-width:1480px; }}  /* tabs clear of the top bar */
[class*="st-key-card"] {{ background:var(--ql-card); border:1px solid var(--ql-border);
    border-radius:8px; padding:16px 18px; box-shadow:0 1px 2px rgba(24,36,51,.04); }}
.ql-eyebrow {{ font-size:.72rem; font-weight:600; letter-spacing:.06em; text-transform:uppercase;
    color:var(--ql-muted); margin:0 0 4px 0; }}
.ql-title {{ font-size:1.35rem; font-weight:650; margin:0; line-height:1.3; }}
.ql-sub {{ font-size:.85rem; color:var(--ql-muted); margin:2px 0 0 0; }}
.ql-section {{ font-size:1rem; font-weight:650; margin:.25rem 0 .5rem 0; }}
.ql-kpi .v {{ font-size:1.6rem; font-weight:650; font-variant-numeric:tabular-nums; line-height:1.15; }}
.ql-kpi.hero .v {{ font-size:2.4rem; }}
.ql-kpi.sm .v {{ font-size:1.15rem; }}
.ql-kpi .n {{ font-size:.8rem; color:var(--ql-muted); margin-top:2px; }}
.ql-up {{ color:var(--ql-up); }} .ql-down {{ color:var(--ql-down); }}
.ql-badge {{ display:inline-block; font-size:.72rem; font-weight:600; padding:2px 8px; border-radius:4px;
    line-height:1.5; vertical-align:middle; white-space:nowrap; }}
.ql-dot {{ display:inline-block; width:7px; height:7px; border-radius:50%; margin-right:6px;
    vertical-align:middle; }}
.ql-row {{ display:flex; align-items:center; justify-content:space-between; gap:8px; }}
.ql-bot {{ font-size:1.05rem; font-weight:650; letter-spacing:.01em; }}
.ql-meta {{ font-size:.8rem; color:var(--ql-muted); font-variant-numeric:tabular-nums; }}
.ql-grid {{ display:grid; grid-template-columns:repeat(2,1fr); gap:10px 16px; margin-top:12px; }}
.ql-note {{ font-size:.8rem; color:var(--ql-muted); font-weight:400; }}
.ql-live {{ animation:ql-pulse 1.6s ease-in-out infinite; }}
@keyframes ql-pulse {{ 0%,100% {{ opacity:1; }} 50% {{ opacity:.25; }} }}
.ql-flow {{ display:flex; flex-wrap:wrap; align-items:stretch; gap:8px; margin-top:4px; }}
.ql-step {{ flex:1 1 110px; border:1px solid var(--ql-border); border-radius:6px; padding:8px 12px; }}
.ql-step .v {{ font-size:1.3rem; font-weight:650; font-variant-numeric:tabular-nums; }}
.ql-arrow {{ align-self:center; color:var(--ql-muted); }}
.ql-idea {{ padding:10px 0; border-top:1px solid var(--ql-border); }}
.ql-idea:first-of-type {{ border-top:0; padding-top:2px; }}
.ql-bar {{ height:8px; border-radius:4px; background:var(--ql-border); overflow:hidden; margin-top:6px; }}
.ql-bar > span {{ display:block; height:100%; background:var(--ql-primary); border-radius:4px; transition:width .6s; }}
.ql-feed {{ font-size:.85rem; padding:5px 0; border-top:1px solid var(--ql-border); }}
[data-testid="stSidebar"] .ql-title {{ font-size:1.1rem; }}
[data-testid="stTabs"] button p {{ font-weight:600; }}
.ql-grid-3 {{ grid-template-columns:repeat(3,1fr); margin-top:0; }}
[class*="st-key-card"] {{ margin-bottom:2px; }}
/* Phones (under 640 px): Streamlit already stacks st.columns; this tightens
   the page so a bot card fits the screen without zooming. */
@media (max-width: 640px) {{
  /* !important: Streamlit's own small-screen rule would win and tuck the tabs under the top bar */
  .block-container {{ padding:4.4rem .7rem 3rem .7rem !important; }}
  [class*="st-key-card"] {{ padding:12px 13px; }}
  .ql-kpi .v {{ font-size:1.3rem; }}
  .ql-kpi.hero .v {{ font-size:1.8rem; }}
  .ql-kpi.sm .v {{ font-size:1.05rem; }}
  .ql-grid {{ gap:8px 12px; }}
  .ql-grid-3 .ql-kpi .v {{ font-size:1.1rem; }}
  .ql-title {{ font-size:1.2rem; }}
  [data-testid="stTabs"] [role="tablist"] {{ overflow-x:auto; scrollbar-width:none; }}
}}
</style>"""


def badge(p: Dict[str, str], style: str, text: str) -> str:
    bg, fg = p[f"b_{style}"].split("|")
    return f'<span class="ql-badge" style="background:{bg};color:{fg}">{escape(text)}</span>'


def state_badge(p: Dict[str, str], state: str) -> str:
    style, label = STATE_BADGE.get(state, ("neutral", state.replace("_", " ").capitalize()))
    return badge(p, style, label)


def dot(color: str) -> str:
    return f'<span class="ql-dot" style="background:{color}"></span>'


def signed_class(x: Optional[float]) -> str:
    if x is None or abs(x) < 1e-9:
        return ""
    return "ql-up" if x > 0 else "ql-down"


def kpi(label: str, value: str, note: str = "", cls: str = "", hero: bool = False, small: bool = False) -> str:
    n = f'<div class="n">{escape(note)}</div>' if note else ""
    size = " hero" if hero else (" sm" if small else "")
    return (f'<div class="ql-kpi{size}"><div class="ql-eyebrow">{escape(label)}</div>'
            f'<div class="v {cls}">{escape(value)}</div>{n}</div>')


def chart_config(chart: alt.Chart, p: Dict[str, str]) -> alt.Chart:
    """Quiet axes: no domain lines, light grid, muted labels."""
    return (chart.configure(background="transparent", font="Inter, system-ui, sans-serif")
            .configure_view(strokeWidth=0)
            .configure_axis(domain=False, ticks=False, gridColor=p["grid"], labelColor=p["muted"],
                            titleColor=p["muted"], labelFontSize=11, titleFontSize=11, titleFontWeight=500,
                            labelPadding=6)
            .configure_legend(labelColor=p["muted"], titleColor=p["muted"], orient="top", title=None,
                              labelFontSize=11))
