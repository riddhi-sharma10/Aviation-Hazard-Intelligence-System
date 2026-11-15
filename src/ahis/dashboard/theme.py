"""Colour theme "night ops" (docs/DASHBOARD.md): dark navy by default, a light option, fixed model colours.

Rules kept here so every page agrees:
  * amber means "read this caveat" and is never used for a model;
  * green and red are only for check results, never for "better" or "worse" forecasts (the differences are not significant);
  * the four forecast models keep the same colour and line style everywhere, with B distinct because it is the model under test.
"""

from __future__ import annotations

import re

DARK = {
    "bg": "#0B1626", "surface": "#12233A", "border": "#223754", "text": "#E6EDF5", "muted": "#8FA3BA",
    "primary": "#38BDF8", "caution": "#F5A524", "good": "#34D399", "bad": "#F87171",
}
LIGHT = {
    "bg": "#F6F8FB", "surface": "#FFFFFF", "border": "#D5DEE9", "text": "#0B1626", "muted": "#5B6B80",
    "primary": "#0369A1", "caution": "#B45309", "good": "#047857", "bad": "#B91C1C",
}
PALETTES = {"dark": DARK, "light": LIGHT}

# Same in both themes (docs/DASHBOARD.md, "Chart colors").
MODEL_COLORS = {"A": "#7C8DA6", "A+": "#38BDF8", "A++": "#A78BFA", "B": "#E879F9"}
MODEL_DASH = {"A": "dot", "A+": "solid", "A++": "dash", "B": "dashdot"}
MODEL_NAMES = {"A": "A (weather, traffic, season)", "A+": "A+ (adds lagged raw counts)",
               "A++": "A++ (adds human-coded shares)", "B": "B (adds text-classifier shares)"}

# Node colours by graph axis. Distinct from the model colours and from the caution amber.
AXIS_COLORS = {"anomaly": "#38BDF8", "contributing_factor": "#34D399", "human_factor": "#A78BFA",
               "hazard": "#FB7185", "primary_problem": "#7C8DA6"}

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")


def palette(mode: str = "dark") -> dict:
    return PALETTES.get(mode, DARK)


def base_rate_color(mode: str = "dark") -> str:
    """The dashed base-rate line: light on dark, dark on light."""
    return palette(mode)["text"]


def plotly_layout(mode: str = "dark", **extra) -> dict:
    """Layout keywords for every figure: transparent backgrounds, theme text and grid colours, compact margins."""
    p = palette(mode)
    layout = dict(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color=p["text"], size=13),
        margin=dict(l=40, r=20, t=50, b=40),
        xaxis=dict(gridcolor=p["border"], zerolinecolor=p["border"], linecolor=p["border"]),
        yaxis=dict(gridcolor=p["border"], zerolinecolor=p["border"], linecolor=p["border"]),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor=p["surface"], font_color=p["text"]),
    )
    layout.update(extra)
    return layout


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    if not HEX.match(hex_color):
        raise ValueError(f"not a #RRGGBB colour: {hex_color!r}")
    r, g, b = (int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"


def _luminance(hex_color: str) -> float:
    def lin(c):
        c /= 255
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (lin(int(hex_color[i:i + 2], 16)) for i in (1, 3, 5))
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def contrast(fg: str, bg: str) -> float:
    """WCAG contrast ratio between two #RRGGBB colours."""
    a, b = sorted((_luminance(fg), _luminance(bg)), reverse=True)
    return (a + 0.05) / (b + 0.05)


def css(mode: str = "dark") -> str:
    """Page CSS: cards, banners, badges, metric tiles. Colours come from the palette so the dark and light themes both work."""
    p = palette(mode)
    return f"""
<style>
.block-container {{ padding-top: 2rem; max-width: 1200px; }}
.ahis-banner {{ border-left: 4px solid {p['caution']}; background: {hex_to_rgba(p['caution'], 0.12)}; color: {p['text']};
  padding: .7rem 1rem; border-radius: 6px; margin: .5rem 0 1rem 0; font-size: .95rem; }}
.ahis-banner.info {{ border-left-color: {p['primary']}; background: {hex_to_rgba(p['primary'], 0.10)}; }}
.ahis-banner.good {{ border-left-color: {p['good']}; background: {hex_to_rgba(p['good'], 0.10)}; }}
.ahis-banner.bad {{ border-left-color: {p['bad']}; background: {hex_to_rgba(p['bad'], 0.10)}; }}
.ahis-card {{ border: 1px solid {p['border']}; background: {p['surface']}; border-radius: 8px; padding: .8rem 1rem; margin: .4rem 0; }}
.ahis-card .k {{ color: {p['muted']}; font-size: .8rem; text-transform: uppercase; letter-spacing: .04em; }}
.ahis-card .v {{ font-size: 1.7rem; font-weight: 600; color: {p['text']}; line-height: 1.2; }}
.ahis-card .s {{ color: {p['muted']}; font-size: .85rem; }}
.ahis-badge {{ display: inline-block; padding: 0 .55rem; border-radius: 999px; font-size: .78rem; font-weight: 600; border: 1px solid; }}
.ahis-badge.good {{ color: {p['good']}; border-color: {p['good']}; }}
.ahis-badge.bad {{ color: {p['bad']}; border-color: {p['bad']}; }}
.ahis-badge.muted {{ color: {p['muted']}; border-color: {p['muted']}; }}
.ahis-badge.caution {{ color: {p['caution']}; border-color: {p['caution']}; }}
.ahis-chip {{ display: inline-block; padding: 0 .5rem; margin: 0 .25rem .25rem 0; border-radius: 4px; background: {p['surface']};
  border: 1px solid {p['border']}; font-size: .82rem; }}
.ahis-phase {{ border: 1px solid {p['border']}; background: {p['surface']}; border-radius: 8px; padding: .5rem .7rem; font-size: .85rem; height: 100%; }}
.ahis-phase b {{ color: {p['primary']}; }}
</style>
"""


def banner_html(text: str, kind: str = "caution") -> str:
    if kind not in ("caution", "info", "good", "bad"):
        raise ValueError(f"unknown banner kind {kind!r}")
    cls = "" if kind == "caution" else f" {kind}"
    return f'<div class="ahis-banner{cls}">{text}</div>'


def badge_html(text: str, kind: str = "muted") -> str:
    if kind not in ("good", "bad", "muted", "caution"):
        raise ValueError(f"unknown badge kind {kind!r}")
    return f'<span class="ahis-badge {kind}">{text}</span>'


def card_html(key: str, value: str, sub: str = "") -> str:
    s = f'<div class="s">{sub}</div>' if sub else ""
    return f'<div class="ahis-card"><div class="k">{key}</div><div class="v">{value}</div>{s}</div>'


# The standing caveats, one wording for every page (docs/DASHBOARD.md "Design rules", CLAUDE.md "Rules that must not be broken").
CAVEAT_ASSOCIATION = ("<b>Association, not causation.</b> A path means two labels co-occur on reports more often than chance. "
                      "It does not show that one causes the other.")
CAVEAT_FORECAST = ("<b>Read every probability next to its base rate.</b> These forecasts are weak: the models score only slightly above chance, "
                   "and no comparison is statistically detectable. Series are never ranked, because each has only 5 to 9 elevated months.")
CAVEAT_PLANNER = ("<b>Illustrative only.</b> The limits are made up, the score is a rule applied to past data, and there is no ground truth "
                  "for a right investigation. This is a method demonstration, not a risk ranking.")
CAVEAT_REAL_DATA = "Real NASA ASRS data only. No LLM and no paid service is used anywhere in this app."
