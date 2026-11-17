"""Colour theme "night ops": dark navy by default, a light option, fixed model colours (docs/DASHBOARD.md, spec section 1 and 4).

Rules kept here so every page agrees:
  * amber means "read this caveat" and is never used for a model;
  * green and red are only for check results, never for "better" or "worse" forecasts (the differences are not significant);
  * the four forecast models keep one colour and one line style everywhere, B visually distinct because it is the model under test.
"""

from __future__ import annotations

import re

DARK = {"bg": "#0B1626", "surface": "#12233A", "border": "#223754", "text": "#E6EDF5", "muted": "#8FA3BA",
        "primary": "#38BDF8", "caution": "#F5A524", "good": "#34D399", "bad": "#F87171"}
LIGHT = {"bg": "#F6F8FB", "surface": "#FFFFFF", "border": "#D5DEE9", "text": "#0B1626", "muted": "#5B6B80",
         "primary": "#0369A1", "caution": "#B45309", "good": "#047857", "bad": "#B91C1C"}
PALETTES = {"dark": DARK, "light": LIGHT}

# Same in both themes.
MODEL_COLORS = {"A": "#7C8DA6", "A+": "#38BDF8", "A++": "#A78BFA", "B": "#E879F9", "rules": "#FB923C"}
MODEL_DASH = {"A": "dot", "A+": "solid", "A++": "dash", "B": "dashdot", "rules": "longdash"}
MODEL_NAMES = {"A": "A (weather, traffic, season)", "A+": "A+ (adds lagged raw counts)", "A++": "A++ (adds human-coded shares)",
               "B": "B (adds text-classifier shares)", "rules": "Expert rules (IF-THEN on weather and traffic)"}
AXIS_COLORS = {"anomaly": "#38BDF8", "contributing_factor": "#34D399", "human_factor": "#A78BFA", "hazard": "#FB7185",
               "primary_problem": "#7C8DA6"}
READER_COLORS = {"analysts": "#38BDF8", "reader": "#E879F9"}

HEX = re.compile(r"^#[0-9A-Fa-f]{6}$")

# The standing caveats, one wording for every page (spec section 0; CLAUDE.md "Rules that must not be broken").
FOOTER = "Real NASA ASRS data only. No LLM and no paid service is used anywhere in this app."
CAVEAT_ASSOCIATION = ("<b>Association only, not causation.</b> A path means two labels co-occur on reports more often than chance. "
                      "It does not show that one causes the other.")
CAVEAT_FORECAST = ("<b>Read every probability next to its base rate.</b> These forecasts are weak: every model scores only slightly above chance, "
                   "and no comparison between models is detectable. Series are never ranked, because each has only 5 to 9 elevated months. "
                   "The test has 109 elevated months, and each region's weather is one station.")
CAVEAT_HGB = ("Gradient-boosting numbers depend on the machine (D-26): the same code gives a PR-AUC about 0.03 apart on two machines. "
              "These come from the pinned predictions file and are never regenerated.")
CAVEAT_PLANNER = ("<b>Illustrative only.</b> The limits are made up, the score is a rule applied to past data, and there is no ground truth for a "
                  "right investigation. The order is not a risk ranking (hindsight check: 19% of chosen items were elevated afterwards, against 27% of all candidates).")
CAVEAT_READER_BIAS = ("<b>Agreement with the analysts, not fairness to people.</b> A gap means the reader agrees less with the analysts' codes for that "
                      "group. The codes are noisy too, and with this many groups some flags will be chance.")
CAVEAT_CITATION = ("A citation is <b>supported by the analysts' codes</b>, never \"shown in the report\": a hand-check found the codes and a reading of the "
                   "narrative differ on 30% of claims.")
CAVEAT_NOT_PROOF = "Not proof that the text carries no information: with 109 elevated months the test could only see large effects."


def palette(mode: str = "dark") -> dict:
    return PALETTES.get(mode, DARK)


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


def base_rate_color(mode: str = "dark") -> str:
    """The dashed base-rate line: light on dark, dark on light."""
    return palette(mode)["text"]


def plotly_layout(mode: str = "dark", **extra) -> dict:
    """Layout keywords for every figure: transparent backgrounds, theme text and grid colours, compact margins."""
    p = palette(mode)
    axis = dict(gridcolor=p["border"], zerolinecolor=p["border"], linecolor=p["border"])
    layout = dict(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(color=p["text"], size=13),
                  margin=dict(l=40, r=20, t=50, b=40), xaxis=dict(axis), yaxis=dict(axis), legend=dict(bgcolor="rgba(0,0,0,0)"),
                  hoverlabel=dict(bgcolor=p["surface"], font_color=p["text"]))
    layout.update(extra)
    return layout


def css(mode: str = "dark") -> str:
    """Page CSS. Streamlit's own theme is dark (.streamlit/config.toml); the light option overrides the main surfaces here."""
    p = palette(mode)
    light = ""
    if mode == "light":
        light = f"""
.stApp, [data-testid="stHeader"] {{ background: {p['bg']}; color: {p['text']}; }}
[data-testid="stSidebar"], [data-testid="stSidebar"] > div {{ background: {p['surface']}; }}
.stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li, .stApp label, .stApp span,
[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] {{ color: {p['text']}; }}
[data-testid="stCaptionContainer"] {{ color: {p['muted']}; }}
.stApp code {{ background: {p['border']}; color: {p['text']}; }}
[data-testid="stExpander"] {{ border-color: {p['border']}; }}
"""
    return f"""
<style>
{light}
.block-container {{ padding-top: 2rem; max-width: 1240px; }}
.ahis-banner {{ border-left: 4px solid {p['caution']}; background: {hex_to_rgba(p['caution'], 0.12)}; color: {p['text']};
  padding: .7rem 1rem; border-radius: 6px; margin: .5rem 0 1rem 0; font-size: .95rem; }}
.ahis-banner.info {{ border-left-color: {p['primary']}; background: {hex_to_rgba(p['primary'], 0.10)}; }}
.ahis-banner.good {{ border-left-color: {p['good']}; background: {hex_to_rgba(p['good'], 0.10)}; }}
.ahis-banner.bad {{ border-left-color: {p['bad']}; background: {hex_to_rgba(p['bad'], 0.10)}; }}
.ahis-card {{ border: 1px solid {p['border']}; background: {p['surface']}; border-radius: 8px; padding: .8rem 1rem; margin: .4rem 0; }}
.ahis-card .k {{ color: {p['muted']}; font-size: .78rem; text-transform: uppercase; letter-spacing: .04em; }}
.ahis-card .v {{ font-size: 1.6rem; font-weight: 600; color: {p['text']}; line-height: 1.2; }}
.ahis-card .s {{ color: {p['muted']}; font-size: .84rem; }}
.ahis-badge {{ display: inline-block; padding: 0 .55rem; border-radius: 999px; font-size: .78rem; font-weight: 600; border: 1px solid; }}
.ahis-badge.good {{ color: {p['good']}; border-color: {p['good']}; }}
.ahis-badge.bad {{ color: {p['bad']}; border-color: {p['bad']}; }}
.ahis-badge.muted {{ color: {p['muted']}; border-color: {p['muted']}; }}
.ahis-badge.caution {{ color: {p['caution']}; border-color: {p['caution']}; }}
.ahis-chip {{ display: inline-block; padding: 0 .5rem; margin: 0 .25rem .25rem 0; border-radius: 4px; background: {p['surface']};
  border: 1px solid {p['border']}; font-size: .82rem; }}
.ahis-chip.agree {{ border-color: {p['good']}; background: {hex_to_rgba(p['good'], 0.14)}; }}
.ahis-chip.only {{ border-color: {p['caution']}; background: {hex_to_rgba(p['caution'], 0.12)}; }}
.ahis-narr {{ border: 1px solid {p['border']}; background: {p['surface']}; border-radius: 8px; padding: .9rem 1.1rem; line-height: 1.6; }}
.ahis-narr mark {{ background: {hex_to_rgba(p['caution'], 0.35)}; color: {p['text']}; padding: 0 .1rem; border-radius: 3px; }}
.ahis-footer {{ color: {p['muted']}; font-size: .8rem; border-top: 1px solid {p['border']}; margin-top: 2rem; padding-top: .6rem; }}
.ahis-src {{ color: {p['muted']}; font-size: .8rem; }}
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


def chip_html(text: str, kind: str = "") -> str:
    if kind not in ("", "agree", "only"):
        raise ValueError(f"unknown chip kind {kind!r}")
    return f'<span class="ahis-chip {kind}">{text}</span>'
