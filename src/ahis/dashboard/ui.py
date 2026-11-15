"""Streamlit helpers shared by every page: page setup and theme, banners, artifact guard and cached loaders.

Kept thin on purpose. Logic that can be tested without a browser lives in the sibling modules; this file only wires it to Streamlit.
The pages set HF_HUB_OFFLINE=1 (through this module) so nothing is downloaded at run time: the MiniLM weights must be cached once (docs/DEMO.md).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import html
from pathlib import Path

import pandas as pd
import streamlit as st

from ..config import ROOT, load_config, resolve
from . import theme

# (path relative to the repo, what it is, how to get it). Extends the demo's list (ahis.demo.flow.ARTIFACTS) with the dashboard's extras.
EXTRA_ARTIFACTS = {
    "data/processed/labels/region_month_shares.csv": ("the region-month factor shares", "python scripts/label_corpus.py (or the shared Drive copy)"),
}


def artifact_info(rel: str) -> tuple[str, str]:
    from ..demo.flow import ARTIFACTS
    for p, what, how in ARTIFACTS:
        if p == rel:
            return what, how
    return EXTRA_ARTIFACTS.get(rel, ("a required file", "see docs/DEMO.md, 'Before you start'"))


def missing(rels: list[str]) -> list[str]:
    return [r for r in rels if not (ROOT / r).exists()]


def mode() -> str:
    """'dark' or 'light', from the theme the viewer is using. Defaults to dark."""
    try:
        t = st.context.theme.type
        return t if t in ("dark", "light") else "dark"
    except Exception:
        return "dark"


def setup(title: str, icon: str = "✈️", caption: str | None = None) -> str:
    """First call on every page: page config, theme CSS, title. Returns the theme mode for the charts."""
    st.set_page_config(page_title=f"{title} · AHIS", page_icon=icon, layout="wide", initial_sidebar_state="expanded")
    m = mode()
    st.markdown(theme.css(m), unsafe_allow_html=True)
    with st.sidebar:
        st.markdown("**AHIS** · Aviation Hazard Intelligence System")
        st.caption(theme.CAVEAT_REAL_DATA)
    st.title(title)
    if caption:
        st.caption(caption)
    return m


def banner(text: str, kind: str = "caution") -> None:
    st.markdown(theme.banner_html(text, kind), unsafe_allow_html=True)


def card(key: str, value: str, sub: str = "") -> None:
    st.markdown(theme.card_html(html.escape(key), html.escape(str(value)), html.escape(sub)), unsafe_allow_html=True)


def badge(text: str, kind: str = "muted") -> str:
    return theme.badge_html(html.escape(text), kind)


def chips(items, kind: str = "") -> str:
    """Small inline tags for a set of labels."""
    if not items:
        return '<span style="opacity:.6">none</span>'
    return "".join(f'<span class="ahis-chip">{html.escape(str(i))}</span>' for i in sorted(items))


def guard(rels: list[str]) -> None:
    """Stop the page with a clear message (not a traceback) if a needed file is missing, naming the command that builds it."""
    gone = missing(rels)
    if not gone:
        return
    st.error("This page needs files that are not on this machine yet.")
    for r in gone:
        what, how = artifact_info(r)
        st.markdown(f"- `{r}` ({what}). Get it with: `{how}`")
    st.caption("See docs/DEMO.md, section 'Before you start'. The data is not in git; copy it from the shared Drive or rebuild it.")
    st.stop()


def plot(fig, key: str | None = None) -> None:
    """Plotly figure that fills the width. Our own template is used, so Streamlit's theme override is switched off."""
    try:
        st.plotly_chart(fig, theme=None, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, theme=None, use_container_width=True, key=key)


def table(df: pd.DataFrame, **kw) -> None:
    kw.setdefault("hide_index", True)
    try:
        st.dataframe(df, width="stretch", **kw)
    except TypeError:
        st.dataframe(df, use_container_width=True, **kw)


def md_text(rel: str) -> str:
    from .mdtables import read_text
    return read_text(rel)


# ---- cached loaders. cache_resource returns the same object every time (no copy), which matters for a 50k-row frame. --------------------

@st.cache_resource(show_spinner="Loading the cleaned ASRS reports...")
def load_clean() -> pd.DataFrame:
    from ..asrs import loader
    return loader.read_clean(resolve(load_config()["data"]["clean_path"]))


@st.cache_resource(show_spinner="Loading the analysts' codes for 51,319 reports (about a minute the first time)...")
def load_corpus():
    from ..assistant import verify
    return verify.Corpus.from_frame(load_clean())


@st.cache_resource(show_spinner="Loading the reader's labels...")
def load_labels() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/labels/labels_long.csv", dtype={"acn": str})


@st.cache_resource(show_spinner="Loading the region-month shares...")
def load_shares() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/processed/labels/region_month_shares.csv")


@st.cache_resource(show_spinner="Loading the knowledge graph...")
def load_graph():
    from ..assistant import graph_evidence
    return graph_evidence.load()


@st.cache_resource(show_spinner="Loading the report snippets...")
def load_meta() -> pd.DataFrame:
    m = pd.read_csv(ROOT / "data/processed/assistant/meta.csv", dtype={"acn": str}, usecols=["acn", "month", "region", "snippet"])
    return m.drop_duplicates("acn").set_index("acn")


@st.cache_resource(show_spinner="Loading the pinned forecast predictions...")
def load_predictions() -> pd.DataFrame:
    from . import forecast_view
    return forecast_view.load_predictions()


@st.cache_resource(show_spinner="Building the report table...")
def load_report_table() -> pd.DataFrame:
    from ..planner import candidates
    return candidates.report_table(load_clean(), load_config())


@st.cache_resource(show_spinner="Loading the planner's world (counts, reports, labels)...")
def load_planner_world():
    from ..planner import evaluate
    return evaluate.load_world(load_config())


@st.cache_resource(show_spinner="Loading the retrieval index and the embedding model (offline)...")
def warm_assistant() -> bool:
    """Load everything `answer()` needs once, so the first question is not slow. Raises with a readable message if something is missing."""
    from ..assistant import forecast_evidence, graph_evidence, retrieval
    retrieval.default_index()
    retrieval.default_encoder()
    graph_evidence.load()
    forecast_evidence.default_table()
    return True


def read_path(rel: str) -> Path:
    return ROOT / rel
