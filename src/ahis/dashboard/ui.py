"""Streamlit helpers shared by every page: page setup and theme, banners, the data-status panel, the artifact guard and cached loaders.

Kept thin on purpose: logic that can be tested without a browser lives in the sibling modules; this file only wires it to Streamlit.
HF_HUB_OFFLINE=1 is set here so nothing is downloaded at run time: the MiniLM weights must be cached once (docs/DEMO.md).
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import html

import pandas as pd
import streamlit as st

from ..config import ROOT, load_config, resolve
from . import status, theme

SOURCE_PREFIX = "Source: "


# ---- page frame ------------------------------------------------------------------------------------------------------------------

def mode() -> str:
    """'dark' (default) or 'light', from the sidebar toggle."""
    return "light" if st.session_state.get("ahis_light_theme") else "dark"


def setup(title: str, icon: str = "✈️", caption: str | None = None) -> str:
    """First call on every page: page config, theme toggle and CSS, sidebar (brand, data status), title. Returns the theme mode for the charts."""
    st.set_page_config(page_title=f"{title} · AHIS", page_icon=icon, layout="wide", initial_sidebar_state="expanded")
    with st.sidebar:
        st.markdown("**AHIS** · Aviation Hazard Intelligence System")
        st.toggle("Light theme", key="ahis_light_theme", help="The default is the dark 'night ops' theme.")
    m = mode()
    st.markdown(theme.css(m), unsafe_allow_html=True)
    with st.sidebar:
        data_status_panel(compact=True)
    st.title(title)
    if caption:
        st.caption(caption)
    return m


def footer() -> None:
    """Last call on every page: the standing banner (spec section 1)."""
    st.markdown(f'<div class="ahis-footer">{html.escape(theme.FOOTER)}</div>', unsafe_allow_html=True)


def data_status_panel(compact: bool = False) -> None:
    """Which gitignored artifacts are on this machine and what each missing one blocks (spec section 1)."""
    frame = status.check()
    if compact:
        with st.expander(f"Data status: {status.summary(frame)}", expanded=bool((~frame['present']).any())):
            for _, r in frame.iterrows():
                if r["present"]:
                    st.markdown(f"✅ `{r['file'].split('/')[-1]}`")
                else:
                    st.markdown(f"⚠️ `{r['file'].split('/')[-1]}` is missing. It stops: {r['blocks when missing']}.")
            st.caption("Full list with the build commands: Home page.")
        return
    shown = frame.assign(present=frame["present"].map({True: "present", False: "MISSING"}))[["file", "what", "present", "size_mb", "blocks when missing", "how to get it"]]
    table(shown)


# ---- small building blocks -------------------------------------------------------------------------------------------------------

def banner(text: str, kind: str = "caution") -> None:
    st.markdown(theme.banner_html(text, kind), unsafe_allow_html=True)


def card(key: str, value: str, sub: str = "") -> None:
    st.markdown(theme.card_html(html.escape(key), html.escape(str(value)), html.escape(sub)), unsafe_allow_html=True)


def badge(text: str, kind: str = "muted") -> str:
    return theme.badge_html(html.escape(text), kind)


def chips(items, kind: str = "") -> str:
    """Small inline tags for a set of labels; `kind` is '', 'agree' or 'only'."""
    if not items:
        return '<span style="opacity:.6">none</span>'
    return "".join(theme.chip_html(html.escape(str(i)), kind) for i in sorted(items))


def chip_row(agree, only) -> str:
    """Chips for the labels two sources share (green) followed by those only this source has (amber); 'none' if both are empty."""
    if not agree and not only:
        return chips(())
    return (chips(agree, "agree") if agree else "") + (chips(only, "only") if only else "")


def link(page: str, label: str) -> None:
    """A link to another page of the app. Falls back to plain text where the page cannot be resolved (for example when a page is run on its own in a test)."""
    try:
        st.page_link(page, label=label)
    except Exception:
        st.markdown(f"{label} (open it from the sidebar)")


def source(text: str) -> None:
    """The source line under a chart or table: the results file or decision the numbers came from (spec section 0)."""
    st.markdown(f'<div class="ahis-src">{SOURCE_PREFIX}{html.escape(text)}</div>', unsafe_allow_html=True)


def missing(rels: list[str]) -> list[str]:
    return status.missing(rels, ROOT)


def guard(rels: list[str]) -> None:
    """Stop the page with a clear message (not a traceback) if a needed file is missing, naming the command that builds it."""
    gone = missing(rels)
    if not gone:
        return
    st.error("This page needs files that are not on this machine yet.")
    for r in gone:
        what, how = status.info(r)
        st.markdown(f"- `{r}` ({what}). Get it with: `{how}`")
    st.caption("The data is not in git; copy it from the shared Drive or rebuild it. See docs/DEMO.md, 'Before you start'.")
    footer()
    st.stop()


def soft_guard(rels: list[str], what_it_blocks: str) -> bool:
    """For a part of a page: True if every file is present. Otherwise shows which file is missing and the command, and returns False."""
    gone = missing(rels)
    for r in gone:
        w, how = status.info(r)
        st.warning(f"{what_it_blocks} needs `{r}` ({w}). Get it with: `{how}`")
    return not gone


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


def safe(fn, *args, default=None, what: str = "this part"):
    """Call a loader from a saved-result parser; a missing or reformatted file becomes a readable message, never a traceback on screen."""
    try:
        return fn(*args)
    except (KeyError, FileNotFoundError, ValueError) as e:
        st.warning(f"Could not read {what}: {e}")
        return default


# ---- cached loaders (cache_resource returns the same object every time, which matters for a 50k-row frame) ------------------------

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


@st.cache_resource(show_spinner="Indexing the reports...")
def load_report_index() -> pd.DataFrame:
    from . import reader
    return reader.report_index(load_labels(), load_clean())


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
    from . import forecast
    return forecast.load_predictions()


@st.cache_resource(show_spinner="Loading the expert-rule probabilities...")
def load_expert():
    from . import forecast
    return forecast.load_expert()


@st.cache_resource(show_spinner="Building the report table...")
def load_report_table() -> pd.DataFrame:
    from . import trends
    return trends.report_category_table(load_clean(), load_config())


@st.cache_resource(show_spinner="Loading the planner's world (counts, reports, labels)...")
def load_planner_world():
    from ..planner import evaluate
    return evaluate.load_world(load_config())


@st.cache_resource(show_spinner="Fitting the TF-IDF reader on the train split for evidence quotes (about 1 to 3 minutes, once)...")
def load_evidence_finder():
    from . import reader
    _, finder = reader.fit_reader(load_clean(), load_config())
    return finder


@st.cache_resource(show_spinner="Loading the retrieval index and the embedding model (offline)...")
def warm_assistant() -> bool:
    """Load everything `answer()` needs once, so the first question is not slow. Raises with a readable message if something is missing."""
    from ..assistant import forecast_evidence, graph_evidence, retrieval
    retrieval.default_index()
    retrieval.default_encoder()
    graph_evidence.load()
    forecast_evidence.default_table()
    return True
