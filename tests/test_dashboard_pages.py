"""Smoke tests for the Streamlit pages: each page must run to the end without an exception (D-40).

Pages that need data files are skipped when the files are absent (the data is not in git). The heavy ones (Reader and Assistant load the
analysts' codes for 51,319 reports) run only when AHIS_HEAVY_TESTS=1.
"""

import os
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HEAVY = os.environ.get("AHIS_HEAVY_TESTS") == "1"

# page -> (files it needs, heavy?)
PAGES = {
    "app/Home.py": ([], False),
    "app/pages/3_Trends.py": (["data/interim/asrs_clean.csv", "data/processed/labels/region_month_shares.csv"], False),
    "app/pages/4_Knowledge_Graph.py": (["data/processed/graph/ahis_graph.json"], False),
    "app/pages/5_Forecast.py": (["data/processed/forecast/predictions.csv"], False),
    "app/pages/7_Evaluation_and_Robustness.py": ([], False),
    "app/pages/8_Planner.py": (["data/interim/asrs_clean.csv", "data/processed/labels/labels_long.csv"], False),
    "app/pages/2_Reports_and_Reader.py": (["data/interim/asrs_clean.csv", "data/processed/labels/labels_long.csv"], True),
    "app/pages/6_Assistant.py": (["data/interim/asrs_clean.csv", "data/processed/graph/ahis_graph.json", "data/processed/assistant/meta.csv",
                                  "data/processed/assistant/embeddings.npy", "data/processed/forecast/predictions.csv"], True),
}


@pytest.mark.parametrize("page", sorted(PAGES))
def test_page_runs_without_an_exception(page):
    needs, heavy = PAGES[page]
    gone = [f for f in needs if not (ROOT / f).exists()]
    if gone:
        pytest.skip(f"missing {gone}")
    if heavy and not HEAVY:
        pytest.skip("heavy page; set AHIS_HEAVY_TESTS=1")
    at = AppTest.from_file(str(ROOT / page), default_timeout=600).run()
    assert not at.exception, [str(e.value) for e in at.exception]


def test_a_missing_file_gives_a_message_not_a_traceback(monkeypatch, tmp_path):
    """The guard names the missing file and the command that builds it."""
    from ahis.dashboard import ui
    assert ui.missing(["data/processed/does_not_exist.csv"]) == ["data/processed/does_not_exist.csv"]
    what, how = ui.artifact_info("data/processed/graph/ahis_graph.json")
    assert "graph" in what and "build_graph" in how


def test_every_page_file_is_listed_and_numbered():
    files = sorted(p.name for p in (ROOT / "app" / "pages").glob("*.py"))
    assert files == sorted(Path(p).name for p in PAGES if "pages/" in p)
    assert [int(f.split("_")[0]) for f in files] == list(range(2, 2 + len(files)))
