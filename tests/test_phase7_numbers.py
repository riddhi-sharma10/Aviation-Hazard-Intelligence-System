"""Number audit for docs/REPORT.md (D-36): every row of docs/NUMBERS.md must appear in the report and in its source file.
Reads committed files only; needs no data."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _norm(text: str) -> str:
    return " ".join(text.split())


def _rows():
    rows = []
    for line in (ROOT / "docs" / "NUMBERS.md").read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[1].endswith(".md") and cells[0] != "number":
            rows.append((cells[0], cells[1], cells[2]))
    return rows


ROWS = _rows()
REPORT = _norm((ROOT / "docs" / "REPORT.md").read_text(encoding="utf-8"))


def test_the_table_is_parsed_and_every_source_file_exists():
    assert len(ROWS) >= 60
    for _, src, _ in ROWS:
        assert (ROOT / src).exists(), src


@pytest.mark.parametrize("number,src,what", ROWS)
def test_each_number_is_in_the_report_and_in_its_source(number, src, what):
    assert number in REPORT, f"{number!r} is not in docs/REPORT.md"
    source = _norm((ROOT / src).read_text(encoding="utf-8"))
    assert number in source, f"{number!r} ({what}) is not in {src}"


def test_every_decimal_in_the_report_has_a_row_in_the_table():
    """A figure with a decimal point (other than a date, ID, version, arXiv number or model name) that is not in NUMBERS.md has no recorded source."""
    listed = {m.lstrip("+-") for n, _, _ in ROWS for m in re.findall(r"[+-]?\d+\.\d+", n)}
    text = re.sub(r"D-\d+|\d{4}-\d{2}(-\d{2})?|arXiv \d+\.\d+|Sonnet 4\.6|k_sd 1\.5|below 1\.0|schema v1\.0", " ", REPORT)
    text = re.sub(r"\b\d{4}\.\d{5}\b", " ", text)                               # arXiv numbers
    missing = sorted({m.lstrip("+-") for m in re.findall(r"[+-]?\d+\.\d+", text)} - listed)
    assert not missing, f"decimals in REPORT.md with no row in NUMBERS.md: {missing}"


def test_the_report_keeps_the_wording_rules():
    assert "we found no" in REPORT.lower() and "nobody has" not in REPORT.lower()
    assert "negative result" in REPORT and "not causation" in REPORT and "never run" in REPORT
    assert "zero-expense" in REPORT and "not** run on the 500-report eval set" in REPORT
    for name in ("Zhang and Mahadevan 2019", "AACKG", "AI4AirSafe", "2604.13101", "2608.04697"):
        assert name in REPORT, name
    assert "Review status" in REPORT and "has not happened yet" in REPORT      # the report must not claim a review that has not happened


# ---- Phase 8A: numbers in the other documents an examiner reads -----------------------------------------------------------------

OTHER = ["README.md", "docs/DEMO.md", "docs/QA_PREP.md", "docs/FUTURE_WORK.md"]
SOURCES = [*sorted((ROOT / "docs" / "results").glob("*.md")), ROOT / "docs" / "decisions.md", ROOT / "docs" / "KNOWN_LIMITATIONS.md",
           ROOT / "docs" / "demo" / "transcript.txt", ROOT / "docs" / "NUMBERS.md", ROOT / "docs" / "REPORT.md", ROOT / "docs" / "PHASE1_CHECKLIST.md"]
FIGURE = re.compile(r"\d[\d,]*\.\d+%?|\d[\d,]*%|\b\d+ of \d+\b|\b\d{1,3},\d{3}\b")
IGNORE = {"0.5", "1.5", "3.13", "1.0"}


@pytest.mark.parametrize("doc", OTHER)
def test_every_figure_in_the_other_documents_exists_in_a_source_file(doc):
    corpus = _norm(" ".join(p.read_text(encoding="utf-8") for p in SOURCES if p.exists()))
    text = re.sub(r"D-\d+|\d{4}-\d{2}(-\d{2})?|arXiv \d+\.\d+|\b\d{4}\.\d{5}\b|Sonnet 4\.6|k_sd 1\.5|v1\.0|v\d+\.\d+", " ", _norm((ROOT / doc).read_text(encoding="utf-8")))
    missing = sorted({m for m in FIGURE.findall(text) if m not in IGNORE and m not in corpus})
    assert not missing, f"{doc}: figures with no source in the results files, the decisions or the transcript: {missing}"
