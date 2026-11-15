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
    text = re.sub(r"\d{4}\.\d{5}", " ", text)                               # arXiv numbers
    missing = sorted({m.lstrip("+-") for m in re.findall(r"[+-]?\d+\.\d+", text)} - listed)
    assert not missing, f"decimals in REPORT.md with no row in NUMBERS.md: {missing}"


def test_the_report_keeps_the_wording_rules():
    assert "we found no" in REPORT.lower() and "nobody has" not in REPORT.lower()
    assert "negative result" in REPORT and "not causation" in REPORT and "never run" in REPORT
    assert "zero-expense" in REPORT and "not** run on the 500-report eval set" in REPORT
    for name in ("Zhang and Mahadevan 2019", "AACKG", "AI4AirSafe", "2604.13101", "2608.04697"):
        assert name in REPORT, name
    assert "Review status" in REPORT and "has not happened yet" in REPORT      # the report must not claim a review that has not happened
