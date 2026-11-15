"""Number audit for the Phase 6 write-up (D-35): every figure quoted in docs/results/phase6_planner.md must appear in the generated tables
docs/results/phase6_planner_eval.md (written by scripts/evaluate_planner.py). Reads committed files only; needs no data."""

import re
from pathlib import Path

import pytest

R = Path(__file__).resolve().parents[1] / "docs" / "results"


def _norm(path) -> str:
    text = " ".join((R / path).read_text(encoding="utf-8").split())
    return re.sub(r"(?<=\d),(?=\d{3})", "", text)          # 164,636 and 164636 are the same figure


GEN, WRITE = _norm("phase6_planner_eval.md"), _norm("phase6_planner.md")

# (figure as it appears in the generated tables, figure as it appears in the write-up)
FIGURES = [("4.737", "4.737"), ("164636", "164636"), ("705940", "705940"), ("| 30 | 19 | 176 |", "| 30 | 176 |"), ("29 of 29", "29 of 29"),
           ("18 of 29", "18 of 29"), ("20 of 29", "20 of 29"), ("19 of 29", "19 of 29"), ("0.043", "0.043"), ("0.020", "0.020"), ("0.044", "0.044"),
           ("764978, 8", "764978, **8**"), ("4160, 0", "4160, 0"), ("40941, 0", "40941, 0"), ("209163, 0", "209163, 0"), ("10404, 0", "10404, 0"),
           ("| 119 |", "| 119 |"), ("| 103 |", "| 103 |"), ("| 407 |", "| 407 |"), ("| 78 |", "78 nodes"),
           ("145 chosen series-months, 28 (0.19)", "145 series-months chosen over the 29 plans, **28 (19%)**"), ("all 436 candidate series-months", "all 436 candidate series-months"),
           ("117 (0.27)", "**117 (27%)**")]


@pytest.mark.parametrize("gen,written", FIGURES)
def test_each_figure_in_the_writeup_is_in_the_generated_tables(gen, written):
    assert gen in GEN, f"{gen!r} not in the generated tables"
    assert written in WRITE, f"{written!r} not in the write-up"


STABILITY = {"max_items=3": "0.60", "max_items=7": "0.93", "max_per_region=1": "0.73", "max_per_region=3": "0.96", "max_per_category=1": "0.60", "max_per_category=3": "0.88",
             "min_reports=2": "0.99", "min_reports=5": "0.66", "window_months=2": "0.61", "window_months=4": "0.74", "theme_share=0.0": "0.83", "theme_share=1.0": "0.88"}


@pytest.mark.parametrize("setting,kept", sorted(STABILITY.items()))
def test_the_stability_figures_quoted_are_the_generated_ones(setting, kept):
    m = re.search(re.escape(setting) + r" \| 29 \| (\d\.\d\d)", GEN)
    assert m and m.group(1) == kept, (setting, m and m.group(1))
    assert kept in WRITE


def test_the_example_scale_and_the_scope_statements_are_present():
    assert "48 candidates" in WRITE and "(19 to 36 of them eligible" in WRITE
    assert "no ground truth" in GEN and "nothing here is an accuracy" in GEN
    for needle in ("makes **no claim to help real investigators**", "not a measure of risk", "Do not use the order as a risk ranking"):
        assert needle in WRITE, needle
