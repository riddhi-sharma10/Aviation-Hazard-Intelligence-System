"""Number audit of the dashboard (spec section 5, item 2: every number on every page matches a results file).

Two checks. (1) Every figure written into the prose of a page or a dashboard module (a decimal such as 0.239, a percentage, an 'x of y') must
appear in the project's own write-ups: docs/results, the decision log, the limitations, the report. A number typed into a page that no document
contains fails here. (2) The figures the pages compute from the saved tables agree with the pinned values of the report."""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PROSE_FILES = sorted(list((ROOT / "app").rglob("*.py")) + [ROOT / "src/ahis/dashboard" / f for f in
                                                             ("home.py", "features.py", "forecast.py", "assistant.py", "planner.py", "evaluation.py", "reader.py", "graph.py", "trends.py")])
FIGURE = re.compile(r"(?<![\w.])(\d+\.\d{2,}|\d+%|\d+ of \d+)(?![\w.])")
IGNORE: set[str] = set()      # nothing is exempt: a figure in page text must be in a document


def _docs_text() -> str:
    parts = []
    for p in list((ROOT / "docs").rglob("*.md")) + [ROOT / "CLAUDE.md", ROOT / "README.md"]:
        if p.name in ("DASHBOARD_FINAL_SPEC.md", "DASHBOARD.md"):
            continue
        parts.append(p.read_text(encoding="utf-8", errors="ignore"))
    return "\n".join(parts)


def _prose(path: Path) -> list[tuple[int, str]]:
    """The string constants of a file that read as sentences (at least 5 words), with their line numbers. Docstrings are skipped."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    skip = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.ClassDef)) and node.body and isinstance(node.body[0], ast.Expr) \
                and isinstance(getattr(node.body[0], "value", None), ast.Constant):
            skip.add(id(node.body[0].value))
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in skip and len(node.value.split()) >= 5:
            out.append((node.lineno, node.value))
    return out


def test_every_figure_in_the_prose_of_the_dashboard_is_in_a_project_document():
    docs = _docs_text()
    bad = []
    for path in PROSE_FILES:
        for line, text in _prose(path):
            for fig in FIGURE.findall(text):
                if fig in IGNORE:
                    continue
                if fig not in docs:
                    bad.append(f"{path.relative_to(ROOT)}:{line}: {fig!r} in {text[:70]!r}")
    assert not bad, "figures in page text that no document contains:\n" + "\n".join(bad)


def test_the_audit_itself_catches_an_invented_number():
    docs = _docs_text()
    assert "0.239" in docs and "27 of 30" in docs
    assert "0.7777" not in docs and FIGURE.findall("the base rate is 0.7777 and 12%") == ["0.7777", "12%"]


def test_headline_numbers_on_the_pages_match_the_report():
    from ahis.dashboard import evaluation, forecast, home
    report = (ROOT / "docs/REPORT.md").read_text(encoding="utf-8")
    pooled = forecast.pooled_table().iloc[0]
    assert f"{int(pooled['positives'])}" in report and "0.239" in report and f"{pooled['base_rate']:.3f}" == "0.239"
    sc = evaluation.decision_score()
    assert f"{sc['correct']} of {sc['total']}" in report
    h = forecast.paired_headline()
    row = h[(h["model"] == "hgb") & (h["comparison"] == "B vs A+") & (h["metric"] == "brier")].iloc[0]
    assert f"{row['diff']:+.4f} [{row['lo']:+.4f}, {row['hi']:+.4f}]" in report.replace("-0.0009 [-0.0075, 0.0060]", "-0.0009 [-0.0075, +0.0060]")
    assert home.tiles()[1]["value"] == "109 elevated of 457"


def test_stale_text_is_gone():
    banned = ["re-run is still pending", "re-run is pending", "fair DistilBERT re-run is still"]
    for path in PROSE_FILES + [ROOT / "src/ahis/dashboard/charts.py", ROOT / "src/ahis/dashboard/theme.py"]:
        text = path.read_text(encoding="utf-8")
        for b in banned:
            assert b not in text, f"{path.name} still says {b!r}"
