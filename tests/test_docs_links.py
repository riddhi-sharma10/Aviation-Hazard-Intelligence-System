"""Phase 8E: no dead file paths in the documents a reader or examiner opens first. Checks markdown links and backticked repo paths
(docs/, scripts/, src/, tests/, configs/, schemas/) against the files in the repository. Paths under data/ are gitignored and not checked."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCS = ["README.md", "CLAUDE.md", "docs/REPORT.md", "docs/DEMO.md", "docs/NUMBERS.md", "docs/FUTURE_WORK.md", "docs/QA_PREP.md",
        "docs/REHEARSAL_LOG.md", "docs/KNOWN_LIMITATIONS.md", "docs/ROADMAP.md"]
PATH = re.compile(r"`((?:docs|scripts|src|tests|configs|schemas)/[A-Za-z0-9_./-]+)`")
LINK = re.compile(r"\]\(([^)#\s]+)\)")
SKIP_PARTS = ("<", "*", "{")


def _exists(base: Path, rel: str) -> bool:
    return (base / rel).exists() or (ROOT / rel).exists()


@pytest.mark.parametrize("doc", DOCS)
def test_backticked_repo_paths_exist(doc):
    p = ROOT / doc
    if not p.exists():
        pytest.skip(f"{doc} does not exist")
    missing = []
    for rel in PATH.findall(p.read_text(encoding="utf-8")):
        rel = rel.rstrip("./")
        if any(s in rel for s in SKIP_PARTS) or rel.startswith("docs/ceiling/") and False:
            continue
        if not _exists(p.parent, rel):
            missing.append(rel)
    assert not missing, f"{doc} names files that do not exist: {sorted(set(missing))}"


@pytest.mark.parametrize("doc", DOCS)
def test_markdown_links_resolve(doc):
    p = ROOT / doc
    if not p.exists():
        pytest.skip(f"{doc} does not exist")
    missing = [t for t in LINK.findall(p.read_text(encoding="utf-8")) if not t.startswith(("http", "mailto")) and not _exists(p.parent, t)]
    assert not missing, f"{doc} has dead links: {sorted(set(missing))}"
