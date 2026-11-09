import re

from ahis.reader import robustness as rb

TEXT = ("The aircraft approximately 5 miles from COATE was advised to expect Runway 31L; we noticed the EICAS "
        "message and informed the controller. ZZZZZ departure, then Runway 31L again, over COATE.")


def test_reword_changes_words_and_keeps_case():
    out = rb.reword(TEXT)
    assert "airplane" in out and "about" in out and "observed" in out and "told" in out
    assert out.startswith("The airplane")


def test_entities_swap_runway_and_fix_consistently_but_keep_acronyms():
    out = rb.swap_entities(TEXT, seed=1)
    runways = re.findall(r"Runway (\d{1,2}[LRC]?)", out)
    assert len(runways) == 2 and runways[0] == runways[1] and runways[0] != "31L" and runways[0].endswith("L")
    assert "COATE" not in out and out.count("COATE") == 0
    fixes = re.findall(r"over (\w{5})", out)
    assert fixes and fixes[0] in out.split("from ")[1]          # the same replacement is used both times
    assert "EICAS" in out and "ZZZZZ" in out


def test_typos_are_seeded_and_only_touch_long_words():
    a, b = rb.typos(TEXT, seed=3, rate=1.0), rb.typos(TEXT, seed=3, rate=1.0)
    assert a == b and a != TEXT
    assert rb.typos(TEXT, seed=3, rate=0.0) == TEXT
    short = "the cat sat on a mat"
    assert rb.typos(short, seed=3, rate=1.0) == short


def test_all_is_deterministic_and_different():
    assert rb.PERTURBATIONS["all"](TEXT, seed=5) == rb.PERTURBATIONS["all"](TEXT, seed=5)
    assert rb.PERTURBATIONS["all"](TEXT, seed=5) != TEXT


def test_flip_stats():
    before = [{"anomaly": {"A", "B"}}, {"anomaly": {"A"}}]
    after = [{"anomaly": {"A", "B"}}, {"anomaly": {"B"}}]
    s = rb.flip_stats(before, after, "anomaly")
    assert s["changed"] == [0, 1] and s["edits"] == [0, 2]
