import numpy as np

from ahis.reader import baselines, evidence as ev
from ahis.reader.data import AXES

LABELS = {ax: ["fire", "weather"] for ax in AXES}


def _corpus():
    rng = np.random.default_rng(0)
    fire = ["smoke and fire came from the engine.", "crew saw flames near the engine and smoke."]
    wx = ["thunderstorm and heavy rain ahead of us.", "strong turbulence in the storm cloud."]
    filler = ["we flew the usual route today.", "the passengers were seated and calm.", "tower gave us a normal clearance."]
    docs, gold = [], []
    for i in range(160):
        has_fire, has_wx = rng.random() < .5, rng.random() < .5
        s = list(rng.choice(filler, 2))
        if has_fire:
            s.insert(1, str(rng.choice(fire)))
        if has_wx:
            s.append(str(rng.choice(wx)))
        docs.append(" ".join(s))
        labs = ({"fire"} if has_fire else set()) | ({"weather"} if has_wx else set())
        gold.append({ax: set(labs) for ax in AXES})
    return docs, gold


def _model():
    docs, gold = _corpus()
    return baselines.TfidfBaseline(max_features=2000, C=4.0, seed=1).fit(docs[:120], gold[:120], docs[120:], gold[120:], LABELS), docs


def test_split_sentences_uses_only_terminators_and_drops_fragments():
    s = ev.split_sentences("We saw smoke; then fire! Ok. Tower called us back to the field? yes")
    assert s[0] == "We saw smoke; then fire!" and "Ok." not in s and any(x.startswith("Tower") for x in s)
    assert ev.split_sentences("hi") == ["hi"] and ev.split_sentences("   ") == []


def test_evidence_is_the_sentence_with_the_label_words():
    m, _ = _model()
    f = ev.EvidenceFinder(m)
    text = "we flew the usual route today. crew saw flames near the engine and smoke. the passengers were seated and calm."
    e = f.find(text, "anomaly", "fire")
    assert "flames" in e.sentence and e.index == 1
    assert e.support > 0.5 and e.drop > 0 and e.prob_full > 0.5
    w = f.find("tower gave us a normal clearance. strong turbulence in the storm cloud.", "anomaly", "weather")
    assert "turbulence" in w.sentence


def test_unknown_label_gives_none_and_random_drop_is_smaller_on_average():
    m, docs = _model()
    f = ev.EvidenceFinder(m)
    assert f.find(docs[0], "anomaly", "no such label") is None
    rng = np.random.default_rng(0)
    top, rand = [], []
    for d in docs[:60]:
        e = f.find(d, "anomaly", "fire")
        r = f.random_drop(d, "anomaly", "fire", rng)
        if e is not None and r is not None and "fire" in d + "flames smoke":
            top.append(e.drop), rand.append(r)
    assert np.mean(top) >= np.mean(rand)
