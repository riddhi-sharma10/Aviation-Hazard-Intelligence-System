import numpy as np
import pytest

torch = pytest.importorskip("torch")


@pytest.fixture(autouse=True)
def _cpu(monkeypatch):
    """Tiny models: run on the CPU so the tests never touch (or freeze) the laptop's GPU."""
    monkeypatch.setenv("AHIS_DEVICE", "cpu")
    torch.set_num_threads(1)          # torch and scikit-learn in one process can deadlock on OpenMP (macOS); one thread avoids it

from ahis.reader import mini_transformer as mt
from ahis.reader.data import AXES

LABELS = {ax: ["fire", "weather", "other"] for ax in AXES}


def _model(**kw):
    m = mt.MiniTransformerReader(LABELS, max_len=32, d_model=16, n_layers=2, n_heads=2, d_ff=32, vocab_size=200, **kw)
    m.vocab = mt.build_vocab(["smoke fire engine smoke fire", "storm rain weather storm rain"], 200, min_count=1)
    m._build()
    return m


def test_vocab_tokenizer_and_encoding():
    v = mt.build_vocab(["The engine FIRE; smoke", "smoke smoke engine"], 10, min_count=2)
    assert set(v) == {"smoke", "engine"} and min(v.values()) == 2
    m = _model()
    ids, mask = m.encode(["smoke zzz fire", "fire"])
    assert ids.shape == (2, 3) and mask.tolist() == [[True, True, True], [True, False, False]]
    assert ids[0, 1].item() == mt.UNK                                  # unknown word
    assert mt.tokenize("Runway 31L; engine's") == ["runway", "31l", "engine's"]


def test_attention_rows_sum_to_one_and_ignore_padding():
    m = _model()
    m.net.eval()
    ids, mask = m.encode(["smoke fire engine", "fire"])
    m._forward(ids, mask)
    w = m.net["enc"].blocks[0].attn.last_weights                       # (batch, heads, t, t)
    assert torch.allclose(w.sum(-1), torch.ones_like(w.sum(-1)), atol=1e-5)
    assert w[1, :, :, 1:].abs().max().item() == 0.0                    # the short text pays no attention to its padding


def test_padding_does_not_change_the_output():
    m = _model()
    m.net.eval()
    a = m._forward(*m.encode(["smoke fire"]))
    b = m._forward(*m.encode(["smoke fire", "storm rain weather storm rain weather"]))     # padded to a longer batch
    for ax in AXES:
        assert torch.allclose(a[ax][0], b[ax][0], atol=1e-5)


def test_it_can_learn_a_tiny_task():
    rng = np.random.default_rng(0)
    docs, gold = [], []
    for _ in range(120):
        f, w = rng.random() < .5, rng.random() < .5
        docs.append(("smoke fire engine " if f else "calm flight ") + ("storm rain weather" if w else "normal route"))
        g = ({"fire"} if f else set()) | ({"weather"} if w else set())
        gold.append({ax: g or {"other"} for ax in AXES})
    m = mt.MiniTransformerReader(LABELS, max_len=16, d_model=24, n_layers=1, n_heads=2, d_ff=48, vocab_size=100, seed=0)
    m.fit(docs[:90], gold[:90], docs[90:], gold[90:], epochs=25, batch=16, lr=3e-3, log=lambda *_: None)
    pred = m.predict(docs[90:])
    acc = np.mean([p["anomaly"] == g["anomaly"] for p, g in zip(pred, gold[90:])])
    assert acc > 0.7 and m.best_epoch >= 1 and m.n_parameters() > 0
