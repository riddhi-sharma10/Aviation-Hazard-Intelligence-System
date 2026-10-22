"""Phase 1: fine-tuned DistilBERT reader (free, runs locally on the Mac).

One shared encoder with a linear head per axis. Multi-label axes use sigmoid + BCE; primary_problem
uses softmax + cross-entropy (ASRS codes exactly one). Per-axis thresholds are tuned on a val subset
(micro F1), never on dev or eval. Decoding rules match TfidfBaseline so the systems are comparable.
"""

from __future__ import annotations

import numpy as np

from .baselines import NONEMPTY_AXES, SINGLE_LABEL_AXES
from .data import AXES

MODEL_NAME = "distilbert-base-uncased"


def _device():
    import torch
    if torch.cuda.is_available():                 # Colab GPU
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class TransformerReader:
    name = "distilbert"

    def __init__(self, labels: dict[str, list[str]], max_len: int = 256, seed: int = 42):
        self.labels, self.max_len, self.seed = labels, max_len, seed
        self.threshold: dict[str, float] = {}

    def _build(self):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(MODEL_NAME)
        enc = AutoModel.from_pretrained(MODEL_NAME)
        heads = torch.nn.ModuleDict({ax: torch.nn.Linear(enc.config.dim, len(self.labels[ax])) for ax in AXES})
        self.net = torch.nn.ModuleDict({"enc": enc, "heads": heads}).to(_device())

    def _forward(self, ids, mask):
        h = self.net["enc"](input_ids=ids, attention_mask=mask).last_hidden_state[:, 0]
        return {ax: self.net["heads"][ax](h) for ax in AXES}

    def _batch(self, texts):
        t = self.tok(texts, truncation=True, max_length=self.max_len, padding=True, return_tensors="pt")
        dev = _device()
        return t["input_ids"].to(dev), t["attention_mask"].to(dev)

    def _targets(self, gold):
        import torch
        out = {}
        for ax in AXES:
            idx = {l: i for i, l in enumerate(self.labels[ax])}
            if ax in SINGLE_LABEL_AXES:
                out[ax] = torch.tensor([idx[next(iter(g[ax]))] if g[ax] else 0 for g in gold])
            else:
                y = np.zeros((len(gold), len(idx)), dtype="float32")
                for r, g in enumerate(gold):
                    for l in g[ax]:
                        y[r, idx[l]] = 1
                out[ax] = torch.from_numpy(y)
        return {k: v.to(_device()) for k, v in out.items()}

    def fit(self, narratives, gold, val_narratives, gold_val, epochs=2, batch=16, lr=5e-5, log=print):
        import time
        import torch
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self._build()
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=0.01)
        steps = epochs * ((len(narratives) + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.06 * steps), (steps - s) / (0.94 * steps)))
        step, t0 = 0, time.time()
        for ep in range(epochs):
            self.net.train()
            order = rng.permutation(len(narratives))
            for i in range(0, len(order), batch):
                b = order[i:i + batch]
                ids, mask = self._batch([narratives[j] for j in b])
                tgt = self._targets([gold[j] for j in b])
                logits = self._forward(ids, mask)
                loss = sum(
                    torch.nn.functional.cross_entropy(logits[ax], tgt[ax]) if ax in SINGLE_LABEL_AXES
                    else torch.nn.functional.binary_cross_entropy_with_logits(logits[ax], tgt[ax])
                    for ax in AXES)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                if step % 25 == 0:
                    log(f"epoch {ep + 1}/{epochs} step {step}/{steps} loss {loss.item():.3f} "
                        f"{time.time() - t0:.0f}s elapsed")
        proba = self._proba(val_narratives)
        self.threshold = {ax: self._tune(ax, proba[ax], [g[ax] for g in gold_val]) for ax in AXES}
        return self

    def _proba(self, narratives, batch=32):
        import torch
        self.net.eval()
        order = np.argsort([len(n) for n in narratives])        # similar lengths -> less padding
        out = {ax: np.zeros((len(narratives), len(self.labels[ax])), dtype="float32") for ax in AXES}
        with torch.no_grad():
            for i in range(0, len(order), batch):
                b = order[i:i + batch]
                logits = self._forward(*self._batch([narratives[j] for j in b]))
                for ax in AXES:
                    p = torch.softmax(logits[ax], -1) if ax in SINGLE_LABEL_AXES else torch.sigmoid(logits[ax])
                    out[ax][b] = p.cpu().numpy()
        return out

    def _decode(self, axis, proba, thr):
        labels = np.array(self.labels[axis])
        out = []
        for row in proba:
            if axis in SINGLE_LABEL_AXES:
                out.append({labels[int(row.argmax())]})
                continue
            s = {labels[j] for j in np.flatnonzero(row >= thr)}
            if not s and axis in NONEMPTY_AXES:
                s = {labels[int(row.argmax())]}
            out.append(s)
        return out

    def _tune(self, axis, proba, gold):
        from ..eval import metrics
        if axis in SINGLE_LABEL_AXES:
            return float("nan")
        grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
        f1s = [metrics.multilabel_prf(gold, self._decode(axis, proba, t))["micro"]["f1"] for t in grid]
        return float(grid[int(np.argmax(f1s))])

    def predict(self, narratives):
        proba = self._proba(narratives)
        per_axis = {ax: self._decode(ax, proba[ax], self.threshold[ax]) for ax in AXES}
        return [{ax: per_axis[ax][i] for ax in AXES} for i in range(len(narratives))]
