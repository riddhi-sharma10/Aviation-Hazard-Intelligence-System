"""Phase 4 (recommended note of the feature list): a small Transformer encoder implemented explicitly, trained from scratch.

DistilBERT (reader/transformer.py) is a pretrained model that we fine-tuned. This one is written out part by part so the course topic is
visible in the code: token + position embeddings, multi-head scaled dot-product self-attention with a padding mask, residual connections,
layer normalisation, a position-wise feed-forward network, masked mean pooling, and one linear head per label axis. No pretrained weights, no
download: the word vocabulary is built from the training narratives. It is trained and scored with the same machinery as the DistilBERT reader
(per-epoch validation, best epoch kept, thresholds tuned on validation only), so the numbers are comparable.
Expectation: with about 32,000 training reports and no pretraining it should score below TF-IDF and DistilBERT. That is a result, not a failure.
"""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np

from .data import AXES
from .transformer import TransformerReader, _device

PAD, UNK = 0, 1
_TOKEN = re.compile(r"[a-z0-9']+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def build_vocab(texts: list[str], size: int = 30000, min_count: int = 2) -> dict[str, int]:
    """Most frequent training words; ids 0 and 1 are padding and unknown."""
    counts = Counter(w for t in texts for w in tokenize(t))
    words = [w for w, c in counts.most_common(size - 2) if c >= min_count]
    return {w: i + 2 for i, w in enumerate(words)}


def build_modules(vocab_size: int, n_axes_labels: dict[str, int], d_model: int, n_layers: int, n_heads: int, d_ff: int,
                  max_len: int, dropout: float):
    import torch
    from torch import nn

    class SelfAttention(nn.Module):
        """Multi-head scaled dot-product self-attention: softmax(Q K^T / sqrt(d_head)) V, padded positions masked out."""

        def __init__(self):
            super().__init__()
            assert d_model % n_heads == 0
            self.h, self.dk = n_heads, d_model // n_heads
            self.q, self.k, self.v, self.o = (nn.Linear(d_model, d_model) for _ in range(4))
            self.drop = nn.Dropout(dropout)
            self.last_weights = None

        def forward(self, x, mask):
            b, t, _ = x.shape
            split = lambda z: z.view(b, t, self.h, self.dk).transpose(1, 2)           # (b, heads, t, dk)
            q, k, v = split(self.q(x)), split(self.k(x)), split(self.v(x))
            scores = q @ k.transpose(-2, -1) / math.sqrt(self.dk)                       # (b, heads, t, t)
            scores = scores.masked_fill(~mask[:, None, None, :], float("-inf"))        # a token never attends to padding
            w = torch.softmax(scores, dim=-1)
            self.last_weights = w.detach()
            out = (self.drop(w) @ v).transpose(1, 2).reshape(b, t, d_model)
            return self.o(out)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = SelfAttention()
            self.n1, self.n2 = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
            self.ff = nn.Sequential(nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))
            self.drop = nn.Dropout(dropout)

        def forward(self, x, mask):
            x = self.n1(x + self.drop(self.attn(x, mask)))          # residual + layer norm (post-norm, as in the original paper)
            return self.n2(x + self.drop(self.ff(x)))

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
            self.pos = nn.Embedding(max_len, d_model)               # learned positions
            self.blocks = nn.ModuleList(Block() for _ in range(n_layers))
            self.drop = nn.Dropout(dropout)

        def forward(self, ids, mask):
            x = self.tok(ids) * math.sqrt(d_model) + self.pos(torch.arange(ids.shape[1], device=ids.device))[None]
            x = self.drop(x)
            for blk in self.blocks:
                x = blk(x, mask)
            m = mask.unsqueeze(-1).to(x.dtype)
            return (x * m).sum(1) / m.sum(1).clamp(min=1.0)         # masked mean pooling over real tokens

    heads = nn.ModuleDict({ax: nn.Linear(d_model, n) for ax, n in n_axes_labels.items()})
    return nn.ModuleDict({"enc": Encoder(), "heads": heads})


class MiniTransformerReader(TransformerReader):
    """Same fit / predict interface as TransformerReader; only the model and the tokenizer differ."""

    def __init__(self, labels, max_len: int = 384, seed: int = 42, name: str = "mini_transformer", vocab_size: int = 30000,
                 d_model: int = 128, n_layers: int = 2, n_heads: int = 4, d_ff: int = 512, dropout: float = 0.1):
        super().__init__(labels, max_len=max_len, seed=seed, name=name)
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
        self.vocab: dict[str, int] = {}

    def _build(self):
        c = self.cfg
        self.net = build_modules(len(self.vocab) + 2, {ax: len(self.labels[ax]) for ax in AXES}, c["d_model"], c["n_layers"],
                                 c["n_heads"], c["d_ff"], self.max_len, c["dropout"]).to(_device())

    def _forward(self, ids, mask):
        z = self.net["enc"](ids, mask)
        return {ax: self.net["heads"][ax](z) for ax in AXES}

    def encode(self, texts: list[str]):
        import torch
        rows = [[self.vocab.get(w, UNK) for w in tokenize(t)[: self.max_len]] or [UNK] for t in texts]
        width = max(len(r) for r in rows)
        ids = torch.zeros((len(rows), width), dtype=torch.long)
        for i, r in enumerate(rows):
            ids[i, : len(r)] = torch.tensor(r)
        return ids, ids != PAD

    def _batch(self, texts):
        ids, mask = self.encode(texts)
        dev = _device()
        return ids.to(dev), mask.to(dev)

    def n_parameters(self) -> int:
        return int(sum(p.numel() for p in self.net.parameters()))

    def fit(self, narratives, gold, val_narratives, gold_val, epochs=20, batch=64, lr=1e-3, log=print):
        self.vocab = build_vocab(narratives, self.cfg["vocab_size"])
        log(f"vocabulary: {len(self.vocab) + 2:,} tokens (training narratives only)")
        out = super().fit(narratives, gold, val_narratives, gold_val, epochs=epochs, batch=batch, lr=lr, log=log)
        log(f"parameters: {self.n_parameters():,}")
        return out
