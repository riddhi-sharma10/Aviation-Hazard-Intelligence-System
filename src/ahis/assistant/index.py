"""Embedding index over the ASRS narratives (Phase 5, retrieval side; decision D-29).

Only the NARRATIVE is embedded. The synopsis (analyst-written, it leaks the codes) and the ACN never reach the
embedding model. The ACN is metadata, and it is a string everywhere (labels_long.csv stores integers; the
clean table and this index store text).

Files written to the index directory (gitignored; share over Drive, never commit):
    embeddings.npy   float32, one L2-normalised row per report, so a dot product is the cosine similarity
    meta.csv         one row per report, same order as embeddings.npy: acn, month, region, split, snippet,
                     hazard_categories, human_codes, predicted_labels (the last three are JSON text)
    index_info.json  embedding model, number of reports, dimension
    shards/          partial embeddings while building, so an interrupted run resumes (see build_embeddings)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from ..asrs import taxonomy
from ..data import airports
from ..reader import data as reader_data

AXES = reader_data.AXES
Encoder = Callable[[list[str]], np.ndarray]   # list of texts -> (n, dim) float array, L2-normalised


def region_of(airport: str, resolved: bool) -> str:
    """Same rule as scripts/label_corpus.py: the FAA region of a resolved airport, else 'Other'."""
    return airports.faa_region(airport) if resolved else "Other"


def split_of(month: str, cfg: dict) -> str:
    s = cfg["splits"]
    return "train" if month <= s["train_end"] else "val" if month <= s["val_end"] else "test"


def predicted_by_acn(labels_long: pd.DataFrame) -> dict[str, dict[str, list[str]]]:
    """acn -> axis -> labels the TF-IDF reader predicted (predicted == 1), from labels_long.csv."""
    pos = labels_long[labels_long["predicted"] == 1]
    out: dict[str, dict[str, list[str]]] = {}
    for acn, axis, label in zip(pos["acn"].astype(str), pos["axis"], pos["label"]):
        out.setdefault(acn, {}).setdefault(axis, []).append(label)
    return out


def build_meta(clean: pd.DataFrame, predicted: dict[str, dict[str, list[str]]], cfg: dict,
               snippet_chars: int = 400) -> pd.DataFrame:
    """One metadata row per usable report. `clean` is the table from ahis.asrs.loader.read_clean."""
    clean = reader_data.usable(clean)
    tax = taxonomy.load_taxonomy()
    rows = []
    for _, r in clean.iterrows():
        acn = str(r["acn"])
        human = {a: sorted(c) for a, c in reader_data.gold_labels(r, tax).items()}
        rows.append({
            "acn": acn,
            "month": r["month"],
            "region": region_of(r["airport"], bool(r["airport_resolved"])),
            "split": split_of(r["month"], cfg),
            "snippet": " ".join(str(r["narrative"]).split())[:snippet_chars],
            "hazard_categories": json.dumps(list(r["hazard_categories"])),
            "human_codes": json.dumps(human),
            "predicted_labels": json.dumps({a: sorted(v) for a, v in predicted.get(acn, {}).items()}),
        })
    return pd.DataFrame(rows)


def build_embeddings(texts: list[str], encode: Encoder, model_name: str, out_dir: Path, shard_size: int = 2000,
                     log: Callable[[str], None] = print) -> np.ndarray:
    """Embed `texts` in shards saved to out_dir/shards, skipping shards that already exist (resumable).

    Refuses to continue if the saved shards came from a different model, so two models are never mixed.
    """
    shard_dir = Path(out_dir) / "shards"
    shard_dir.mkdir(parents=True, exist_ok=True)
    marker = shard_dir / "model.txt"
    if marker.exists() and marker.read_text(encoding="utf-8").strip() != model_name:
        raise ValueError(f"{shard_dir} holds shards from {marker.read_text(encoding='utf-8').strip()!r}, "
                         f"not {model_name!r}; delete the folder to start over")
    marker.write_text(model_name, encoding="utf-8")

    parts = []
    n_shards = (len(texts) + shard_size - 1) // shard_size
    for i in range(n_shards):
        chunk = texts[i * shard_size:(i + 1) * shard_size]
        path = shard_dir / f"emb_{i:04d}.npy"
        if path.exists():
            arr = np.load(path)
            if arr.shape[0] == len(chunk):
                parts.append(arr)
                continue
        arr = np.asarray(encode(chunk), dtype=np.float32)
        if arr.shape[0] != len(chunk):
            raise ValueError(f"encoder returned {arr.shape[0]} rows for {len(chunk)} texts")
        np.save(path, arr)
        parts.append(arr)
        log(f"shard {i + 1}/{n_shards} done ({min((i + 1) * shard_size, len(texts)):,} of {len(texts):,} reports)")
    return np.concatenate(parts) if parts else np.zeros((0, 0), dtype=np.float32)


def save_index(out_dir: Path, embeddings: np.ndarray, meta: pd.DataFrame, model_name: str) -> None:
    if len(meta) != embeddings.shape[0]:
        raise ValueError(f"{len(meta)} metadata rows but {embeddings.shape[0]} embeddings")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "embeddings.npy", embeddings.astype(np.float32))
    meta.to_csv(out_dir / "meta.csv", index=False)
    (out_dir / "index_info.json").write_text(
        json.dumps({"embedding_model": model_name, "n_reports": int(len(meta)), "dim": int(embeddings.shape[1])}, indent=2),
        encoding="utf-8")


def load_index(index_dir: Path) -> tuple[np.ndarray, pd.DataFrame, dict]:
    index_dir = Path(index_dir)
    emb = np.load(index_dir / "embeddings.npy")
    meta = pd.read_csv(index_dir / "meta.csv", dtype=str, keep_default_na=False)
    info = json.loads((index_dir / "index_info.json").read_text(encoding="utf-8"))
    if emb.shape[0] != len(meta):
        raise ValueError(f"index is inconsistent: {emb.shape[0]} embeddings vs {len(meta)} metadata rows")
    return emb, meta, info


class SentenceTransformerEncoder:
    """Free local embedding model (no API, no account). The weights download once from Hugging Face."""

    def __init__(self, model_name: str, batch_size: int = 64):
        from sentence_transformers import SentenceTransformer  # imported here so tests need not load torch
        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name, device="cpu")

    def __call__(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=False)
