"""The runtime: loads every heavy part in the background so the interface opens at once and fills in as each part is ready.

Parts and what they unlock (a part that is missing or fails never stops the others):
  store (report viewer), monitor (watchlist), state (cases, chats), graph (factor graph), forecast (stored forecast rows),
  reader (label new text), index and encoder (similar-report search), chat (needs index, encoder, graph, forecast, store),
  analyzer (needs reader, index, encoder), planner (the candidate table, the slowest part), evidence (model comparison, computed on first use).
`status()` reports each part as loading, ready, missing or error with a plain message, and `need(part)` raises `NotReady` with that
message, which the API turns into a clear 503 instead of a crash.
"""

from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

PARTS = ("store", "monitor", "state", "graph", "forecast", "reader", "index", "encoder", "chat", "analyzer", "planner", "evidence")
HINTS = {
    "store": "python scripts/build_workbench.py --only store", "monitor": "python scripts/build_workbench.py --only series",
    "reader": "python scripts/build_workbench.py --only reader", "graph": "python scripts/build_graph.py",
    "index": "python scripts/build_index.py (or copy the retrieval index from the shared Drive)",
    "forecast": "unzip predictions_phase3_pinned.zip into data/processed/forecast/ (do not regenerate it, D-26)",
    "encoder": "download the MiniLM weights once with the network on: python scripts/ask.py \"test\"",
}
LABELS = {"store": "Report store", "monitor": "Monitor data", "state": "Saved work", "graph": "Factor graph", "forecast": "Forecast rows", "reader": "Reader model",
          "index": "Report search index", "encoder": "Text encoder", "chat": "Assistant", "analyzer": "Report analysis", "planner": "Planner data", "evidence": "Evidence"}


class NotReady(Exception):
    def __init__(self, part: str, message: str):
        super().__init__(message)
        self.part, self.message = part, message


@dataclass
class Paths:
    root: Path
    built: Path
    state: Path
    docs: Path
    graph: Path
    predictions: Path
    expert: Path
    base_rates: Path
    index_dir: Path

    @classmethod
    def default(cls, cfg: dict) -> "Paths":
        from ..config import ROOT, resolve
        return cls(root=ROOT, built=resolve("data/processed/workbench"), state=resolve("data/workbench"), docs=ROOT / "docs",
                   graph=resolve(cfg["assistant"].get("graph_path", "data/processed/graph/ahis_graph.json")),
                   predictions=resolve(cfg["assistant"]["evaluation"]["predictions_path"]), expert=resolve("data/processed/forecast/expert_predictions.csv"),
                   base_rates=resolve(cfg["assistant"]["evaluation"]["base_rates_path"]), index_dir=resolve(cfg["assistant"]["retrieval"]["index_dir"]))


@dataclass
class _Part:
    state: str = "loading"          # loading | ready | missing | error
    message: str = ""
    seconds: float = 0.0


class Runtime:
    def __init__(self, cfg: dict | None = None, paths: Paths | None = None, factories: dict | None = None):
        from ..config import load_config
        self.cfg = cfg or load_config()
        self.paths = paths or Paths.default(self.cfg)
        self._factories = factories or {}              # tests replace any loader by name
        self._parts: dict[str, _Part] = {p: _Part() for p in PARTS}
        self._obj: dict[str, object] = {}
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self.started = time.time()
        self.jobs: dict[str, dict] = {}

    # ---- loading ----------------------------------------------------------------------------------------------------
    def start(self, wait: bool = False) -> "Runtime":
        self._thread = threading.Thread(target=self._load_all, name="workbench-loader", daemon=True)
        self._thread.start()
        if wait:
            self._thread.join()
        return self

    def wait(self, timeout: float | None = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def _set(self, part: str, state: str, message: str = "", seconds: float = 0.0, obj=None) -> None:
        with self._lock:
            self._parts[part] = _Part(state, message, round(seconds, 1))
            if obj is not None:
                self._obj[part] = obj

    def _run(self, part: str, fn, requires: tuple[str, ...] = ()) -> None:
        for r in requires:
            if self._parts[r].state != "ready":
                self._set(part, "missing", f"waiting on {LABELS[r].lower()}: {self._parts[r].message}")
                return
        t0 = time.time()
        try:
            obj = self._factories.get(part, fn)()
            self._set(part, "ready", "", time.time() - t0, obj)
        except FileNotFoundError as e:
            hint = HINTS.get(part)
            self._set(part, "missing", f"{e}" + (f" Fix: {hint}" if hint and hint not in str(e) else ""), time.time() - t0)
        except Exception as e:      # noqa: BLE001 - one part failing must not stop the others
            self._set(part, "error", f"{type(e).__name__}: {e}", time.time() - t0)

    def _load_all(self) -> None:
        os.environ.setdefault("HF_HUB_OFFLINE", "1")      # the weights are cached after the first download; no network call at start-up
        p = self.paths
        self._run("state", lambda: __import__("ahis.workbench.state_store", fromlist=["x"]).StateStore(p.state / "state.db"))
        self._run("store", lambda: __import__("ahis.workbench.store", fromlist=["x"]).ReportStore(p.built / "reports.db"))
        self._run("monitor", self._load_monitor)
        self._run("graph", lambda: __import__("ahis.workbench.graph_service", fromlist=["x"]).GraphService.load(p.graph))
        self._run("forecast", self._load_forecast)
        self._run("reader", lambda: __import__("ahis.workbench.reader_model", fromlist=["x"]).load_reader(p.built / "reader.joblib"))
        self._run("index", self._load_index)
        self._run("encoder", self._load_encoder)
        self._run("chat", self._build_chat, requires=("index", "encoder", "graph", "forecast", "store"))
        self._run("analyzer", self._build_analyzer, requires=("reader", "index", "encoder"))
        self._run("planner", self._load_planner, requires=("store",))
        self._run("evidence", self._load_evidence)               # last: the first run on a machine takes about a minute, then it is cached

    def _load_monitor(self):
        from .monitor import Monitor
        return Monitor.load(self.paths.built / "series_monthly.csv", self.paths.predictions, self.paths.expert, self.cfg["forecasting"]["asrs_filing_lag_months"])

    def _load_forecast(self):
        import pandas as pd
        from ..assistant import forecast_evidence as fe
        if not self.paths.predictions.exists():
            raise FileNotFoundError(f"{self.paths.predictions} not found.")
        return fe.ForecastTable(pd.read_csv(self.paths.predictions), fe.load_base_rates(self.paths.base_rates), {"file": self.paths.predictions.name})

    def _load_index(self):
        from ..assistant.retrieval import ReportIndex
        idx = ReportIndex.load(self.paths.index_dir)
        idx.row_of = {str(a): i for i, a in enumerate(idx.meta["acn"])}
        return idx

    def _load_encoder(self):
        from ..assistant import index as index_mod
        s = self.cfg["assistant"]["retrieval"]
        enc = index_mod.SentenceTransformerEncoder(s["embedding_model"], s["batch_size"])
        enc(["warm up"])                                   # the first call loads the weights; do it now, not on a user's first click
        return enc

    def _build_chat(self):
        from ..assistant import retrieval
        from .chat import Chat
        idx, enc, g, table = self.obj("index"), self.obj("encoder"), self.obj("graph"), self.obj("forecast")
        from ..assistant import graph_evidence

        def search(q, k=None, region=None, label=None, **kw):
            return retrieval.search(q, k=k, region=region, label=label, index=idx, encoder=enc, **kw)
        return Chat(search=search, enough_evidence=retrieval.enough_evidence, link=lambda s, t: graph_evidence.link(s, t, G=g.G, lm=g.lm),
                    lookup=table.lookup, explain_none=table.explain_none, store=self.obj("store"), table=table)

    def _build_analyzer(self):
        from .analyze import Analyzer
        g = self._obj.get("graph")
        return Analyzer(self.obj("reader"), self.obj("index"), self.obj("encoder"), graph=g, store=self._obj.get("store"))

    def _load_evidence(self):
        from . import evidence_service
        if not self.paths.predictions.exists():
            raise FileNotFoundError(f"{self.paths.predictions} not found.")
        return {"forecast": evidence_service.cached_forecast_comparison(self.paths.predictions, self.paths.built / "forecast_comparison.json")}

    def _load_planner(self):
        from ..planner import evaluate as ev
        from .planner_service import PlannerService
        world = ev.load_world(self.cfg)
        g = self._obj.get("graph")
        return PlannerService(world, self.cfg, graph=g.G if g else None, store=self._obj.get("store"))

    # ---- access -----------------------------------------------------------------------------------------------------
    def obj(self, part: str):
        """The loaded part, or NotReady with a plain message saying why not."""
        st = self._parts[part]
        if st.state == "ready":
            return self._obj[part]
        if st.state == "loading":
            raise NotReady(part, f"{LABELS[part]} is still loading; try again in a moment.")
        raise NotReady(part, f"{LABELS[part]} is not available. {st.message}".strip())

    def get(self, part: str):
        """The loaded part or None (for optional parts)."""
        return self._obj.get(part) if self._parts[part].state == "ready" else None

    def status(self) -> dict:
        with self._lock:
            parts = {p: {"label": LABELS[p], "state": s.state, "message": s.message, "seconds": s.seconds} for p, s in self._parts.items()}
        ready = [p for p, s in parts.items() if s["state"] == "ready"]
        loading = [p for p, s in parts.items() if s["state"] == "loading"]
        return {"parts": parts, "ready": len(ready), "total": len(parts), "loading": len(loading), "all_ready": len(ready) == len(parts),
                "uptime_s": round(time.time() - self.started)}
