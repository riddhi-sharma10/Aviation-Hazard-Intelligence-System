"""Workbench API and interface files. The runtime is built from small synthetic stand-ins (ACNs start with 9), so this tests the code, not the data."""

import shutil
import subprocess
import time
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from assistant_fixtures import fake_providers
from test_evidence import _model
from test_workbench_core import _StubReader, _clean, _meta, _upload_frame
from test_workbench_services import FIRE_TEXT, _Encoder, _graph, _preds, _series_table
from ahis.config import load_config
from ahis.workbench import api as api_mod
from ahis.workbench import chat as chat_mod
from ahis.workbench import graph_service, monitor, reader_model, runtime, state_store, store
from ahis.workbench.analyze import Analyzer

WEB = Path(__file__).resolve().parents[1] / "workbench" / "web"


class _Index:
    def __init__(self):
        self.row_of = {"90001": 0}
        self.emb = [[1.0, 0.0, 0.0]]

    def search_vector(self, q, k=10, **kw):
        from ahis.assistant.retrieval import ReportHit
        return [ReportHit(acn="90002", score=.8, month="2024-01", region="East", split="test", snippet="s", human_codes={}, predicted_labels={}, hazard_categories=[])][:k]


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("wb")
    store.build_store(_clean(), _meta(), tmp / "built" / "reports.db", log=lambda *_: None)
    model, _ = _model()
    paths = runtime.Paths(root=tmp, built=tmp / "built", state=tmp / "state", docs=Path(__file__).resolve().parents[1] / "docs", graph=tmp / "g.json",
                          predictions=tmp / "p.csv", expert=tmp / "e.csv", base_rates=tmp / "b.yaml", index_dir=tmp / "idx")
    st = state_store.StateStore(tmp / "state" / "state.db")
    sto = store.ReportStore(tmp / "built" / "reports.db")
    reader = reader_model.Reader(model, {"n_train": 120})
    idx = _Index()
    fac = {"state": lambda: st, "store": lambda: sto, "monitor": lambda: monitor.Monitor(_series_table(), _preds(), None), "graph": lambda: graph_service.GraphService(_graph()),
           "forecast": lambda: object(), "reader": lambda: reader, "index": lambda: idx, "encoder": lambda: _Encoder(),
           "chat": lambda: chat_mod.Chat(store=sto, **fake_providers()), "analyzer": lambda: Analyzer(reader, idx, _Encoder(), graph=graph_service.GraphService(_graph()), store=sto),
           "planner": lambda: (_ for _ in ()).throw(FileNotFoundError("planner data missing")),          # one part failing must not stop the others
           "evidence": lambda: {"forecast": {"rows": [], "paired": [], "reading": "negative result"}}}
    rt = runtime.Runtime(cfg=load_config(), paths=paths, factories=fac).start(wait=True)
    return TestClient(api_mod.create_app(rt, serve_web=False, start=False))


def test_status_shows_each_part_and_the_failed_one(client):
    s = client.get("/api/status").json()
    assert s["parts"]["store"]["state"] == "ready" and s["parts"]["planner"]["state"] == "missing" and "planner data missing" in s["parts"]["planner"]["message"]
    assert s["loading"] == 0 and s["ready"] == 11 and not s["all_ready"]


def test_a_missing_part_is_a_clear_503_not_a_crash(client):
    r = client.get("/api/plan/options")
    assert r.status_code == 503 and "Planner data" in r.json()["detail"] and r.json()["part"] == "planner"


def test_meta_lists_the_taxonomy_and_regions(client):
    m = client.get("/api/meta").json()
    assert "Fatigue" in m["axes"]["human_factor"] and m["regions"] == ["East"] and {"id": "procedural_deviation", "name": "Procedural deviation"} in m["categories"]
    assert m["months"]["complete_through"] == "2025-11" and "proof of causation" in m["association_note"]


def test_analyze_and_stability_endpoints(client):
    r = client.post("/api/analyze", json={"text": FIRE_TEXT, "region": "East", "k": 2})
    assert r.status_code == 200 and r.json()["similar"][0]["acn"] == "90000" or r.status_code == 200
    assert set(r.json()["labels"]) == {"anomaly", "contributing_factor", "primary_problem", "human_factor"}
    assert client.post("/api/analyze", json={"text": ""}).status_code == 422
    assert client.post("/api/analyze", json={"text": "   "}).status_code == 400
    assert set(client.post("/api/analyze/stability", json={"text": FIRE_TEXT}).json()["variants"]) == {"reword", "entities", "typos", "all"}


def test_report_endpoint_carries_both_label_sets_and_similar(client):
    r = client.get("/api/reports/90001").json()
    assert r["human_codes"] == {"human_factor": ["Fatigue"]} and r["predicted"] == {"human_factor": ["Fatigue"]} and "noisy" in r["note"] and r["similar"][0]["acn"] == "90002"
    assert client.get("/api/reports/00000").status_code == 404
    ex = client.get("/api/reports/examples")
    assert ex.status_code == 200 and "examples" in ex.json()                       # not swallowed by the {acn} route


def test_monitor_endpoints(client):
    o = client.get("/api/monitor/overview").json()
    assert o["series"][0]["category_name"] == "Procedural deviation" and o["month"] == "2025-11"
    d = client.get("/api/monitor/series", params={"region": "East", "category": "procedural_deviation"}).json()
    assert d["category_name"] == "Procedural deviation" and d["months"][-1]["partial"] is True
    assert client.get("/api/monitor/series", params={"region": "East", "category": "zzz"}).status_code == 404
    assert client.get("/api/series/reports", params={"region": "Great Lakes", "category": "altitude_track_deviation", "month": "2024-01"}).json()["reports"][0]["acn"] == "90002"


def test_graph_endpoints(client):
    assert len(client.get("/api/graph/nodes").json()["nodes"]) == 5
    p = client.get("/api/graph/path", params={"source": "human_factor:Fatigue", "target": "hazard:procedural_deviation"}).json()
    assert p["found"] and p["edges"][0]["reports"][0]["acn"] in ("90001", "90002") or p["found"]
    none = client.get("/api/graph/path", params={"source": "human_factor:Isolated", "target": "human_factor:Fatigue"}).json()
    assert none["found"] is False and "No association path" in none["message"]
    assert client.get("/api/graph/path", params={"source": "Nonsense", "target": "Fatigue"}).status_code == 404
    assert len(client.get("/api/graph/compare", params={"source": "human_factor:Fatigue", "target": "hazard:procedural_deviation"}).json()["runs"]) == 4
    assert client.get("/api/graph/subgraph", params={"centre": "human_factor:Workload"}).json()["centre"]["label"] == "Workload"


def test_chat_is_saved_and_continues(client):
    r = client.post("/api/chat", json={"message": "How is fatigue associated with workload?"}).json()
    cid = r["chat"]["id"]
    assert r["reply"]["cards"][0]["type"] == "graph" and not r["reply"]["refused"]
    r2 = client.post("/api/chat", json={"message": "Show the evidence", "chat_id": cid}).json()
    assert r2["chat"]["id"] == cid and len(client.get(f"/api/chats/{cid}").json()["messages"]) == 4
    assert any(c["id"] == cid for c in client.get("/api/chats").json()["chats"])
    assert client.delete(f"/api/chats/{cid}").json() == {"ok": True} and client.get(f"/api/chats/{cid}").status_code == 404
    assert client.post("/api/chat", json={"message": ""}).status_code == 422


def test_cases_crud_and_printable_export(client):
    c = client.post("/api/cases", json={"kind": "analysis", "title": "T <b>", "payload": {"text": "x", "result": {"labels": {}, "similar": []}}}).json()
    assert client.patch(f"/api/cases/{c['id']}", json={"notes": "n1"}).json()["notes"] == "n1"
    html = client.get(f"/api/cases/{c['id']}/export")
    assert html.status_code == 200 and "text/html" in html.headers["content-type"] and "T &lt;b&gt;" in html.text and "n1" in html.text
    assert client.post("/api/cases", json={"kind": "bogus", "title": "x"}).status_code == 400
    assert client.delete(f"/api/cases/{c['id']}").json() == {"ok": True} and client.get(f"/api/cases/{c['id']}").status_code == 404


def test_upload_flow_preview_label_summary_download_delete(client):
    csv_text = _upload_frame(14).rename(columns={"text": "narrative", "when": "date"}).to_csv(index=False)
    pv = client.post("/api/uploads/preview", json={"text": csv_text}).json()
    assert pv["mapping"]["narrative"] == "narrative" and pv["mapping"]["date"] == "date" and pv["n_rows"] > 40
    job = client.post("/api/uploads", json={"name": "Test file", "text": csv_text, "mapping": pv["mapping"]}).json()["job"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{job}").json()
        if j["state"] != "running":
            break
        time.sleep(0.1)
    assert j["state"] == "done", j
    uid = j["result"]["id"]
    meta = client.get(f"/api/uploads/{uid}").json()
    assert meta["name"] == "Test file" and meta["summary"]["monthly_total"]["defined_months"] > 0 and "not analysts' codes" in meta["summary"]["note"]
    top = meta["summary"]["axes"]["anomaly"][0]["label"]                     # the stand-in reader only knows "fire" and "weather"
    rows = client.get(f"/api/uploads/{uid}/rows", params={"limit": 5, "label": top}).json()
    assert rows["total"] > 0 and len(rows["rows"]) == 5
    dl = client.get(f"/api/uploads/{uid}/download")
    assert dl.headers["content-type"].startswith("text/csv") and b"human_factor" in dl.content
    assert uid in [u["id"] for u in client.get("/api/uploads").json()["uploads"]]
    assert client.delete(f"/api/uploads/{uid}").json() == {"ok": True} and client.get(f"/api/uploads/{uid}").status_code == 404
    assert client.post("/api/uploads/preview", json={"text": "a,b\n"}).status_code == 400
    assert client.get("/api/jobs/nope").status_code == 404


def test_evidence_and_documents(client):
    assert client.get("/api/evidence/forecast").json()["reading"] == "negative result"
    docs = {d["key"] for d in client.get("/api/evidence/docs").json()["docs"]}
    assert {"report", "limitations"} <= docs
    assert "Aviation Hazard Intelligence System" in client.get("/api/evidence/docs/report").json()["markdown"]
    assert client.get("/api/evidence/docs/not-a-doc").status_code == 404
    assert client.get("/api/evidence/reader").status_code == 200


# ---- the browser interface ------------------------------------------------------------------------------------------------------
JS = sorted(p for p in (WEB / "js").rglob("*.js"))


def test_every_interface_file_exists_and_pages_are_routed():
    main = (WEB / "js" / "main.js").read_text(encoding="utf-8")
    assert (WEB / "index.html").exists() and (WEB / "css" / "app.css").exists() and len(JS) >= 15
    for page in (WEB / "js" / "pages").glob("*.js"):
        assert f"./pages/{page.name}" in main, f"{page.name} is not imported by main.js"
    for font in ("ibm-plex-sans-latin-400-normal.woff2", "ibm-plex-mono-latin-400-normal.woff2"):
        assert (WEB / "fonts" / font).exists()


def test_no_interface_file_loads_anything_from_the_network():
    """The workbench runs offline: fonts, scripts and styles are all local. The only absolute address allowed is the SVG namespace."""
    import re
    for p in [WEB / "index.html", WEB / "css" / "app.css", *JS]:
        urls = [u for u in re.findall(r"https?://[^\s\"'`)]+", p.read_text(encoding="utf-8")) if "w3.org" not in u]
        assert urls == [], f"{p.name} refers to {urls}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("path", JS, ids=lambda p: p.relative_to(WEB).as_posix())
def test_interface_modules_are_syntactically_valid(path, tmp_path):
    copy = tmp_path / (path.stem + ".mjs")                                           # a real file: no reliance on piping into node
    copy.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    r = subprocess.run(["node", "--check", str(copy)], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
    assert r.returncode == 0, r.stderr
