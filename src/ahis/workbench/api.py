"""The workbench API: a thin layer over the services. Every route returns plain JSON; errors are one clear sentence.

Run it with `python scripts/run_workbench.py`. The browser interface in `workbench/web/` is served from the same process, so a client
needs one command and one address. Nothing here calls an LLM or the network.
"""

from __future__ import annotations

import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..asrs import taxonomy
from . import ASSOCIATION, evidence_service, export, uploads
from .chat import SUGGESTIONS
from .reader_model import AXES
from .runtime import LABELS, NotReady, Runtime

WEB_DIR = Path(__file__).resolve().parents[3] / "workbench" / "web"
CATEGORY_NAMES = {"procedural_deviation": "Procedural deviation", "altitude_track_deviation": "Altitude or track deviation",
                  "runway_ground_safety": "Runway and ground safety", "airspace_atc_conflict": "Airspace or ATC conflict",
                  "equipment_problem": "Equipment problem"}


# ---- request bodies --------------------------------------------------------------------------------------------------------
class AnalyzeIn(BaseModel):
    text: str = Field(min_length=1, max_length=60_000)
    region: str | None = None
    k: int = Field(8, ge=1, le=25)


class StabilityIn(BaseModel):
    text: str = Field(min_length=1, max_length=60_000)
    seed: int = 0


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2_000)
    chat_id: str | None = None


class PlanIn(BaseModel):
    month: str = Field(pattern=r"^\d{4}-\d{2}$")
    limits: dict = {}
    solver: str = "optimized"
    use_graph: bool = False


class PreviewIn(BaseModel):
    text: str = Field(min_length=1)


class UploadIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    text: str = Field(min_length=1)
    mapping: dict


class CaseIn(BaseModel):
    kind: str
    title: str = ""
    payload: dict = {}
    notes: str = ""


class CasePatch(BaseModel):
    title: str | None = None
    notes: str | None = None


def create_app(rt: Runtime | None = None, serve_web: bool = True, start: bool = True) -> FastAPI:
    rt = rt or Runtime()
    if start and rt._thread is None:
        rt.start()
    app = FastAPI(title="AHIS Workbench", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.rt = rt

    @app.exception_handler(NotReady)
    async def _not_ready(_: Request, exc: NotReady):
        return JSONResponse({"detail": exc.message, "part": exc.part}, status_code=503)

    @app.exception_handler(ValueError)
    async def _bad(_: Request, exc: ValueError):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(KeyError)
    async def _missing(_: Request, exc: KeyError):
        return JSONResponse({"detail": f"not found: {exc.args[0] if exc.args else ''}"}, status_code=404)

    # ---- status and meta ----------------------------------------------------------------------------------------------
    @app.get("/api/status")
    def status():
        return rt.status() | {"names": LABELS}

    @app.get("/api/meta")
    def meta():
        tax = taxonomy.load_taxonomy()
        mon = rt.get("monitor")
        regions = sorted({r for r, _, v in mon.series_keys()}) if mon else []
        cats = sorted({c for _, c, _ in mon.series_keys()}) if mon else []
        store = rt.get("store")
        dr = rt.cfg["data"]["date_range"]                       # the project's analysis period; the store holds a few reports outside it
        rng = (dr["start"], dr["end"])
        return {"axes": {ax: taxonomy.axis_labels(ax, tax) for ax in AXES}, "regions": regions,
                "categories": [{"id": c, "name": CATEGORY_NAMES.get(c, c.replace("_", " ").title())} for c in cats],
                "months": {"first": rng[0], "last": rng[1], "complete_through": mon.complete_through if mon else None},
                "n_reports": store.count() if store else None, "suggestions": SUGGESTIONS,
                "reader": (rt.get("reader").info if rt.get("reader") else None), "association_note": ASSOCIATION}

    # ---- analyse ------------------------------------------------------------------------------------------------------
    @app.post("/api/analyze")
    def analyze(body: AnalyzeIn):
        return rt.obj("analyzer").analyze(body.text, region=body.region, k=body.k)

    @app.post("/api/analyze/stability")
    def stability(body: StabilityIn):
        return rt.obj("analyzer").stability(body.text, seed=body.seed)

    # ---- reports and search -------------------------------------------------------------------------------------------
    @app.get("/api/reports/examples")
    def report_examples(n: int = Query(12, ge=1, le=30)):
        rows = [r for r in rt.obj("store").sample(80, since="2025-01", seed=int(time.time()) % 997) if 500 <= len(r["narrative"]) <= 1800][:n]
        return {"examples": [{"acn": r["id"], "month": r["date"], "narrative": r["narrative"]} for r in rows]}

    @app.get("/api/reports/{acn}")
    def report(acn: str, similar: int = Query(6, ge=0, le=20)):
        r = rt.obj("store").get(acn)
        if r is None:
            raise KeyError(acn)
        idx = rt.get("index")
        if similar and idx is not None and acn in idx.row_of:
            q = idx.emb[idx.row_of[acn]]
            hits = idx.search_vector(q, k=similar + 1)
            r["similar"] = [{"acn": h.acn, "score": round(float(h.score), 4), "month": h.month, "region": h.region, "snippet": h.snippet,
                             "human_codes": h.human_codes} for h in hits if h.acn != acn][:similar]
        r["note"] = ("Analysts' codes are ASRS's own; reader labels are out-of-fold (the reader never saw this report in training). "
                     "The two differ often: the codes are noisy and the reader is imperfect.")
        return r

    @app.get("/api/search")
    def search(q: str = Query(min_length=2, max_length=1000), region: str | None = None, label: str | None = None, hazard: str | None = None,
               start: str | None = None, end: str | None = None, k: int = Query(10, ge=1, le=30), label_source: str = "human"):
        if label_source not in ("human", "predicted", "either"):
            raise ValueError("label_source must be human, predicted or either")
        an = rt.obj("analyzer")
        months = (start, end) if (start or end) else None
        hits = an.similar(q, k=k, region=region, months=months, label=label, label_source=label_source, hazard=hazard)
        return {"query": q, "hits": hits, "note": "Similarity is between the query and the first ~256 tokens of each narrative. It cannot read negation."}

    @app.get("/api/series/reports")
    def series_reports(region: str, category: str, month: str, limit: int = Query(30, ge=1, le=100)):
        return {"reports": rt.obj("store").in_series(region, category, month, limit)}

    # ---- monitor ------------------------------------------------------------------------------------------------------
    @app.get("/api/monitor/overview")
    def monitor_overview(month: str | None = None):
        out = rt.obj("monitor").overview(month)
        for s in out["series"]:
            s["category_name"] = CATEGORY_NAMES.get(s["category"], s["category"])
        return out

    @app.get("/api/monitor/series")
    def monitor_series(region: str, category: str):
        d = rt.obj("monitor").detail(region, category)
        d["category_name"] = CATEGORY_NAMES.get(category, category)
        return d

    # ---- graph --------------------------------------------------------------------------------------------------------
    @app.get("/api/graph/nodes")
    def graph_nodes():
        return {"nodes": rt.obj("graph").nodes(), "note": ASSOCIATION}

    @app.get("/api/graph/neighbours")
    def graph_neighbours(node: str, direction: str = "out", limit: int = Query(12, ge=1, le=40)):
        return rt.obj("graph").neighbours(node, direction, limit)

    @app.get("/api/graph/subgraph")
    def graph_subgraph(centre: str, limit: int = Query(10, ge=1, le=25)):
        return rt.obj("graph").subgraph(centre, limit=limit)

    @app.get("/api/graph/path")
    def graph_path(source: str, target: str):
        g = rt.obj("graph")
        res = g.path(source, target)
        if res is None:
            return {"found": False, "source": g.node(g.resolve(source)), "target": g.node(g.resolve(target)),
                    "message": "No association path: these labels do not co-occur on enough reports (at least 20, and more often than chance) to link up.", "note": ASSOCIATION}
        store = rt.get("store")
        if store is not None:
            for e in res["edges"]:
                e["reports"] = [{k: r[k] for k in ("acn", "month", "region", "snippet")} for r in store.many(e["acns"][:4])]
        return res

    @app.get("/api/graph/compare")
    def graph_compare(source: str, target: str):
        return rt.obj("graph").compare(source, target)

    # ---- chat ---------------------------------------------------------------------------------------------------------
    @app.post("/api/chat")
    def chat(body: ChatIn):
        state, engine = rt.obj("state"), rt.obj("chat")
        c = state.get_chat(body.chat_id) if body.chat_id else state.create_chat()
        t0 = time.time()
        reply = engine.ask(body.message, c.get("context") or None)
        ctx = reply["context"]
        msgs = [{"role": "user", "text": body.message, "at": time.strftime("%H:%M")},
                {"role": "assistant", "text": reply["text"], "refused": reply["refused"], "reason": reply["reason"], "route": reply["route"], "cards": reply["cards"],
                 "checks": reply["checks"], "rewrite_note": reply["rewrite_note"], "suggestions": reply["suggestions"], "at": time.strftime("%H:%M")}]
        c = state.append_chat(c["id"], msgs, ctx, title=body.message[:60])
        return {"chat": {"id": c["id"], "title": c["title"]}, "reply": msgs[1], "seconds": round(time.time() - t0, 2)}

    @app.get("/api/chats")
    def chats():
        return {"chats": rt.obj("state").list_chats(), "suggestions": SUGGESTIONS}

    @app.get("/api/chats/{cid}")
    def chat_get(cid: str):
        return rt.obj("state").get_chat(cid)

    @app.delete("/api/chats/{cid}")
    def chat_delete(cid: str):
        rt.obj("state").delete_chat(cid)
        return {"ok": True}

    # ---- planner ------------------------------------------------------------------------------------------------------
    @app.get("/api/plan/options")
    def plan_options():
        p = rt.obj("planner")
        return {"defaults": p.defaults(), "months": p.months(), "solvers": [{"id": k, "name": v} for k, v in __import__("ahis.workbench.planner_service", fromlist=["x"]).SOLVER_NAMES.items()]}

    @app.post("/api/plan")
    def plan(body: PlanIn):
        out = rt.obj("planner").plan(body.month, body.limits, body.solver, body.use_graph)
        for it in out["plan"] + out["candidates"]:
            it["category_name"] = CATEGORY_NAMES.get(it["category"], it["category"])
        return out

    # ---- uploads ------------------------------------------------------------------------------------------------------
    def _ustore() -> uploads.UploadStore:
        return uploads.UploadStore(rt.paths.state / "uploads")

    @app.get("/api/uploads/sample.csv")
    def upload_sample(n: int = Query(60, ge=10, le=200)):
        import csv as _csv
        import io as _io
        rows = rt.obj("store").sample(n)
        buf = _io.StringIO()
        w = _csv.DictWriter(buf, fieldnames=["id", "date", "narrative"])
        w.writeheader()
        w.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv", headers={"Content-Disposition": 'attachment; filename="ahis_sample_reports.csv"'})

    @app.post("/api/uploads/preview")
    def upload_preview(body: PreviewIn):
        df = uploads.read_table(body.text)
        return {"columns": list(df.columns), "n_rows": int(len(df)), "mapping": uploads.suggest_mapping(df),
                "sample": df.head(5).astype(str).apply(lambda s: s.str.slice(0, 160)).to_dict("records"), "limits": {"max_rows": uploads.MAX_ROWS, "min_words": uploads.MIN_WORDS}}

    @app.post("/api/uploads")
    def upload_create(body: UploadIn):
        reader = rt.obj("reader")
        df = uploads.read_table(body.text)
        jid = uuid.uuid4().hex[:10]
        rt.jobs[jid] = {"state": "running", "done": 0, "total": len(df), "result": None, "error": None}

        def work():
            job = rt.jobs[jid]
            try:
                def prog(a, b):
                    job["done"], job["total"] = a, b
                frame, skipped = uploads.label_frame(df, body.mapping, reader, progress=prog)
                summary = uploads.summarize(frame, skipped)
                uid = _ustore().create(body.name, frame, summary, body.mapping)
                job.update(state="done", result={"id": uid})
            except Exception as e:      # noqa: BLE001 - reported to the user through the job
                job.update(state="error", error=str(e))
        threading.Thread(target=work, daemon=True).start()
        return {"job": jid}

    @app.get("/api/jobs/{jid}")
    def job(jid: str):
        if jid not in rt.jobs:
            raise KeyError(jid)
        return rt.jobs[jid]

    @app.get("/api/uploads")
    def upload_list():
        return {"uploads": _ustore().list()}

    @app.get("/api/uploads/{uid}")
    def upload_get(uid: str):
        return _ustore().meta(uid)

    @app.get("/api/uploads/{uid}/rows")
    def upload_rows(uid: str, offset: int = Query(0, ge=0), limit: int = Query(25, ge=1, le=100), label: str | None = None, q: str | None = None):
        return _ustore().rows(uid, offset, limit, label, q)

    @app.get("/api/uploads/{uid}/download")
    def upload_download(uid: str):
        data = _ustore().csv_bytes(uid)
        return Response(data, media_type="text/csv", headers={"Content-Disposition": f'attachment; filename="ahis_labelled_{uid}.csv"'})

    @app.delete("/api/uploads/{uid}")
    def upload_delete(uid: str):
        _ustore().delete(uid)
        return {"ok": True}

    # ---- cases --------------------------------------------------------------------------------------------------------
    @app.get("/api/cases")
    def cases(kind: str | None = None):
        return {"cases": rt.obj("state").list_cases(kind)}

    @app.post("/api/cases")
    def case_create(body: CaseIn):
        return rt.obj("state").create_case(body.kind, body.title, body.payload, body.notes)

    @app.get("/api/cases/{cid}")
    def case_get(cid: str):
        return rt.obj("state").get_case(cid)

    @app.patch("/api/cases/{cid}")
    def case_patch(cid: str, body: CasePatch):
        return rt.obj("state").update_case(cid, body.title, body.notes)

    @app.delete("/api/cases/{cid}")
    def case_delete(cid: str):
        rt.obj("state").delete_case(cid)
        return {"ok": True}

    @app.get("/api/cases/{cid}/export", response_class=HTMLResponse)
    def case_export(cid: str):
        return HTMLResponse(export.render_case(rt.obj("state").get_case(cid)))

    # ---- evidence -----------------------------------------------------------------------------------------------------
    @app.get("/api/evidence/forecast")
    def ev_forecast():
        return rt.obj("evidence")["forecast"]

    @app.get("/api/evidence/reader")
    def ev_reader():
        return evidence_service.reader_table(rt.paths.docs)

    @app.get("/api/evidence/docs")
    def ev_docs():
        return {"docs": evidence_service.list_docs()}

    @app.get("/api/evidence/docs/{key}")
    def ev_doc(key: str):
        return evidence_service.read_doc(rt.paths.docs, key)

    # ---- the web interface ----------------------------------------------------------------------------------------------
    if serve_web and WEB_DIR.exists():
        app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")
    return app
