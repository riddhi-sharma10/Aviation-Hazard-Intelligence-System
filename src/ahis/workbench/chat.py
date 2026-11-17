"""The chat: the project's grounded assistant behind a conversational front, with follow-ups and checked citations.

The answer itself is the assistant of Phase 5 (`ahis.assistant.compose.answer`): a rule-based router, retrieval, graph evidence and
forecast evidence, with fixed answer templates. Nothing is generated, so it cannot invent a report ID or a claim, and it still
refuses when it has no evidence (D-29 to D-34). What this module adds is the conversation:
  * **follow-ups** ("only the Southern region", "what about March 2025", "show more reports") are rewritten into a full question
    from the last one, with the rewrite shown to the user, so nothing is guessed silently;
  * every citation is **checked against the analysts' codes** (the Phase 5 checker) and returned with its status;
  * answers come back as structured **evidence cards** (reports, graph path, forecast row), not just text.
No LLM is involved (D-15, D-42).
"""

from __future__ import annotations

import re
from typing import Callable

from ..assistant import router, verify
from ..assistant.compose import answer as compose_answer
from ..assistant.types import Answer, Evidence
from ..assistant.forecast_evidence import MODEL_LABELS

MONTHS_LONG = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
SUGGESTIONS = [
    "Show me reports about fatigue in the Southern region",
    "How is fatigue associated with workload?",
    "Forecast elevated procedural deviation reports in Eastern in 2025-03",
    "Find reports about runway incursions in the Western-Pacific region",
    "How are staffing and communication breakdown associated?",
]
_MORE = re.compile(r"\b(more|another|others?|additional)\b")
_EVIDENCE = re.compile(r"\b(evidence|cited|sources?|citations?|proof|why)\b")      # applied to the router-normalised text (plural s removed)
_NEXT = re.compile(r"\bnext month\b")
_PREV = re.compile(r"\b(previous|last|prior) month\b")


def _shift(month: str, by: int) -> str:
    y, m = int(month[:4]), int(month[5:7])
    n = y * 12 + (m - 1) + by
    return f"{n // 12:04d}-{n % 12 + 1:02d}"


def _cat_phrase(category: str) -> str:
    return category.replace("_", " ")


def _label_phrase(node_id: str) -> str:
    return node_id.split(":", 1)[1] if ":" in node_id else node_id


class CheckedCorpus(verify.Corpus):
    """The citation checker's corpus, read from the report store one ACN at a time instead of loading all 51k reports."""

    def __init__(self, store):
        super().__init__({}, {}, {}, {})
        self.store = store
        self._memo: dict[str, dict | None] = {}

    def _rec(self, acn) -> dict | None:
        a = str(acn).strip()
        if a not in self._memo:
            r = self.store.get(a)
            self._memo[a] = r
        return self._memo[a]

    def __contains__(self, acn) -> bool:
        return self._rec(acn) is not None

    def __len__(self) -> int:
        return self.store.count()

    def codes(self, acn, axis: str):
        r = self._rec(acn)
        if r is None:
            return None
        if axis == verify.HAZARD_AXIS:
            return set(r["hazard_categories"])
        return set(r["human_codes"].get(axis, []))

    def month(self, acn):
        r = self._rec(acn)
        return r["month"] if r else None

    def narrative(self, acn):
        r = self._rec(acn)
        return r["narrative"] if r else None


class Chat:
    """One engine for all sessions; the per-session state is the small `context` dict that `ask` takes and returns."""

    def __init__(self, search: Callable, enough_evidence: Callable, link: Callable, lookup: Callable, explain_none: Callable, store=None,
                 table=None):
        self._p = dict(search=search, enough_evidence=enough_evidence, link=link, lookup=lookup, explain_none=explain_none)
        self.store, self.table = store, table
        self.corpus = CheckedCorpus(store) if store is not None else None

    # ---- follow-ups --------------------------------------------------------------------------------------------------
    def rewrite(self, message: str, ctx: dict | None) -> tuple[str, str | None]:
        """(question to answer, note about the rewrite or None). A message that already stands alone is returned unchanged."""
        msg = message.strip()
        if not ctx or not ctx.get("kind"):
            return msg, None
        low = router.normalize(msg)
        rt = router.route(msg)
        stands_alone = rt.kind != "refuse" or rt.reason in ("ranking_request", "dropped_region", "month_out_of_range", "future_month", "series_not_viable",
                                                           "no_path", "unknown_label")
        kind = ctx["kind"]
        if kind == "forecast" and ctx.get("category"):
            region, category, month = ctx.get("region", ""), ctx.get("category", ""), ctx.get("month", "")
            regs, cat, mon = router.find_regions(msg), router.find_category(msg), router.find_month(msg)
            changed = False
            if len(regs) == 1:
                region, changed = regs[0], True
            if cat:
                category, changed = cat, True
            if mon:
                month, changed = mon, True
            elif _NEXT.search(msg.lower()) and month:
                month, changed = _shift(month, 1), True
            elif _PREV.search(msg.lower()) and month:
                month, changed = _shift(month, -1), True
            if changed and not (rt.kind == "forecast" and rt.region and rt.category and rt.month):
                q = f"Forecast elevated {_cat_phrase(category)} reports in {region} in {month}"
                return q, f"Read as: \"{q}\""
        if kind == "report":
            label, region = ctx.get("label", ""), ctx.get("region", "")
            labs, regs = router.find_labels(msg), router.find_regions(msg)
            if (labs or len(regs) == 1) and rt.kind != "report" and not (rt.kind == "link"):
                if labs:
                    label = router.node_id(*labs[0])
                if len(regs) == 1:
                    region = regs[0]
                q = "Show me reports" + (f" about {_label_phrase(label)}" if label else "") + (f" in the {region} region" if region else "")
                return q, f"Read as: \"{q}\""
            if _MORE.search(low) and not stands_alone:
                q = ctx.get("question") or msg
                return q, "Showing the same search with more reports." if ctx.get("question") else None
        return msg, None

    # ---- the answer ---------------------------------------------------------------------------------------------------
    def ask(self, message: str, ctx: dict | None = None) -> dict:
        message = (message or "").strip()
        if not message:
            raise ValueError("the question is empty")
        question, note = self.rewrite(message, ctx)
        more = bool(ctx and ctx.get("kind") == "report" and _MORE.search(router.normalize(message)) and note and "more" in note.lower())
        if ctx and ctx.get("kind") and _EVIDENCE.search(router.normalize(message)):       # "show the evidence", "which reports are cited", "why"
            return self._evidence_followup(ctx)
        rt = router.route(question)
        ans = compose_answer(question, k=20 if more else 10, **self._p)
        cards = [self._card(ev) for ev in ans.citations]
        checks = self._check(ans)
        new_ctx = self._context(rt, ans, question)
        return {"question": question, "rewrite_note": note, "text": ans.text, "refused": ans.refused, "reason": ans.reason,
                "route": rt.kind, "cards": cards, "checks": checks, "context": new_ctx,
                "suggestions": self._suggest(rt, ans)}

    # ---- pieces -------------------------------------------------------------------------------------------------------
    def _context(self, rt, ans: Answer, question: str) -> dict:
        ctx = {"kind": rt.kind if rt.kind != "refuse" else None, "question": question, "region": rt.region, "category": rt.category,
               "month": rt.month, "label": rt.label, "source": rt.source, "target": rt.target,
               "evidence": [{"kind": e.kind, "acns": e.acns} for e in ans.citations] if not ans.refused else []}
        return ctx

    def _evidence_followup(self, ctx: dict) -> dict:
        if ctx.get("kind") == "forecast":
            text = ("The evidence for a forecast is the stored backtest row shown in the previous answer: the control models (no text signal), the base rate of the "
                    "series and what happened. It cites no reports.")
            return {"question": "evidence for the previous answer", "rewrite_note": None, "text": text, "refused": False, "reason": "", "route": "evidence", "cards": [],
                    "checks": {"summary": None, "items": []}, "context": ctx, "suggestions": SUGGESTIONS[:3]}
        acns = []
        for e in ctx.get("evidence", []):
            acns += e.get("acns", [])
        acns = list(dict.fromkeys(acns))[:12]
        reports = self.store.many(acns, with_text=False) if self.store is not None else []
        cards = [{"type": "report", "acn": r["acn"], "month": r["month"], "region": r["region"], "snippet": r["snippet"],
                  "human_codes": r["human_codes"], "predicted": r["predicted"], "score": None, "claim": f"Report {r['acn']} cited in the previous answer"}
                 for r in reports]
        text = (f"These are the {len(cards)} reports cited in the previous answer, with the analysts' codes beside each." if cards
                else "The previous answer did not cite any reports.")
        return {"question": "evidence for the previous answer", "rewrite_note": None, "text": text, "refused": not cards, "reason": "" if cards else "no_evidence",
                "route": "evidence", "cards": cards, "checks": {"summary": None, "items": []}, "context": ctx, "suggestions": SUGGESTIONS[:3]}

    def _suggest(self, rt, ans: Answer) -> list[str]:
        if ans.refused:
            return SUGGESTIONS[:3]
        if rt.kind == "report":
            out = ["Show more reports"]
            if rt.region:
                out.append("What about the Eastern region?")
            out.append("Which reports are cited?")
            return out
        if rt.kind == "link":
            return ["Show the evidence", f"How is {_label_phrase(rt.target)} associated with {_label_phrase(rt.source)}?"]
        if rt.kind == "forecast":
            return ["What about next month?", "Show the evidence"] if rt.month else []
        return []

    def _check(self, ans: Answer) -> dict:
        if self.corpus is None or ans.refused:
            return {"summary": None, "items": []}
        verdicts = verify.check_answer(ans, self.corpus, self.table, similarity=None, scope="shown")
        s = verify.summarize(verdicts)
        items = [{"unit": v.unit, "kind": v.kind, "claim": v.claim, "status": v.status, "reason": v.reason, "edge": v.edge} for v in verdicts]
        return {"summary": {"n": s["n"], "by_kind": s["by_kind"]}, "items": items,
                "meaning": "'Supported' means the claimed label is in the analysts' own codes for that report; 'not supported' means it is not in the codes, "
                           "not that it is absent from the narrative (the codes and a reading of the text differ on about 30% of claims)."}

    def _card(self, ev: Evidence) -> dict:
        if ev.kind == "report":
            p = ev.payload
            return {"type": "report", "acn": ev.acns[0] if ev.acns else None, "score": round(float(ev.score), 4), "claim": ev.claim,
                    "snippet": p.get("snippet"), "month": p.get("month"), "region": p.get("region"), "human_codes": p.get("human_codes"),
                    "predicted": p.get("predicted_labels"), "axis": p.get("axis"), "label": p.get("label")}
        if ev.kind == "graph_path":
            p = ev.payload
            return {"type": "graph", "claim": ev.claim, "steps": p["steps"], "nodes": p["path_nodes"], "cost": p.get("cost"), "hops": p.get("hops"),
                    "note": p["note"], "acns": ev.acns, "hazard_nodes_gold": p.get("hazard_nodes_gold", [])}
        p = ev.payload
        return {"type": "forecast", "claim": ev.claim, "region": p.get("region"), "category": p.get("category"), "month": p.get("month"),
                "probabilities": p["probabilities"], "actual": p["actual"], "base_rate_series": p["base_rate_series"],
                "base_rate_pooled": p["base_rate_pooled"], "caveat": p["caveat"], "group": p.get("group")}
