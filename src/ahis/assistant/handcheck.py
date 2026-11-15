"""Phase F: the blind hand-check of citations (D-31). Measures how far the automatic citation checker can be trusted.

The checker (verify.py) judges a citation against the analysts' codes. A person reading the NARRATIVE may disagree: the codes are noisy, and
similarity search cannot read negation. This module draws a sample of the citations the assistant gave on the DEV questions, writes a
sheet that shows only the narrative and the claim (never the automatic verdict, the human codes or the classifier's labels), and, once the
reader has filled in the verdicts, scores the agreement.

Items: `report` and `graph_edge` citations drawn from the dev run, plus a few `control` citations. Under the human-codes-only label filter
(D-33) every report citation carries the label in the codes, so a sample of real citations contains no automatic "not supported" report and
could not show whether the checker finds a real miss. A control is a report retrieved with the old "either" filter whose human codes do NOT
carry the label (the classifier vouched for it); it is marked as a control and is never part of any citation precision.

Reader verdicts: y = the narrative shows or states the label, n = it does not, u = cannot tell. Forecast rows are not read: they are checked
mechanically, comparing the numbers in the answer TEXT with the pinned predictions file.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np

from . import verify as ver

LETTERS = {"y": ver.SUPPORTED, "n": ver.NOT_SUPPORTED, "u": ver.CANNOT_TELL}
AXIS_WORDS = {"anomaly": "an anomaly (what happened)", "contributing_factor": "a contributing factor", "human_factor": "a human factor",
              "primary_problem": "the primary problem", "hazard": "a hazard category"}


@dataclass
class Item:
    item_id: str
    kind: str                         # "report" | "graph_edge" | "control"
    question_id: str | None
    acn: str
    claims: list[dict]                # [{"axis", "label"}]: one for a report or control, two for a graph edge
    auto: list[str]                   # the automatic status of each claim (kept in the key, never shown to the reader)
    edge: int | None = None


# ---- drawing the sample ------------------------------------------------------------------------------------------------------

def _candidates(results: list[dict]):
    reports, edges = {}, {}
    for r in results:
        for v in r["verdicts"]:
            if v["kind"] == "report" and v["signals"].get("label"):
                reports.setdefault((v["unit"], v["signals"]["axis"], v["signals"]["label"]),
                                   (r["id"], v["unit"], [{"axis": v["signals"]["axis"], "label": v["signals"]["label"]}], [v["status"]]))
            elif v["kind"] == "graph_edge":
                ends = v["signals"]["ends"]
                key = (v["unit"], tuple((e["axis"], e["label"]) for e in ends))
                edges.setdefault(key, (r["id"], v["unit"], [{"axis": e["axis"], "label": e["label"]} for e in ends],
                                       [e["status"] for e in ends], v["edge"]))
    return list(reports.values()), list(edges.values())


def _spread(groups: dict[str, list], n: int, rng: random.Random) -> list:
    """Take n items one question at a time in turn, so no single question dominates the sample."""
    for g in groups.values():
        rng.shuffle(g)
    order = list(groups)
    rng.shuffle(order)
    out = []
    while len(out) < n and any(groups.values()):
        for q in order:
            if groups[q] and len(out) < n:
                out.append(groups[q].pop())
    return out


def build_sample(results: list[dict], seed: int, n_reports: int = 14, n_graph: int = 10, controls: list[dict] | None = None,
                 n_controls: int = 6) -> list[Item]:
    """Draw the sample. The items are shuffled before they are numbered, so the id order does not reveal the kind or the automatic status."""
    rng = random.Random(seed)
    reports, edges = _candidates(results)
    if n_reports and not reports:
        raise ValueError("the results hold no report citation with a label claim: re-run `py scripts/eval_assistant.py --split dev` "
                         "(the results file may predate verify.py recording the claim)")
    if n_graph and not edges:
        raise ValueError("the results hold no graph-edge citation: re-run `py scripts/eval_assistant.py --split dev`")
    by_q: dict[str, list] = {}
    for c in reports:
        by_q.setdefault(c[0], []).append(c)
    picked = _spread(by_q, n_reports, rng)
    # graph edges: every edge with an end the checker rejected first (they are the informative ones), then the rest, seeded
    rng.shuffle(edges)
    edges.sort(key=lambda c: all(s == ver.SUPPORTED for s in c[3]))
    picked_edges = edges[:n_graph]
    items = [Item("", "report", q, acn, claims, auto) for q, acn, claims, auto in picked]
    items += [Item("", "graph_edge", q, acn, claims, auto, edge) for q, acn, claims, auto, edge in picked_edges]
    ctl = list(controls or [])
    rng.shuffle(ctl)
    for c in ctl[:n_controls]:
        items.append(Item("", "control", c["question_id"], c["acn"], [{"axis": c["axis"], "label": c["label"]}], [ver.NOT_SUPPORTED]))
    rng.shuffle(items)
    for i, it in enumerate(items, 1):
        it.item_id = f"H{i:02d}"
    return items


def controls_from_search(questions: list[dict], search, corpus, per_question: int = 3, k: int = 30) -> list[dict]:
    """Report citations the old "either" filter would have given whose human codes lack the label. `search` is retrieval.search."""
    out = []
    for q in questions:
        if q["type"] != "report" or q["expected"] != "answer" or not q["gold"].get("labels"):
            continue
        lab = q["gold"]["labels"][0]
        hits = search(q["question"], k=k, region=q["gold"].get("region"), label=lab["label"], label_source="either")
        n = 0
        for ev_ in hits:
            codes = corpus.codes(ev_.acns[0], lab["axis"])
            if codes and lab["label"] not in codes:
                out.append({"question_id": q["id"], "acn": ev_.acns[0], "axis": lab["axis"], "label": lab["label"]})
                n += 1
                if n == per_question:
                    break
    return out


# ---- the files ---------------------------------------------------------------------------------------------------------------

def write_blind_sheet(items: list[Item], corpus, path: str | Path) -> None:
    L = ["# Phase F hand-check: read the narrative, judge the claim", "",
         "For each item read the narrative and answer, for each claim: **y** = the narrative shows or states it, **n** = it does not, **u** = you cannot tell "
         "(too short or ambiguous). Judge from the narrative alone. Do not look at the ASRS codes, the classifier or the assistant's answer. "
         "Write your letters in `verdicts.csv` (one row per claim). If you want, add a note, and after scoring say in `side_wrong` which side was wrong "
         "(`checker`, `codes` or `unclear`) for each disagreement.", "",
         "A claim is about the narrative, so a report that says \"this was not a fatigue issue\" does **not** show fatigue (n).", ""]
    for it in items:
        L += [f"## {it.item_id}", ""]
        for i, c in enumerate(it.claims, 1):
            L.append(f"- Claim {i}: the report involves **{c['label']}**, as {AXIS_WORDS.get(c['axis'], c['axis'])}.")
        text = corpus.narrative(it.acn) or "(narrative not available)"
        L += ["", "> " + " ".join(text.split()), ""]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def write_template(items: list[Item], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item_id", "claim_no", "label", "verdict", "side_wrong", "note"])
        for it in items:
            for i, c in enumerate(it.claims, 1):
                w.writerow([it.item_id, i, c["label"], "", "", ""])


def write_key(items: list[Item], path: str | Path, params: dict) -> None:
    Path(path).write_text(json.dumps({"params": params, "items": [asdict(i) for i in items]}, indent=2), encoding="utf-8")


def read_key(path: str | Path) -> tuple[list[Item], dict]:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Item(**i) for i in d["items"]], d["params"]


def read_verdicts(path: str | Path, items: list[Item]) -> dict[tuple[str, int], dict]:
    """{(item_id, claim_no): {"verdict", "side_wrong", "note"}}. Raises ValueError listing every missing or invalid verdict."""
    rows = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["item_id"].strip(), int(r["claim_no"]))] = r
    problems, out = [], {}
    for it in items:
        for i in range(1, len(it.claims) + 1):
            r = rows.get((it.item_id, i))
            letter = (r or {}).get("verdict", "").strip().lower()
            if letter not in LETTERS:
                problems.append(f"{it.item_id} claim {i}: {'missing' if not letter else repr(letter)}")
                continue
            out[(it.item_id, i)] = {"verdict": LETTERS[letter], "side_wrong": (r.get("side_wrong") or "").strip(), "note": (r.get("note") or "").strip()}
    if problems:
        raise ValueError("verdicts must be y, n or u. Problems: " + "; ".join(problems))
    return out


# ---- scoring -----------------------------------------------------------------------------------------------------------------

def cohen_kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa for two lists of labels; None if chance agreement is 1 (no variation)."""
    n = len(a)
    if n == 0:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else (po - pe) / (1 - pe)


def _pairs(items: list[Item], judg: dict) -> list[tuple[Item, int, str, str]]:
    return [(it, i, it.auto[i - 1], judg[(it.item_id, i)]["verdict"]) for it in items for i in range(1, len(it.claims) + 1)]


def _cluster_boot(items: list[Item], judg: dict, stat, n_boot: int, seed: int, alpha: float = 0.05) -> tuple[float, float] | None:
    """95% interval of stat(list of (auto, human)) resampling whole items (a graph item has two claims that belong together)."""
    by_item = [[(a, h) for _, _, a, h in _pairs([it], judg)] for it in items]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(by_item), len(by_item))
        pairs = [p for i in pick for p in by_item[i]]
        v = stat(pairs)
        if v is not None:
            vals.append(v)
    return (float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))) if vals else None


def score(items: list[Item], judg: dict, n_boot: int = 1000, seed: int = 42) -> dict:
    pairs = _pairs(items, judg)
    auto, human = [p[2] for p in pairs], [p[3] for p in pairs]
    agree = lambda ps: sum(a == h for a, h in ps) / len(ps) if ps else None                     # noqa: E731
    kappa = lambda ps: cohen_kappa([a for a, _ in ps], [h for _, h in ps])                      # noqa: E731
    sup_ppv = lambda ps: (lambda s: sum(h == ver.SUPPORTED for _, h in s) / len(s) if s else None)([p for p in ps if p[0] == ver.SUPPORTED])      # noqa: E731
    nsup = lambda ps: (lambda s: sum(h == ver.NOT_SUPPORTED for _, h in s) / len(s) if s else None)([p for p in ps if p[0] == ver.NOT_SUPPORTED])  # noqa: E731
    cm = {a: {h: sum(x == a and y == h for x, y in zip(auto, human)) for h in ver.STATUSES} for a in ver.STATUSES}
    out = {"n_items": len(items), "n_claims": len(pairs), "confusion": cm,
           "agreement": {"rate": agree(list(zip(auto, human))), "ci": _cluster_boot(items, judg, agree, n_boot, seed), "k": sum(a == h for a, h in zip(auto, human))},
           "kappa": {"value": cohen_kappa(auto, human), "ci": _cluster_boot(items, judg, kappa, n_boot, seed)},
           "auto_supported_confirmed": {"rate": sup_ppv(list(zip(auto, human))), "ci": _cluster_boot(items, judg, sup_ppv, n_boot, seed),
                                        "n": sum(a == ver.SUPPORTED for a in auto)},
           "auto_not_supported_confirmed": {"rate": nsup(list(zip(auto, human))), "ci": _cluster_boot(items, judg, nsup, n_boot, seed),
                                            "n": sum(a == ver.NOT_SUPPORTED for a in auto)},
           "by_kind": {}, "disagreements": []}
    for kind in ("report", "graph_edge", "control"):
        ps = [(a, h) for it, _, a, h in pairs if it.kind == kind]
        out["by_kind"][kind] = {"claims": len(ps), "agree": sum(a == h for a, h in ps),
                                "auto_supported": sum(a == ver.SUPPORTED for a, _ in ps), "human_supported": sum(h == ver.SUPPORTED for _, h in ps)}
    for it, i, a, h in pairs:
        if a != h:
            j = judg[(it.item_id, i)]
            out["disagreements"].append({"item": it.item_id, "kind": it.kind, "question": it.question_id, "acn": it.acn,
                                         "label": it.claims[i - 1]["label"], "checker": a, "reader": h, "side_wrong": j["side_wrong"], "note": j["note"]})
    d = out["disagreements"]
    out["annotation"] = {"disagreements": len(d), **{k: sum(x["side_wrong"] == k for x in d) for k in ("checker", "codes", "unclear")},
                         "unannotated": sum(not x["side_wrong"] for x in d),
                         "by_direction": {f"{a} -> {h}": sum(x["checker"] == a and x["reader"] == h for x in d)
                                          for a, h in sorted({(x["checker"], x["reader"]) for x in d})}}
    return out


MANUAL_MARKER = "<!-- manual section: written by hand after the final scoring; `scripts/handcheck.py score` keeps everything below this line -->"


def keep_manual_section(new_md: str, old_md: str | None) -> str:
    """The tables above the marker are regenerated by `score`; the interpretation below it is written by hand, so it is carried over unchanged."""
    if old_md and MANUAL_MARKER in old_md:
        return new_md.rstrip("\n") + "\n\n" + old_md[old_md.index(MANUAL_MARKER):]
    return new_md.rstrip("\n") + "\n\n" + MANUAL_MARKER + "\n"


# ---- forecast rows: the numbers in the answer TEXT against the pinned file ---------------------------------------------------

def forecast_text_checks(results: list[dict], table) -> list[dict]:
    """For every answered forecast question, parse the percentages and the outcome out of the answer text and compare them with the pinned file."""
    out = []
    for r in results:
        for v in r["verdicts"]:
            if v["kind"] != "forecast":
                continue
            region, category, month = v["unit"].split(":", 1)[1].split("|")
            ev_ = table.lookup(region, category, month)
            text, bad = r["text"], []
            if ev_ is None:
                out.append({"question": r["id"], "unit": v["unit"], "ok": False, "mismatches": ["no such row in the file"]})
                continue
            p = ev_.payload
            for name, key in (("logistic regression", "logistic regression"), ("gradient boosting", "gradient boosting")):
                m = re.search(name + r" (\d+)%", text)
                if not m or int(m.group(1)) != round(100 * p["probabilities"][key]):
                    bad.append(f"{name} {m.group(1) + '%' if m else 'missing'} vs {round(100 * p['probabilities'][key])}%")
            for pat, key in ((r"(\d+)% for this series", "base_rate_series"), (r"(\d+)% across all series", "base_rate_pooled")):
                m = re.search(pat, text)
                if not m or int(m.group(1)) != round(100 * p[key]):
                    bad.append(f"{key} {m.group(1) + '%' if m else 'missing'} vs {round(100 * p[key])}%")
            said = "not elevated" if "not elevated" in text else ("elevated" if "was elevated" in text else None)
            if said != ("elevated" if p["actual"] else "not elevated"):
                bad.append(f"outcome {said} vs {'elevated' if p['actual'] else 'not elevated'}")
            out.append({"question": r["id"], "unit": v["unit"], "ok": not bad, "mismatches": bad})
    return out


# ---- the written result ------------------------------------------------------------------------------------------------------

def _ci(x) -> str:
    return f"[{x[0]:.2f}, {x[1]:.2f}]" if x else "n/a"


def to_markdown(s: dict, forecast_checks: list[dict], params: dict) -> str:
    L = ["# Phase 5 hand-check of citations", "",
         f"Blind reading of {s['n_items']} citations ({s['n_claims']} claims) drawn from the DEV run, seed {params.get('seed')}, by the project member who owns the evaluation. "
         "The reader saw only the narrative and the claim, never the checker's verdict, the analysts' codes or the classifier's labels. Intervals resample items "
         "(a graph citation has two claims that belong together). With this few claims every interval is wide.", "",
         "Three kinds of item: **report** and **graph_edge** citations as the assistant gave them on the dev questions, and **control** citations. "
         "Under the human-codes-only filter (D-33) every real report citation is supported by the codes, so the real sample alone cannot show whether the checker "
         "finds a miss; controls are reports the old filter would have given whose codes lack the label. Controls are not part of any citation precision.", "",
         "## Agreement between the checker and the reader", "", "| measure | result |", "|---|---|",
         f"| claims on which checker and reader agree | {s['agreement']['k']} of {s['n_claims']} = {s['agreement']['rate']:.2f} {_ci(s['agreement']['ci'])} |",
         f"| Cohen's kappa | {('%.2f' % s['kappa']['value']) if s['kappa']['value'] is not None else 'n/a'} {_ci(s['kappa']['ci'])} |",
         f"| checker said supported, reader also said supported | {s['auto_supported_confirmed']['rate']:.2f} {_ci(s['auto_supported_confirmed']['ci'])} (of {s['auto_supported_confirmed']['n']}) |"
         if s["auto_supported_confirmed"]["rate"] is not None else "| checker said supported | n/a |",
         (f"| checker said not supported, reader also said not supported | {s['auto_not_supported_confirmed']['rate']:.2f} {_ci(s['auto_not_supported_confirmed']['ci'])} (of {s['auto_not_supported_confirmed']['n']}) |"
          if s["auto_not_supported_confirmed"]["rate"] is not None else "| checker said not supported | n/a |"), "",
         "Rows are the checker's verdict, columns the reader's:", "", "| checker \\ reader | supported | not supported | cannot tell |", "|---|---|---|---|"]
    for a, row in s["confusion"].items():
        L.append(f"| {a} | {row['supported']} | {row['not_supported']} | {row['cannot_tell']} |")
    L += ["", "| kind | claims | agree | checker supported | reader supported |", "|---|---|---|---|---|"]
    for k, b in s["by_kind"].items():
        L.append(f"| {k} | {b['claims']} | {b['agree']} | {b['auto_supported']} | {b['human_supported']} |")
    L += ["", "## Disagreements, listed plainly", ""]
    if s["disagreements"]:
        L += ["| item | kind | question | ACN | label | checker | reader | side wrong | note |", "|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {d['item']} | {d['kind']} | {d['question']} | {d['acn']} | {d['label']} | {d['checker']} | {d['reader']} | {d['side_wrong'] or '-'} | {d['note'] or '-'} |"
              for d in s["disagreements"]]
    else:
        L.append("None.")
    an = s["annotation"]
    if an["disagreements"]:
        L += ["", "## Second look: which side was wrong", "",
              f"All {an['disagreements']} disagreements were looked at again with the narrative, the analysts' codes and the checker's verdict side by side "
              "(`annotate`). The original verdicts were not changed.", "",
              "| attributed to | claims |", "|---|---|",
              f"| the checker | {an['checker']} |", f"| the analysts' codes (wrong or missed a label) | {an['codes']} |",
              f"| unclear | {an['unclear']} |", f"| not yet annotated | {an['unannotated']} |", "",
              "By direction: " + "; ".join(f"{k}: {v}" for k, v in an["by_direction"].items()) + "."]
    L += ["", "## Forecast rows (checked mechanically, not read)", "",
          "The percentages and the outcome in the answer text compared with the pinned predictions file:", ""]
    L += [f"- {c['question']} `{c['unit']}`: " + ("matches the file" if c["ok"] else "MISMATCH: " + "; ".join(c["mismatches"])) for c in forecast_checks] or ["- none"]
    return "\n".join(L) + "\n"


# ---- reading in the terminal (optional; the CSV can also be filled in by hand) --------------------------------------------------

def _save_rows(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def _load_rows(path: Path) -> tuple[list[str], list[dict]]:
    with Path(path).open(encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        return list(r.fieldnames), list(r)


def interactive_fill(items: list[Item], corpus, csv_path: str | Path, input_fn=input, print_fn=print, width: int = 100) -> bool:
    """Show each narrative and ask for one letter per claim (y / n / u, optionally followed by a note after a colon, for example `n: says it was not fatigue`).
    Saves after every answer, skips claims that already have a verdict (so it can be stopped with q and resumed), and returns True when every claim has one."""
    import textwrap
    fields, rows = _load_rows(Path(csv_path))
    index = {(r["item_id"], int(r["claim_no"])): r for r in rows}
    total = sum(len(i.claims) for i in items)
    for it in items:
        pending = [i for i in range(1, len(it.claims) + 1) if not index[(it.item_id, i)]["verdict"].strip()]
        if not pending:
            continue
        done = sum(bool(r["verdict"].strip()) for r in rows)
        print_fn(f"\n=== {it.item_id}   ({done} of {total} claims done) ===")
        print_fn(textwrap.fill(" ".join((corpus.narrative(it.acn) or "(narrative not available)").split()), width))
        for i in pending:
            label = it.claims[i - 1]["label"]
            while True:
                ans = input_fn(f"  claim {i}: does the narrative show **{label}** ({AXIS_WORDS.get(it.claims[i - 1]['axis'], '')})?  y / n / u  (q = save and quit): ").strip()
                letter, _, note = ans.partition(":")
                letter = letter.strip().lower()
                if letter == "q":
                    _save_rows(Path(csv_path), fields, rows)
                    return False
                if letter in LETTERS:
                    index[(it.item_id, i)]["verdict"], index[(it.item_id, i)]["note"] = letter, note.strip() or index[(it.item_id, i)].get("note", "")
                    _save_rows(Path(csv_path), fields, rows)
                    break
                print_fn("  please answer y, n, u or q")
    return all(r["verdict"].strip() for r in rows)


def keyword_sentences(narrative: str, label: str, limit: int = 6) -> list[str]:
    """Sentences of the narrative that contain a word of the label (words of 4 or more letters, matched from the start of a word), for the reader to look
    at first. A mechanical aid: it only points at text, it does not decide anything (a sentence like "this was not a fatigue issue" is returned too)."""
    import re
    words = [w for w in re.findall(r"[A-Za-z]+", label) if len(w) >= 4]
    if not words:
        return []
    stems = [w.lower()[: max(4, len(w) - 3)] for w in words]                         # "Staffing" -> "staff", "Fatigue" -> "fatig"
    pat = re.compile(r"\b(" + "|".join(re.escape(x) for x in stems) + r")", re.IGNORECASE)
    sentences = re.split(r"(?<=[.!?])\s+", " ".join((narrative or "").split()))
    return [x for x in sentences if pat.search(x)][:limit]


def annotation_packet(it: Item, claim_no: int, auto: str, human: str, corpus, note: str = "") -> str:
    """Everything needed to decide which side was wrong, in one block: the claim, both verdicts, the analysts' codes on the claim's axis, the sentences that
    mention the label, and the full narrative. Shown only AFTER scoring, so it may show the codes."""
    c = it.claims[claim_no - 1]
    codes = corpus.codes(it.acn, c["axis"]) if corpus is not None else None
    text = (corpus.narrative(it.acn) if corpus is not None else None) or "(narrative not available)"
    hits = keyword_sentences(text, c["label"])
    L = [f"{it.item_id} claim {claim_no}: **{c['label']}** ({AXIS_WORDS.get(c['axis'], c['axis'])}); kind {it.kind}; ACN {it.acn}",
         f"  checker said {auto}; you said {human}" + (f" ({note})" if note else ""),
         f"  the analysts' codes on the {c['axis']} axis: {sorted(codes) if codes else 'none'}",
         "  sentences that mention the label:" + ("" if hits else " none found")]
    L += [f"    - {h}" for h in hits]
    L += ["  full narrative:", "    " + " ".join(text.split())]
    return "\n".join(L)


def write_annotation_packets(items: list[Item], judg: dict, corpus, path: str | Path) -> int:
    """All disagreements as one markdown file to read before (or while) annotating. Returns how many."""
    L = ["# Phase F: the disagreements, with everything needed to decide which side was wrong", ""]
    n = 0
    for it, i, a, h in _pairs(items, judg):
        if a != h:
            n += 1
            L += ["```", annotation_packet(it, i, a, h, corpus, judg[(it.item_id, i)].get("note", "")), "```", ""]
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")
    return n


def interactive_annotate(items: list[Item], judg: dict, csv_path: str | Path, input_fn=input, print_fn=print, corpus=None) -> int:
    """After scoring: for each disagreement between the checker and the reader, show the packet (claim, both verdicts, the analysts' codes, the sentences
    that mention the label, the narrative when a corpus is given) and ask which side was wrong (c = checker, o = the analysts' codes, u = unclear),
    saved into the CSV after every answer. Resumable with q. Returns the number of disagreements annotated in this call."""
    fields, rows = _load_rows(Path(csv_path))
    index = {(r["item_id"], int(r["claim_no"])): r for r in rows}
    names = {"c": "checker", "o": "codes", "u": "unclear"}
    n = 0
    for it, i, auto, human in _pairs(items, judg):
        if auto == human or index[(it.item_id, i)].get("side_wrong", "").strip():
            continue
        if corpus is not None:
            print_fn("\n" + annotation_packet(it, i, auto, human, corpus, judg[(it.item_id, i)].get("note", "")))
        else:
            print_fn(f"\n{it.item_id} claim {i} ({it.claims[i - 1]['label']}): the checker said {auto}, you said {human}.")
        while True:
            ans = input_fn("  which side was wrong?  c = checker, o = the analysts' codes, u = unclear  (q = save and quit): ").strip().lower()
            if ans == "q":
                _save_rows(Path(csv_path), fields, rows)
                return n
            if ans in names:
                index[(it.item_id, i)]["side_wrong"] = names[ans]
                _save_rows(Path(csv_path), fields, rows)
                n += 1
                break
            print_fn("  please answer c, o, u or q")
    return n
