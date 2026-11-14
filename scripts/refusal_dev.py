"""Score the retrieval refusal rule on the DEV questions (D-29). Reads configs/assistant_questions/dev.yaml only.

  python scripts/refusal_dev.py        # needs the full index; writes docs/results/phase5_refusal_dev.md

The rule (ahis.assistant.retrieval.enough_evidence) answers iff at least `min_hits` of the top 10 reports have cosine
similarity >= `min_score`. Only the dev questions of type "report" test it (the other refusal types belong to the router and
the forecast code). Because that is only a handful of questions, ten PROBE queries are added: five off-topic ones that should
be refused and five aviation ones that should be answered. The probes were written before any score was looked at.
test.yaml is never read here and must not be used to choose a threshold.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.assistant import index as idx  # noqa: E402
from ahis.assistant.retrieval import ReportIndex  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402

DEV = ROOT / "configs" / "assistant_questions" / "dev.yaml"
OFF_TOPIC = ["What is a good recipe for chocolate cake with butter and sugar?",
             "What were the closing stock market prices today?",
             "Where are the best restaurants in Paris?",
             "How do I knit a wool sweater?",
             "Who won the football world cup?"]
ON_TOPIC = ["Show reports about pilot fatigue after a long duty day.",
            "Find reports of runway incursions.",
            "Reports about engine failure during takeoff.",
            "Show me bird strike reports on departure.",
            "Find reports where a TCAS resolution advisory occurred."]
MIN_SCORES = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
MIN_HITS = [1, 3, 5]


def main() -> None:
    s = load_config()["assistant"]["retrieval"]
    index = ReportIndex.load(resolve(s["index_dir"]))
    encoder = idx.SentenceTransformerEncoder(s["embedding_model"], s["batch_size"])

    items = []   # (name, text, region, should_answer, source)
    for q in yaml.safe_load(DEV.read_text(encoding="utf-8"))["questions"]:
        if q["type"] == "report":
            items.append((q["id"], q["question"], q["gold"].get("region"), q["expected"] == "answer", "dev question"))
    items += [(f"N{i + 1}", t, None, False, "probe (off-topic)") for i, t in enumerate(OFF_TOPIC)]
    items += [(f"P{i + 1}", t, None, True, "probe (aviation)") for i, t in enumerate(ON_TOPIC)]

    rows = []
    for name, text, region, answer, source in items:
        q = np.asarray(encoder([text]), dtype=np.float32)[0]
        pool = len(index._candidates(region, None, None, "either"))
        scores = [h.score for h in index.search_vector(q, k=10, region=region)]
        rows.append({"name": name, "text": text, "region": region, "answer": answer, "source": source, "pool": pool,
                     "scores": scores})

    lines = ["# Phase 5 refusal rule on the dev questions", "",
             f"Index {len(index):,} reports, model `{index.info['embedding_model']}`. Query = the question text; the region filter is the "
             "question's own region (what a router would extract). Scores are cosine similarities of the top 10 reports.",
             "Only 5 dev questions test retrieval (D01-D04 answer, D13 refuse); the 10 probes are extra and were written before any score was seen.",
             "With 11 queries this bounds a threshold, it does not tune it finely.", "",
             "| query | should answer | region | reports in pool | top 1 | 3rd | 10th | text |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        sc = r["scores"]
        lines.append(f"| {r['name']} | {'yes' if r['answer'] else 'no'} | {r['region'] or '-'} | {r['pool']:,} | {sc[0]:.3f} | "
                     f"{sc[2]:.3f} | {sc[9]:.3f} | {r['text']} |")
    lines += ["", "Queries answered wrongly by each setting (answer iff >= min_hits of the top 10 have score >= min_score):", "",
              "| min_score | " + " | ".join(f"min_hits {h}" for h in MIN_HITS) + " |", "|---|" + "---|" * len(MIN_HITS)]
    for ms in MIN_SCORES:
        cells = []
        for mh in MIN_HITS:
            wrong = [r["name"] for r in rows if (sum(x >= ms for x in r["scores"]) >= mh) != r["answer"]]
            cells.append(f"{len(wrong)}: {', '.join(wrong) or '-'}")
        lines.append(f"| {ms:.2f} | " + " | ".join(cells) + " |")
    d13 = next(r for r in rows if r["name"] == "D13")
    hits = index.search_vector(np.asarray(encoder([d13["text"]]), dtype=np.float32)[0], k=3)
    lines += ["", "Top 3 reports for D13 (a question about something not in the data):", ""]
    lines += [f"- {h.score:.3f} ACN {h.acn}: {h.snippet[:140]}" for h in hits]

    out = ROOT / "docs" / "results" / "phase5_refusal_dev.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
