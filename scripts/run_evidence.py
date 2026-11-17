"""Phase 4 (feature 3): evidence quotes and a verification score for the TF-IDF reader, evaluated against the analysts' codes.

    python3 scripts/run_evidence.py

Fits the TF-IDF reader on the train split exactly as run_baselines.py does. For every label it predicts, finds the evidence sentence (reader/evidence.py).
The support threshold is chosen on the 200 dev reports only; everything is then measured once on the 500 eval reports (never used for choosing anything).
Writes docs/results/phase4_evidence.md and phase4_evidence_examples.md. Free, no model download, no LLM.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.eval import metrics  # noqa: E402
from ahis.reader import baselines, data, scoring  # noqa: E402
from ahis.reader import evidence as ev  # noqa: E402

FILTER_AXES = ("anomaly", "contributing_factor", "human_factor")      # primary_problem is always exactly one label, never filtered
SEED = 42


def _evidence_all(finder, texts, preds):
    return [finder.verify(t, p, 0.0) for t, p in zip(texts, preds)]


def _filtered(preds, evs, tau):
    """Keep a predicted label only if its support reaches tau; never leave an axis empty (keep the best-supported label)."""
    out = []
    for p, e in zip(preds, evs):
        q = {ax: set(p[ax]) for ax in data.AXES}
        for ax in FILTER_AXES:
            labs = e[ax]
            keep = {l for l, x in labs.items() if x is None or x.support >= tau}
            if not keep and labs:
                keep = {max(labs, key=lambda l: -1 if labs[l] is None else labs[l].support)}
            q[ax] = keep
        out.append(q)
    return out


def _mean_micro(gold, preds, labels):
    return float(np.mean([metrics.multilabel_prf([g[ax] for g in gold], [p[ax] for p in preds], labels=labels[ax])["micro"]["f1"]
                          for ax in data.AXES]))


def main() -> None:
    cfg = load_config()
    tax = taxonomy.load_taxonomy()
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    if df["narrative"].str.startswith("SYNTHETIC REPORT").any():
        sys.exit("Synthetic data: never report numbers from it.")
    tr, va, _ = data.split_frames(df, cfg)
    sets = {n: data.frame_for(df, data.read_set(n, cfg)) for n in ("dev", "eval")}
    gold_tr = [data.gold_labels(r, tax) for _, r in tr.iterrows()]
    gold_va = [data.gold_labels(r, tax) for _, r in va.iterrows()]
    labels = {ax: taxonomy.axis_labels(ax, tax) for ax in data.AXES}
    print("fitting the TF-IDF reader on train ...", flush=True)
    model = baselines.TfidfBaseline(seed=cfg["extraction"]["random_seed"]).fit(
        tr["narrative"].tolist(), gold_tr, va["narrative"].tolist(), gold_va, labels)
    finder = ev.EvidenceFinder(model)

    res = {}
    for name, frame in sets.items():
        texts = frame["narrative"].tolist()
        preds = model.predict(texts)
        gold = [data.gold_labels(r, tax) for _, r in frame.iterrows()]
        print(f"finding evidence on {name} ({len(texts)} reports) ...", flush=True)
        res[name] = dict(frame=frame, texts=texts, preds=preds, gold=gold, evs=_evidence_all(finder, texts, preds))

    # 1. threshold on dev only
    grid = [round(x, 2) for x in np.arange(0.0, 0.61, 0.05)]
    dev = res["dev"]
    dev_scores = {t: _mean_micro(dev["gold"], _filtered(dev["preds"], dev["evs"], t), labels) for t in grid}
    tau = max(grid, key=lambda t: (dev_scores[t], -t))               # ties go to the lower threshold (keep more labels)

    # 2. measure once on eval
    e_ = res["eval"]
    filt = _filtered(e_["preds"], e_["evs"], tau)
    acns = e_["frame"]["acn"].astype(str).tolist()
    gold_map = dict(zip(acns, e_["gold"]))
    cmp = scoring.compare(gold_map, dict(zip(acns, filt)), dict(zip(acns, e_["preds"])), acns, tax)

    # 3. verified vs unverified labels: how often is the predicted label in the analysts' codes?
    rows = {ax: {"ver": [0, 0], "unv": [0, 0]} for ax in FILTER_AXES}
    sup_in, sup_out = [], []
    for g, e in zip(e_["gold"], e_["evs"]):
        for ax in FILTER_AXES:
            for lab, x in e[ax].items():
                if x is None:
                    continue
                hit = int(lab in g[ax])
                k = "ver" if x.support >= tau else "unv"
                rows[ax][k][0] += hit
                rows[ax][k][1] += 1
                (sup_in if hit else sup_out).append(x.support)

    # 4. deletion test: remove the evidence sentence vs a random sentence
    rng = np.random.default_rng(SEED)
    d_top, d_rand = [], []
    for t, e in zip(e_["texts"], e_["evs"]):
        for ax in FILTER_AXES:
            for lab, x in e[ax].items():
                if x is None:
                    continue
                r = finder.random_drop(t, ax, lab, rng)
                if r is not None:
                    d_top.append(x.drop), d_rand.append(r)
    diff = metrics.paired_bootstrap_diff(d_top, d_rand, n_boot=1000, seed=0)
    share_better = float(np.mean(np.asarray(d_top) > np.asarray(d_rand)))

    # examples (fixed seed, mixed verified / unverified, with the analysts' verdict)
    rng2 = np.random.default_rng(1)
    picks = []
    for i in rng2.permutation(len(e_["texts"]))[:60]:
        for ax in FILTER_AXES:
            for lab, x in e_["evs"][i][ax].items():
                if x is not None:
                    picks.append((i, ax, lab, x))
    rng2.shuffle(picks)
    examples = picks[:14]

    def f1(ax, which):
        return metrics.multilabel_prf([g[ax] for g in e_["gold"]], [p[ax] for p in which], labels=labels[ax])["micro"]["f1"]

    L = ["# Phase 4: evidence quotes and verification for the TF-IDF labels (feature 3)", "",
         "Generated by `scripts/run_evidence.py`. Real data only, no LLM, no download. For every label the reader predicts, the report sentence that pushes that "
         "label's score up the most is returned as the evidence quote (`src/ahis/reader/evidence.py`). The **support score** is the model's probability for the "
         "label when it reads only that sentence. A label is **verified** when its support reaches a threshold chosen on the 200 dev reports; everything below is "
         "measured once on the 500 eval reports. This is a cheap, free stand-in for the LLM verification pass of the original plan (that pass was run on the dev "
         "set only, D-14); it checks that the model's decision rests on a specific sentence, not that a person would accept the sentence as proof.", "",
         f"Threshold chosen on dev: support >= **{tau:.2f}** (mean micro F1 over the four axes on dev, by threshold: "
         + ", ".join(f"{t:.2f}: {dev_scores[t]:.3f}" for t in grid[:9]) + " ...). primary_problem always has exactly one label, so it is never filtered; an axis is never left empty.", "",
         "## 1. Does filtering by the support score improve the labels? (eval set, 500 reports, micro F1)", "",
         "| axis | before | after | difference [95%] | p |", "|---|---|---|---|---|"]
    for ax in data.AXES:
        d = cmp[ax]["micro"]
        L.append(f"| {ax} | {f1(ax, e_['preds']):.3f} | {f1(ax, filt):.3f} | {d['mean_diff']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}] | {d['p_two_sided']:.3f} |")
    L += ["", "## 2. Are verified labels more often right than unverified ones? (share of predicted labels that are in the analysts' codes)", "",
          "| axis | verified: right / total | unverified: right / total |", "|---|---|---|"]
    for ax in FILTER_AXES:
        v, u = rows[ax]["ver"], rows[ax]["unv"]
        L.append(f"| {ax} | {v[0]}/{v[1]} = {v[0] / max(v[1], 1):.2f} | {u[0]}/{u[1]} = {u[0] / max(u[1], 1):.2f} |")
    from sklearn.metrics import roc_auc_score
    auc = float(roc_auc_score([1] * len(sup_in) + [0] * len(sup_out), sup_in + sup_out))
    L += ["", f"Mean support of labels that are in the analysts' codes: {np.mean(sup_in):.3f}; of labels that are not: {np.mean(sup_out):.3f}. "
          f"As a ranking of predicted labels (right vs wrong against the analysts' codes) the support score has ROC-AUC {auc:.3f} "
          "(0.5 = no information). The threshold chosen on dev is low (0.10), so almost every label passes and filtering changes almost nothing; "
          "a higher threshold removes more wrong labels but also many right ones, so micro F1 does not improve (table 1 and the dev scores above).", "",
          "## 3. Deletion test: does the model really rely on the quoted sentence?", "",
          f"For {len(d_top):,} predicted labels on the eval set, removing the evidence sentence lowers the label's probability by {np.mean(d_top):.3f} on average; removing one random "
          f"sentence lowers it by {np.mean(d_rand):.3f}. Difference {diff['mean_diff']:+.3f} (95% interval [{diff['lo']:+.3f}, {diff['hi']:+.3f}]); the evidence sentence matters more than a random one "
          f"in {share_better:.0%} of cases. (The evidence sentence is chosen by a linear attribution and tested by deletion, two different measures, so this is a real check, "
          "but a check of the MODEL, not of a human's view of the report.)", "",
          "## What this shows, and what it does not", "",
          "- It gives every predicted label a quotable sentence and a number, so the downstream pieces (graph edges, the assistant) can show the sentence behind a label.",
          "- It does **not** show that the sentence proves the label to a person: no human has read these quotes (the optional hand-check sheet is `phase4_evidence_examples.md`). "
          "The model's own evidence for a label can be a correlated word, not a cause.",
          "- The support score reflects the model's confidence from one sentence; labels that need several sentences score low even when right.", ""]
    out = resolve("docs/results") / "phase4_evidence.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")

    X = ["# Evidence quotes: 14 examples for a human hand-check", "",
         "Generated by `scripts/run_evidence.py` (fixed seed). Eval-set reports. For each predicted label: the quoted sentence, its support score, whether the analysts coded that label, "
         "and an empty **Reader says** column for a teammate to fill in (yes = the sentence supports the label, no = it does not, unsure). Read the sentence, not the label's name first.", "",
         "| # | ACN | axis | label | support | verified | analysts coded it | quoted sentence | Reader says |", "|---|---|---|---|---|---|---|---|---|"]
    for n, (i, ax, lab, x) in enumerate(examples, 1):
        acn = e_["frame"]["acn"].astype(str).iloc[i]
        sent = x.sentence.replace("|", "/")[:260]
        X.append(f"| {n} | {acn} | {ax} | {lab} | {x.support:.2f} | {'yes' if x.support >= tau else 'no'} | {'yes' if lab in e_['gold'][i][ax] else 'no'} | {sent} | |")
    (resolve("docs/results") / "phase4_evidence_examples.md").write_text("\n".join(X) + "\n", encoding="utf-8")
    print("\n".join(L[4:]))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
