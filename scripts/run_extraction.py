"""Phase 1: run LLM extraction (+ verification) on a locked report set. Replaces the Phase 0 pilot.

This is plain inference with an off-the-shelf LLM - nothing is trained. Iterate prompts on the DEV
set; run the EVAL set only once the prompts are frozen (the script makes you say so).

    export GEMINI_API_KEY=...           # free, no billing: https://aistudio.google.com/apikey
    python scripts/run_extraction.py --set dev --variant zero_shot --limit 20     # smoke test first
    python scripts/run_extraction.py --set dev --variant zero_shot
    python scripts/run_extraction.py --set dev --variant few_shot
    python scripts/run_extraction.py --set dev --variant structured
    python scripts/run_extraction.py --set eval --variant structured --prompts-frozen --verify-threshold 0.5

Resumable: re-running the same command skips reports already done. Stops before the spend for this
run would pass llm.budget_cap_inr (configs/project.yaml). Writes, under data/processed/reader/<set>/:
    runs/<variant>__<model>/records.jsonl   extraction records (schema v1.0)
    runs/<variant>__<model>/meta.jsonl      token usage, rejected labels, evidence grounding per report
    llm_<variant>__<model>.jsonl            predictions, every extracted factor (verification off)
    llm_<variant>+verify@<t>__<model>.jsonl predictions keeping factors with verification score >= t
Then score everything together with scripts/score_reader.py --set <set>.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis.asrs import loader, taxonomy  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402
from ahis.eval import metrics, splits  # noqa: E402
from ahis.reader import data, llm, scoring  # noqa: E402
from ahis.schema import validate_record  # noqa: E402


def read_jsonl(p: Path) -> list[dict]:
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_batches(todo, a, model, system, tax, rec_path, meta_path) -> int:
    """claude_code provider: split into batches, run up to a.parallel at once, append results as each
    finishes. A usage-limit or login error stops new batches; finished work is kept for resuming."""
    import threading
    from concurrent.futures import ThreadPoolExecutor, as_completed

    rows = [(str(r["acn"]), r["month"], r["narrative"]) for _, r in todo.iterrows()]
    batches = [rows[i:i + a.batch_size] for i in range(0, len(rows), a.batch_size)]
    print(f"  {len(batches)} batch(es) of up to {a.batch_size}, {a.parallel} in parallel")
    lock, stop, failures, done_reports = threading.Lock(), threading.Event(), 0, 0
    stop_msg = []

    def work(batch):
        if stop.is_set():
            return batch, None, None
        try:
            return batch, llm.extract_batch(batch, model=model, variant=a.variant, system=system, tax=tax,
                                            verify=not a.no_verify), None
        except (llm.LLMFatalError, llm.LLMQuotaError) as e:
            stop.set()
            return batch, None, e
        except llm.LLMError as e:
            return batch, None, e

    t0 = time.time()
    with open(rec_path, "a", encoding="utf-8") as fr, open(meta_path, "a", encoding="utf-8") as fm, \
            ThreadPoolExecutor(max_workers=a.parallel) as pool:
        for fut in as_completed([pool.submit(work, b) for b in batches]):
            batch, res, err = fut.result()
            if err is not None:
                failures += len(batch)
                if isinstance(err, (llm.LLMFatalError, llm.LLMQuotaError)):
                    stop_msg.append(str(err))
                print(f"  batch of {len(batch)} FAILED - {err}")
                continue
            if res is None:
                continue
            results, resolved = res
            with lock:
                for rec, meta in results:
                    fr.write(json.dumps(rec) + "\n")
                    fm.write(json.dumps(meta) + "\n")
                fr.flush(); fm.flush()
                done_reports += len(results)
            missing = len(batch) - len(results)
            print(f"  +{len(results)} reports ({resolved}){f', {missing} missing (re-run retries them)' if missing else ''}"
                  f" - {done_reports}/{len(rows)} after {time.time() - t0:.0f}s")
    if stop_msg:
        print(f"Stopped early: {stop_msg[0]}\nEverything finished so far is saved - re-run the same command "
              "after your Claude usage resets and it resumes.")
    return failures


def main() -> None:
    cfg = load_config()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", choices=["dev", "eval"])
    ap.add_argument("--variant", choices=llm.VARIANTS)
    ap.add_argument("--list-models", action="store_true", help="print the Gemini model ids your key can use, then exit")
    ap.add_argument("--rpm", type=float, default=14,
                    help="max API calls per minute (free Flash Lite allows 15; 14 leaves a margin)")
    ap.add_argument("--provider", default=cfg["llm"]["provider"],
                    choices=list(llm.PROVIDERS) + list(llm.BATCH_PROVIDERS))
    ap.add_argument("--batch-size", type=int, default=25, help="claude_code: narratives per call")
    ap.add_argument("--parallel", type=int, default=5, help="claude_code: calls running at the same time")
    ap.add_argument("--model", default=None)
    ap.add_argument("--no-verify", action="store_true", help="skip the verification pass (1 call/report)")
    ap.add_argument("--verify-threshold", type=float, default=0.5,
                    help="score cut-off for the +verify predictions; choose it on DEV, then reuse it on eval")
    ap.add_argument("--fewshot-k", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="extract at most N new reports this run")
    ap.add_argument("--sleep", type=float, default=0.0, help="extra seconds between reports (normally not needed; --rpm paces calls)")
    ap.add_argument("--prompts-frozen", action="store_true", help="required for --set eval")
    a = ap.parse_args()

    if a.list_models:
        try:
            print("\n".join(llm.list_gemini_models()))
        except llm.LLMError as e:
            sys.exit(str(e))
        return
    if not a.set or not a.variant:
        ap.error("--set and --variant are required (or use --list-models)")
    llm.set_rate_limit(a.rpm)
    if a.set == "eval" and not a.prompts_frozen:
        sys.exit("Refusing to run on the eval set: iterate on --set dev, freeze the prompts, then pass "
                 "--prompts-frozen. Tuning on eval invalidates the F1 table.")
    model = a.model or llm.DEFAULT_MODELS[a.provider]
    tax = taxonomy.load_taxonomy()
    df = loader.read_clean(resolve(cfg["data"]["clean_path"]))
    acns = data.read_set(a.set, cfg)
    frame = data.frame_for(df, acns)

    examples = None
    if a.variant == "few_shot":
        train, _, _ = data.split_frames(df, cfg)
        examples = llm.fewshot_examples(train, tax, a.fewshot_k, cfg["extraction"]["random_seed"])
        splits.assert_disjoint("acn", frame[["acn"]].astype(str),
                               pd.DataFrame({"acn": [e["acn"] for e in examples]}))
    batched = a.provider in llm.BATCH_PROVIDERS
    system = llm.system_prompt(a.variant, tax, examples, json_shape=not batched)
    if batched:
        system += "\n\n" + llm.BATCH_NOTE
    model_tag = f"claude-code-{model}" if batched else model

    run_dir = resolve(cfg["extraction"]["out_dir"]) / a.set / "runs" / f"{a.variant}_v{llm.PROMPT_VERSION}__{model_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "system_prompt.txt").write_text(system, encoding="utf-8")
    rec_path, meta_path = run_dir / "records.jsonl", run_dir / "meta.jsonl"
    done = {r["acn"] for r in read_jsonl(rec_path)}
    todo = frame[~frame["acn"].astype(str).isin(done)]
    if a.limit is not None:
        todo = todo.head(a.limit)

    price_in = cfg["llm"]["price_input_usd_per_mtok"] if a.provider == "anthropic" else 0.0
    price_out = cfg["llm"]["price_output_usd_per_mtok"] if a.provider == "anthropic" else 0.0
    usd_inr, cap_inr = cfg["llm"]["usd_inr"], cfg["llm"]["budget_cap_inr"]
    print(f"{a.set}: {len(done)} done, {len(todo)} to extract (variant={a.variant}, model={model}, "
          f"verify={'off' if a.no_verify else 'on'}). Budget cap Rs {cap_inr}.")

    spent_inr, failures = 0.0, 0
    if batched:
        failures = run_batches(todo, a, model, system, tax, rec_path, meta_path)
    else:
      with open(rec_path, "a", encoding="utf-8") as fr, open(meta_path, "a", encoding="utf-8") as fm:
        for i, (_, row) in enumerate(todo.iterrows(), 1):
            if spent_inr >= cap_inr:
                print(f"Stopping: this run has spent Rs {spent_inr:.2f}, at the budget cap.")
                break
            try:
                rec, meta = llm.extract_one(str(row["acn"]), row["month"], row["narrative"], provider=a.provider,
                                            model=model, variant=a.variant, system=system, tax=tax,
                                            verify=not a.no_verify)
            except llm.LLMFatalError as e:
                sys.exit(f"Stopping: {e}")
            except llm.LLMQuotaError as e:
                print(f"Stopping: {e}. Everything so far is saved - re-run the same command later "
                      "(after the per-minute or daily quota resets) and it resumes.")
                break
            except llm.LLMError as e:
                failures += 1
                print(f"  [{i}/{len(todo)}] ACN {row['acn']}: FAILED - {e}")
                continue
            spent_inr += llm.cost_usd(meta["usage"], price_in, price_out) * usd_inr
            fr.write(json.dumps(rec) + "\n"); fr.flush()
            fm.write(json.dumps(meta) + "\n"); fm.flush()
            if i % 10 == 0 or i == len(todo):
                print(f"  [{i}/{len(todo)}] spent this run: Rs {spent_inr:.2f}")
            if a.sleep:
                time.sleep(a.sleep)

    records, metas = read_jsonl(rec_path), read_jsonl(meta_path)
    if not records:
        sys.exit("No records yet - nothing to summarise.")
    tag = f"{a.variant}_v{llm.PROMPT_VERSION}__{model_tag}"
    model = model_tag
    out_dir = resolve(cfg["extraction"]["out_dir"]) / a.set
    ids = [r["acn"] for r in records]
    scoring.write_predictions(out_dir / f"llm_{tag}.jsonl", f"llm_{tag}", ids,
                              [scoring.records_to_predictions([r])[r["acn"]] for r in records])
    verified = any(f["verification"].get("verifier") != "none" for r in records for f in r["factors"])
    if verified:
        t = a.verify_threshold
        name = f"llm_{a.variant}_v{llm.PROMPT_VERSION}+verify@{t:g}__{model}"
        scoring.write_predictions(out_dir / f"{name}.jsonl", name, ids,
                                  [scoring.records_to_predictions([r], min_score=t)[r["acn"]] for r in records])

    # ---- run health summary (all runs so far in this directory)
    usages = [u for m in metas for u in m["usage"]]
    n_fact = sum(len(r["factors"]) for r in records)
    n_rej = sum(len(m["rejected_labels"]) for m in metas)
    grounding = [g for m in metas for g in m["grounding"]]
    tok_in = sum(u["input_tokens"] + u["cache_read_input_tokens"] + u["cache_creation_input_tokens"] for u in usages)
    cache_read = sum(u["cache_read_input_tokens"] for u in usages)
    total_inr = llm.cost_usd(usages, price_in, price_out) * usd_inr
    schema_bad = sum(1 for r in records if validate_record(r, tax))
    print(f"\nRun health ({len(records)}/{len(acns)} reports extracted, {failures} failed this run):")
    print(f"  factors kept {n_fact}, rejected out-of-taxonomy labels {n_rej} "
          f"({n_rej / max(1, n_fact + n_rej):.1%})")
    print(f"  verifier skipped {sum(m['verifier_missing'] for m in metas)} claim(s)")
    if grounding:
        print(f"  evidence grounding: mean {np.mean(grounding):.2f}, share < 0.5 = {np.mean(np.array(grounding) < 0.5):.1%}")
    print(f"  tokens in {tok_in:,} (cache read {cache_read / max(1, tok_in):.0%}), "
          f"out {sum(u['output_tokens'] for u in usages):,}; total cost Rs {total_inr:.2f}")
    print(f"  schema/label problems: {schema_bad}/{len(records)} records")
    notional = sum(u.get("notional_usd", 0.0) for u in usages)
    if notional:
        print(f"  Claude Pro subscription run: no money charged. (API-equivalent value would have been "
              f"${notional:.2f}; this only indicates how much of your usage limit it took.)")

    if verified and a.set == "dev":
        gold = {str(r["acn"]): data.gold_labels(r, tax) for _, r in frame.iterrows()}
        print("\nVerification threshold sweep on DEV (mean micro F1 over the 4 axes) - pick --verify-threshold here:")
        for t in [None, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            pred = scoring.records_to_predictions(records, min_score=t)
            f1s = [metrics.multilabel_prf([gold[i][ax] for i in ids], [pred[i][ax] for i in ids],
                                          labels=taxonomy.axis_labels(ax, tax))["micro"]["f1"] for ax in data.AXES]
            print(f"  threshold {'off' if t is None else t:>4}: {np.mean(f1s):.3f}  "
                  + "  ".join(f"{ax[:6]}={f:.3f}" for ax, f in zip(data.AXES, f1s)))
    print(f"\nNext: python scripts/score_reader.py --set {a.set}")


if __name__ == "__main__":
    main()
