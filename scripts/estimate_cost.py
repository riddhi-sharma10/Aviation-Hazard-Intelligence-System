"""Estimate LLM cost for the extraction + verification runs (decision D-5).

    python scripts/estimate_cost.py --price-in 1.0 --price-out 4.0 --usd-inr 84 --budget-cap-inr 3000

Get the prices from the provider's CURRENT pricing page; the numbers above are placeholders, not
real prices. If data/interim/asrs_clean.csv exists, the report count and average narrative length
are measured from it. Always run a ~200-report pilot and compare the real bill before the full run.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ahis import costs  # noqa: E402
from ahis.asrs import loader  # noqa: E402
from ahis.config import load_config, resolve  # noqa: E402


def main() -> None:
    cfg = load_config()
    llm = cfg["llm"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-reports", type=int)
    ap.add_argument("--avg-narrative-chars", type=float)
    ap.add_argument("--avg-output-tokens", type=float, default=300, help="measure this in your pilot")
    ap.add_argument("--passes", type=int, default=2, help="LLM calls per report (extraction + verification)")
    ap.add_argument("--fewshot-tokens", type=float, default=0)
    ap.add_argument("--price-in", type=float, default=llm["price_input_usd_per_mtok"])
    ap.add_argument("--price-out", type=float, default=llm["price_output_usd_per_mtok"])
    ap.add_argument("--usd-inr", type=float, default=llm["usd_inr"])
    ap.add_argument("--budget-cap-inr", type=float, default=llm["budget_cap_inr"])
    a = ap.parse_args()

    n, chars = a.n_reports, a.avg_narrative_chars
    clean = resolve(cfg["data"]["clean_path"])
    if (n is None or chars is None) and clean.exists():
        df = loader.read_clean(clean)
        n = n if n is not None else len(df)
        chars = chars if chars is not None else float(df["narrative"].str.len().mean())
        print(f"Measured from {clean.name}: {n:,} reports, mean narrative {chars:,.0f} chars\n")
    if n is None or chars is None:
        sys.exit("Pass --n-reports and --avg-narrative-chars (no clean table found to measure from).")

    if a.price_in is None or a.price_out is None or a.usd_inr is None:
        sys.exit("Prices are not set on purpose (decision D-5). Pass --price-in, --price-out (USD per million "
                 "tokens, from the provider's current pricing page) and --usd-inr, or fill them in "
                 "configs/project.yaml under llm:.")

    tokens = costs.tokens_from_chars(chars)
    scenarios = [("Pilot (200 reports)", 200),
                 (f"Prompt experiment ({cfg['extraction']['eval_set_size']} reports x 3 prompt styles)",
                  cfg["extraction"]["eval_set_size"] * 3),
                 ("Full corpus", n)]
    print(f"{'scenario':<58}{'calls':>10}{'USD':>10}{'INR':>10}  budget")
    for name, count in scenarios:
        c = costs.estimate_cost(count, tokens, a.avg_output_tokens, passes=a.passes,
                                fewshot_tokens=a.fewshot_tokens, price_input_usd_per_mtok=a.price_in,
                                price_output_usd_per_mtok=a.price_out, usd_inr=a.usd_inr)
        ok = costs.within_budget(c["cost_inr"], a.budget_cap_inr)
        flag = "no cap set" if ok is None else ("ok" if ok else "OVER CAP")
        print(f"{name:<58}{c['calls']:>10,.0f}{c['cost_usd']:>10.2f}{c['cost_inr']:>10.0f}  {flag}")
    print("\nEstimates only. Retry rate 10%, 400 instruction tokens per call. Compare with a real pilot.")


if __name__ == "__main__":
    main()
