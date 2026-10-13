"""LLM cost estimator for the full-corpus extraction + verification run.

Prices are INPUTS. They change often, so nothing is hardcoded: fill them in from the provider's
current pricing page (configs/project.yaml or command-line flags). The result is an estimate, not
a quote - always run a 200-report pilot and compare its real cost before the full run.
"""

from __future__ import annotations


def tokens_from_chars(chars: float, chars_per_token: float = 4.0) -> float:
    """Rough token count from characters. English text is about 4 chars/token; measure your own."""
    return chars / chars_per_token


def estimate_cost(n_reports: int, avg_narrative_tokens: float, avg_output_tokens: float, *,
                  passes: int = 2, instruction_tokens: float = 400, fewshot_tokens: float = 0,
                  retry_rate: float = 0.10, price_input_usd_per_mtok: float | None,
                  price_output_usd_per_mtok: float | None, usd_inr: float | None) -> dict:
    """passes: LLM calls per report (2 = extraction + verification).
    retry_rate: share of extra calls for failures/re-runs (JSON errors, timeouts).
    """
    if None in (price_input_usd_per_mtok, price_output_usd_per_mtok, usd_inr):
        raise ValueError("Set price_input_usd_per_mtok, price_output_usd_per_mtok and usd_inr "
                         "(configs/project.yaml or flags). They are deliberately not hardcoded.")
    calls = n_reports * passes * (1 + retry_rate)
    in_tokens = calls * (avg_narrative_tokens + instruction_tokens + fewshot_tokens)
    out_tokens = calls * avg_output_tokens
    usd = in_tokens / 1e6 * price_input_usd_per_mtok + out_tokens / 1e6 * price_output_usd_per_mtok
    return {
        "calls": calls, "input_tokens": in_tokens, "output_tokens": out_tokens,
        "cost_usd": usd, "cost_inr": usd * usd_inr,
    }


def within_budget(cost_inr: float, cap_inr: float | None) -> bool | None:
    """True/False against the cap, or None if no cap has been set yet (decision D-5)."""
    return None if cap_inr is None else cost_inr <= cap_inr
