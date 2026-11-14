"""The shared shapes of the Phase 5 assistant (docs/phase5.md, "The shared contract").

Every piece (retrieval, graph evidence, forecast evidence, the checker, the answer builder) passes these around, and only
`compose.py` turns them into text. ACNs are always strings (the clean file gives text, labels_long.csv gives integers, so
coerce at the boundary).
"""

from __future__ import annotations

from dataclasses import dataclass, field

KINDS = ("report", "graph_path", "forecast")

# Reason codes for a refusal. They are the `refuse_reason` values of configs/assistant_questions/ (D-31), plus
# `unclear_forecast` for a forecast question that does not name a region, a category and a month.
REFUSAL_REASONS = ("no_evidence", "not_in_data", "unknown_label", "no_path", "dropped_region", "month_out_of_range",
                   "future_month", "series_not_viable", "series_month_not_covered", "ranking_request", "out_of_scope",
                   "unclear_forecast")


@dataclass
class Evidence:
    kind: str                                   # "report" | "graph_path" | "forecast"
    claim: str                                  # the short statement this evidence supports
    acns: list[str] = field(default_factory=list)   # cited reports; empty for a forecast
    payload: dict = field(default_factory=dict)     # kind-specific details (path steps, probabilities, ...)
    score: float = 1.0                          # retrieval similarity, or 1.0 where it does not apply

    def __post_init__(self):
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        self.acns = [str(a) for a in self.acns]


@dataclass
class Answer:
    text: str                                   # the templated answer
    citations: list[Evidence] = field(default_factory=list)
    refused: bool = False
    reason: str = ""                            # a REFUSAL_REASONS code when refused, empty otherwise
