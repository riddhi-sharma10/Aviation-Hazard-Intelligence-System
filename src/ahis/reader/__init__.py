"""Phase 1 Reader: gold labels, locked evaluation splits, baselines, and scoring.

Every system (baselines, LLM prompt variants, the Phase 2 Transformer) writes predictions in one
format - {"acn": ..., "system": ..., "pred": {axis: [labels]}} - and is scored by the same code.
"""
