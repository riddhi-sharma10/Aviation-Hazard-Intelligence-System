"""AHIS Workbench: the client-facing system built on the tested AHIS library (D-45).

The services here (reader, report store, monitor, chat, planner, uploads, cases) hold the logic and are tested; the API in
`api.py` is a thin layer over them, and the browser interface lives in `workbench/web/`. Nothing here calls an LLM or any paid
service (D-15). Every number shown to a user comes from the project's own files or is computed from them at run time.
"""

# The wording every screen must keep (CLAUDE.md "Rules that must not be broken"): association not causation, no ranking of
# regions or airports by danger, no forecast without its base rate.
ASSOCIATION = "Association between labels that co-occur on reports; this is not proof of causation."
