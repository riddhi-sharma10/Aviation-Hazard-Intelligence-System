"""AHIS final dashboard (docs/DASHBOARD_FINAL_SPEC.md). Logic lives here and is tested; the Streamlit pages in app/ stay thin.

Nothing in this package calls an LLM or a paid service (D-15, D-42). Every number shown is read from a saved result file or computed from
the project's data files, never typed into the app.
"""
