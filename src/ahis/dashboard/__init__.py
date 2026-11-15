"""The AHIS dashboard (D-40): thin Streamlit pages over the artifacts the demo already uses.

Everything that can be tested without a browser lives in this package (theme, markdown-table parsing, chart builders, data views).
The Streamlit pages are in `app/` and only call these functions. Nothing here calls an LLM or a network service (D-15).
"""
