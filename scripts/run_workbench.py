"""Start the AHIS Workbench: one command, one address.

    python scripts/run_workbench.py                 # http://127.0.0.1:8765, opens your browser
    python scripts/run_workbench.py --port 9000 --no-browser

The interface opens at once; each part (report search, the reader, the planner data) switches on as it finishes loading, and the status
bar says which are ready. First time on a machine, build the saved files once: `python scripts/build_workbench.py`.
Everything stays on this machine; nothing calls an LLM, a paid service or the network (D-15).
"""

from __future__ import annotations

import os

# On macOS the scikit-learn reader and the PyTorch text encoder each bring their own OpenMP library; used together in one process they can
# crash the server with a segmentation fault. One thread each and the allow-duplicate switch avoid it (set before numpy or torch is imported).
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import argparse
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only on a network you trust: the workbench has no sign-in")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args()
    import uvicorn
    from ahis.workbench.api import create_app

    app = create_app()
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '::') else a.host}:{a.port}"
    if not a.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    print(f"AHIS Workbench at {url}  (Ctrl+C to stop)")
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
