#!/usr/bin/env python3
"""Start the SeedGuard Streamlit dashboard from the repo root.

Usage (from anywhere)::

    poetry run python scripts/run_dashboard.py

Extra Streamlit flags are forwarded, e.g. ``--server.port 8502``.

The API is separate. In another terminal (repo root)::

    poetry run uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload

Dashboard: http://127.0.0.1:8501 · API docs: http://127.0.0.1:8000/docs
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "dashboard" / "app.py"


def main() -> int:
    os.chdir(ROOT)
    existing = os.environ.get("PYTHONPATH", "")
    os.environ["PYTHONPATH"] = (
        str(ROOT) if not existing else str(ROOT) + os.pathsep + existing
    )
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(APP),
        "--server.address",
        "127.0.0.1",
        "--server.port",
        "8501",
        *sys.argv[1:],
    ]
    return subprocess.call(command)


if __name__ == "__main__":
    raise SystemExit(main())
