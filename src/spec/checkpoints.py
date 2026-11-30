from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(
    os.environ.get(
        "SEEDGUARD_ARTIFACTS", Path(__file__).resolve().parents[2] / "artifacts"
    )
)


def available(adapter: str) -> list[str]:
    root = ROOT / adapter
    return sorted(p.name for p in root.iterdir()) if root.is_dir() else []
