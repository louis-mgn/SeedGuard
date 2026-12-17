from __future__ import annotations

import glob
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


def from_glob(pattern: str) -> list[str]:
    expanded = os.path.expandvars(os.path.expanduser(pattern))
    return sorted(
        {
            Path(hit).name if Path(hit).is_file() else Path(hit).parent.name
            for hit in glob.glob(expanded)
        }
    )
