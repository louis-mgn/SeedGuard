"""Shared API helpers"""

from __future__ import annotations
import importlib
from pathlib import Path

ADAPTERS_DIR = Path(__file__).resolve().parents[1] / "adapters"

# Checkpoints the agent reported while leasing, per adapter
agent_checkpoints: dict[str, list[str]] = {}


# Names of the folders in src/adapters that have a manifest.py, e.g. "dummy"
def list_adapters() -> list[str]:
    return sorted(
        p.name for p in ADAPTERS_DIR.iterdir() if (p / "manifest.py").is_file()
    )


# Import ``src.adapters.<name>.manifest.MANIFEST`` without loading the executor
def load_manifest(name: str):
    available = list_adapters()
    if name not in available:
        raise ValueError(f"Unknown adapter {name!r}. Available: {available}")
    return importlib.import_module(f"src.adapters.{name}.manifest").MANIFEST
