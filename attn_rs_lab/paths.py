"""Portable repository-relative path defaults (overrideable via CLI flags or environment variables)."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_PROJECT_ROOT = Path(
    os.environ.get("ATTN_RS_PROJECT_ROOT", str(PACKAGE_DIR.parent))
).resolve()
DEFAULT_DATA_ROOT = DEFAULT_PROJECT_ROOT / "data" / "LoveDA"
DEFAULT_SPLIT_FILE = DEFAULT_PROJECT_ROOT / "splits" / "loveda_tile_split_seed42.json"
DEFAULT_MANIFEST_FILE = DEFAULT_PROJECT_ROOT / "splits" / "official_val_locked_manifest_v1.json"
DEFAULT_RUNS_DIR = DEFAULT_PROJECT_ROOT / "runs"
DEFAULT_LOGS_DIR = DEFAULT_PROJECT_ROOT / "logs"
DEFAULT_HF_CACHE = Path(
    os.environ.get("HF_HOME", str(DEFAULT_PROJECT_ROOT / "cache" / "hf"))
).resolve()
