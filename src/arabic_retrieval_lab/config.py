"""Paths."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "raw"
CSV_PATH = DATA_DIR / "ArQuAD-dev.csv"
RESULTS_DIR = ROOT / "results"
