"""Folders of the repository."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "data" / "results"
FIELD = ROOT / "data" / "field"
RUNS = ROOT / "data" / "runs"
FIGURES = ROOT / "figures"
BUILD = ROOT / "build"
for _d in (RESULTS, RUNS):
    _d.mkdir(parents=True, exist_ok=True)
