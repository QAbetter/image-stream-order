"""Shared paths for the extended experiments and paper outputs."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("STREAM_REPLAY_DIR", ROOT / "results" / "extended"))
BUILD = ROOT / "build"


def prepare_output():
    for name in ("statistics", "tables", "figures"):
        (BUILD / name).mkdir(parents=True, exist_ok=True)
