"""Recompute the extension CSVs in a scratch directory and compare to the archive."""
from pathlib import Path
import json
import os
import shutil
import subprocess
import sys
import tempfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "results/extended"
STAGES = [("replay.py", "validation"), ("replay.py", "test"),
          ("severity.py",), ("mechanism.py",), ("uncertainty.py",),
          ("transfer.py",), ("verify.py",), ("verify_transfer.py",)]


def main():
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as tmp:
        scratch = Path(tmp)
        for cache in ("rgb.npz", "mobile.npz"):
            shutil.copyfile(ARCHIVE / cache, scratch / cache)
        for step, *args in STAGES:
            print("Running", step, *args, flush=True)
            subprocess.run([sys.executable, "-B", ROOT / "experiments" / step, *args],
                           cwd=ROOT, check=True, env={**os.environ, "STREAM_REPLAY_DIR": str(scratch), "PYTHONUTF8": "1"})
        selected = [json.loads((folder / "choices.json").read_text())["selected"]
                    for folder in (ARCHIVE, scratch)]
        if selected[0] != selected[1]:
            raise ValueError("Validation choices changed")
        files = sorted(ARCHIVE.glob("*.csv"))
        if {p.name for p in files} != {p.name for p in scratch.glob("*.csv")}:
            raise ValueError("Unexpected table set")
        for original in files:
            reference, replay = [pd.read_csv(f, float_precision="round_trip")
                                 for f in (original, scratch / original.name)]
            pd.testing.assert_frame_equal(reference, replay, check_exact=False, rtol=0, atol=1e-11,
                                          obj=original.name)
        print(f"Verified {len(files)} extension tables and validation choices.")


if __name__ == "__main__":
    main()
