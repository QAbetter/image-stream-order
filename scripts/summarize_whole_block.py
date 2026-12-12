"""Rebuild the released exploratory whole-block macro table from raw rows."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["flip_rate", "original_local_gap", "shuffled_local_gap",
          "original_coverage", "shuffled_coverage", "original_risk", "shuffled_risk"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT/"results/analysis/whole_block_control.csv")
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    out = args.output or args.input.with_name("whole_block_summary.csv")
    d = pd.read_csv(args.input)
    if len(d) != 1280 or not (d.groupby("method", sort=False).size()==160).all():
        raise ValueError("expected balanced complete registered exploratory replay")
    if (d[d.method.isin(["fixed","oracle"])].flip_count != 0).any():
        raise ValueError("invariance failure")
    d.groupby("method", sort=False)[FIELDS].mean().to_csv(out, float_format="%.12g")

if __name__ == "__main__":
    main()
