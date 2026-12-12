"""Compare two controller archives byte for byte, excluding wall-clock fields."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def compare(original, replay):
    report = {"python": platform.python_version(), "numpy": np.__version__,
              "scope": "pilot and full val/test replayed from second fit archives; "
                       "timing.json files intentionally excluded", "hashes": {}}
    if original.resolve() == replay.resolve():
        raise ValueError("two separate output roots required")
    for directory in ("pilot_controller/val", "controller/val", "controller/test"):
        a, b = original / directory, replay / directory
        manifest = json.loads((a / "manifest.json").read_text(encoding="utf-8"))
        expected = {"summary.csv", "paired.csv", "blocks.npz", "blocks_order0.csv"}
        if set(manifest["outputs"].keys()) != expected:
            raise RuntimeError("unexpected archive schema")
        for fn in sorted(expected | {"manifest.json"}):
            original_digest = digest(a / fn)
            replay_digest = digest(b / fn)
            if original_digest != replay_digest:
                raise RuntimeError(f"replay mismatch in {directory}/{fn}")
            if fn != "manifest.json" and original_digest != manifest["outputs"][fn]:
                raise RuntimeError(f"invalid recorded hash for {directory}/{fn}")
            report["hashes"][f"{directory}/{fn}"] = original_digest
    report["byte_identical_files"] = len(report["hashes"])
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--original", type=Path, default=Path("results"))
    cli.add_argument("--replay", type=Path, required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    data = compare(args.original, args.replay)
    if args.output:
        args.output.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("Pass:", data["byte_identical_files"], "byte-identical controller artifacts")
