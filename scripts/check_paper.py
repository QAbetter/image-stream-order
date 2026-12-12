"""Rebuild the paper tables from archived results and verify the published rows."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "build"


def run(path, *args):
    task = [sys.executable, "-B", ROOT / path, *args]
    print("Checking", path, *args, flush=True)
    process = subprocess.run(task, cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             encoding="utf8", errors="replace")
    if process.returncode:
        raise SystemExit(process.stdout)


def main():
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    if os.environ.get("STREAM_REPLAY_DIR"):
        raise SystemExit("Unset STREAM_REPLAY_DIR to check the shipped results")
    BUILD.mkdir(exist_ok=True)
    run("scripts/paper_tables.py")
    run("tests/audit_release.py", "--split", "tables")
    run("scripts/paper_architecture.py", "--figure-only")
    run("scripts/paper_case.py")
    for name in ("case_ids.csv", "case_blocks.csv"):
        generated = (BUILD / "statistics" / name).read_text().splitlines()
        original = (ROOT / "results/analysis" / name).read_text().splitlines()
        if generated != original:
            raise ValueError(f"Reconstructed case data differ in {name}")
    run("scripts/paper_extension.py", "--trace", "build/trace.json")
    run("scripts/check_revision_figures.py", "build/trace.json")
    run("scripts/case_rows.py")
    for name in ("target_split", "window_controls", "paired_controls", "quota_check",
                 "weak_check", "policy_check"):
        run("experiments/" + name + ".py")
    expected = json.loads((ROOT / "tests/paper_rows.json").read_text(encoding="utf8"))
    files = [f for folder in ("primary", "tables") for f in (BUILD / folder).glob("*.tex")]
    assert len(expected) == len(files) == 31 and {f.stem for f in files} == set(expected)
    for f in files:
        actual = [line.strip() for line in f.read_text(encoding="utf8").splitlines()
                  if " & " in line or line.startswith(r"\newcommand")]
        if actual != expected[f.stem]:
            raise ValueError(f"Published rows differ in {f.name}")
    print("All 31 table and macro files match the published rows.")


if __name__ == "__main__":
    main()
