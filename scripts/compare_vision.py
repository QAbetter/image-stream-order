"""Check exact replay of pilot, train and test arrays; do not compare wall clocks."""
import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compare(release, replay):
    if release.resolve() == replay.resolve():
        raise ValueError("Choose a separate --replay directory.")
    config = json.loads((ROOT / "configs/vision.json").read_text(encoding="utf-8"))
    hashes, timings = {}, {}
    for dataset in config["datasets"]:
        split = f"vision/{dataset}_split.npz"
        files = [split]
        for stage in ("pilot", "val", "test"):
            pilot = stage == "pilot"
            prefix = "pilot_" if pilot else ""
            for seed in ([config["pilot"]["seed"]] if pilot else config["seeds"]):
                tag = f"{dataset}_s{seed}"
                key = f"{tag}_{stage}"
                log = f"vision/{key}.json"
                a, b = [json.loads((d / log).read_text(encoding="utf-8")) for d in (release, replay)]
                for record in (a, b):
                    if record["status"] != "complete":
                        raise ValueError("Incomplete stage: " + key)
                for k in ("dataset", "stage", "seed", "input_sha256", "output_sha256",
                          "condition_metrics", "id_sha256", "label_sha256", "parameters"):
                    if a[k] != b[k]:
                        raise ValueError(f"Replay mismatch for {key}: {k}")
                if not all(record["environment"]["torch_threads"] == 1 for record in (a, b)):
                    raise ValueError("Unexpected CPU parallelism")
                if stage != "test":
                    files.append(f"{prefix}weights/{tag}.npz")
                    if ([e["mean_update_loss"] for e in a["history"]] !=
                            [e["mean_update_loss"] for e in b["history"]]):
                        raise ValueError("Loss mismatch for " + key)
                files.append(f"{prefix}streams/{tag}_{'val' if pilot else stage}.npz")
                timings[key] = {
                    role: dict(stage_s=r["seconds"], epoch_s=[x["seconds"] for x in r.get("history", [])],
                               median_batch_ms=r["latency"]["median_ms"])
                    for role, r in (("primary", a), ("replay", b))
                }
        for relative in files:
            one, two = sha(release / relative), sha(replay / relative)
            if one != two:
                raise ValueError(f"Byte mismatch for {relative}: {one} vs {two}")
            hashes[relative] = one
    return dict(result="all arrays byte-identical", matches=len(hashes), verified_sha256=hashes,
                timing_scope="Separately measured, not expected to agree. Each stage_s is per-job "
                             "wall time, excluding process startup and IDX loading. Epoch times are "
                             "included in stage_s. Batch timing scope: see summary.json.",
                timings=timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, default=ROOT / "results")
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = compare(args.release, args.replay)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n",
                            encoding="utf-8")
    print(f"PASS: {result['matches']} array archives byte-identical; "
          f"{len(result['timings'])} job records checked excluding nondeterministic timings.")


if __name__ == "__main__":
    main()
