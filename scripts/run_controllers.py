"""Replay all policies on paired vision streams. No torch or external API needed.

Run from the project root:
  python scripts/run_controllers.py --split val
  python scripts/run_controllers.py --split test

Score inputs are read-only. All CSV rates are fractions. Missing quantities
(e.g., the onset of a shuffled stream) are empty cells, never zeroes.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.admission_metrics import align, block_counts, paired_counts, summarize
from src.controllers import past_decisions, replay_online, top_cut
from src.scenarios import make_orders, random_ranks


def sha(path):
    with path.open("rb") as infile:
        return hashlib.file_digest(infile, "sha256").hexdigest()


def assert_frozen(ledger: Path):
    for line in ledger.read_text(encoding="utf-8").splitlines():
        expected, path = line.split("  ", 1)
        if sha(ROOT / path) != expected:
            raise RuntimeError("freeze mismatch: " + path)


def load_stream(path, cfg, split):
    with np.load(path, allow_pickle=False) as buf:
        raw = {k: buf[k] for k in buf.files}
    n = len(raw["id"])
    if n != {"test": 10000, "val": 5000}[split]:
        raise ValueError(f"unexpected {split} size at {path.name}")
    if raw["conditions"].tolist() != cfg["conditions"]:
        raise ValueError("condition mismatch")
    for key in ["score", "margin", "pred"]:
        if raw[key].shape != (len(cfg["conditions"]), n):
            raise ValueError("invalid field " + key)
    if (raw["y"].shape != (n,) or np.unique(raw["id"]).size != n or
            np.unique(raw["cal_id"]).size != 5000):
        raise ValueError("invalid IDs or labels")
    if split == "val" and np.intersect1d(raw["id"], raw["cal_id"]).size:
        raise ValueError("validation/calibration ID overlap")
    for key in ["cal_score", "cal_margin"]:
        if raw[key].shape != (5000,):
            raise ValueError("wrong calibration shape")
    if (raw["pred"].min() < 0 or raw["pred"].max() > 9
            or raw["y"].min() < 0 or raw["y"].max() > 9):
        raise ValueError("invalid class ID")
    return raw


def csv_table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def time_replay(scores, cal, target, expected, cfg):
    """Median of 31 complete replays, not the distribution of service latency."""
    x = scores.astype(float, copy=False)
    q = float(top_cut(cal, target))
    out = {}
    for name in ("fixed", "lag1", "lag4", "ew", "sgd", "scan"):
        samples = []
        for rep in range(36):
            before = time.perf_counter_ns()
            cutoff, mask = replay_online(name, x, q, target, cfg)
            elapsed = time.perf_counter_ns() - before
            if rep == 0:
                np.testing.assert_array_equal(cutoff, expected[name].cutoff)
                np.testing.assert_array_equal(mask, expected[name].accepted)
            if rep >= 5:
                samples.append(elapsed / (len(x) * 1000))
        out[name] = {
            "median_us_per_block": float(np.median(samples)),
            "replay_mean_us_per_block": samples,
        }
    return {"warmup": 5, "repeats": 31, "target": target, "n_blocks": len(x),
            "block_size": x.shape[1], "policies": out,
            "scope": "CPU sequential policy and mask computation from cached scores, "
                     "excluding clean initialization, inference, decoding, metrics and I/O. "
                     "Each sample is one complete replay divided by block count."}


def run(args):
    started = time.perf_counter()
    cfg = json.loads((ROOT / "configs/controllers.json").read_text(encoding="utf-8"))
    assert_frozen(ROOT / "refine-logs/CONTROLLER_DESIGN.sha256")
    if args.split == "test":
        assert_frozen(ROOT / "refine-logs/CONTROLLER_FREEZE.sha256")
    split = args.split
    out = args.out / split
    seeds = args.seeds if args.seeds is not None else cfg["seeds"]
    orders = args.orders if args.orders is not None else cfg["orders"]
    if (len(set(seeds)) != len(seeds) or not set(seeds).issubset(cfg["seeds"])
            or not 1 <= orders <= cfg["orders"]):
        raise ValueError("unknown or duplicated model seeds / orders")
    if (seeds != cfg["seeds"] or orders != cfg["orders"]) and (
            out.resolve() == (ROOT / "results/controller" / split).resolve() or split == "test"):
        raise ValueError("Partial runs require --split val and a separate --out folder.")
    out.mkdir(exist_ok=True, parents=True)
    methods = cfg["primary"] + cfg["ablation"]
    B = cfg["block_size"]
    T = cfg["episode_blocks"] * len(cfg["conditions"]) * cfg["split_sweeps"][split]
    row_count = (len(cfg["datasets"]) * len(seeds) * orders * len(cfg["scores"])
                 * len(cfg["targets"]) * len(methods) * 2)
    width = (T * B + 7) // 8
    matrices = {k: np.empty((row_count, T), dtype=np.uint8)
                for k in ["accepted", "accepted_errors", "all_errors", "window"]}
    matrices["mask_packed"] = np.empty((row_count, width), dtype=np.uint8)
    summary, pairs = [], []
    hashes = {}
    timing = {"python": platform.python_version(), "numpy": np.__version__,
              "machine": platform.machine(), "os": platform.system(), "split": split}
    # Same draw for all fits and score functions. Assertions match origins AND views.
    n = {"val": 5000, "test": 10000}[split]
    draws = []
    for order in range(orders):
        scenes = make_orders(n, split, order, cfg)
        index = align(scenes["blocked"], scenes["interleaved"])
        draws.append((scenes, index, random_ranks(split, order, (T, B), cfg)))
    with (out / "blocks_order0.csv").open("w", encoding="utf-8", newline="") as detail:
        writer = csv.writer(detail, lineterminator="\n")
        writer.writerow(["row_id", "block", "condition", "episode_offset", "accepted",
                         "accepted_errors", "all_errors", "cutoff", "window", "scan_stat"])
        for dataset in cfg["datasets"]:
            saved_ids = None
            for seed in seeds:
                path = args.streams / f"{dataset}_s{seed}_{split}.npz"
                data = load_stream(path, cfg, split)
                hashes[path.name] = sha(path)
                if saved_ids is None:
                    saved_ids = {k: data[k] for k in ("id", "y", "cal_id")}
                for key, original in saved_ids.items():
                    np.testing.assert_array_equal(original, data[key])
                for order, (scenes, index, ranks) in enumerate(draws):
                    errors = {s: data["pred"][p.condition, p.origin] != data["y"][p.origin]
                              for s, p in scenes.items()}
                    if not np.array_equal(errors["blocked"].ravel(),
                                          errors["interleaved"].ravel()[index]):
                        raise RuntimeError("unpaired target labels")
                    all_bad = {s: err.sum(axis=1) for s, err in errors.items()}
                    for label in cfg["scores"]:
                        key = {"msp": "score", "margin": "margin"}[label]
                        cal = data["cal_" + key].astype(float)
                        score = {s: data[key][p.condition, p.origin].astype(float)
                                 for s, p in scenes.items()}
                        for c in cfg["targets"]:
                            pred = {s: past_decisions(v, cal, c, ranks, cfg)
                                    for s, v in score.items()}
                            if "benchmark" not in timing:
                                timing["benchmark"] = time_replay(
                                    score["blocked"], cal, c, pred["blocked"], cfg)
                                timing["benchmark"].update(dataset=dataset, seed=seed,
                                                           order=order, score=label,
                                                           schedule="blocked")
                            for method in methods:
                                key_fields = dict(dataset=dataset, seed=seed, split=split,
                                                  order=order, score=label, target=c, method=method)
                                blocked = pred["blocked"][method].accepted.ravel()
                                mixed = pred["interleaved"][method].accepted.ravel()[index]
                                pair = paired_counts(blocked, mixed, errors["blocked"].ravel())
                                if method == "fixed" and pair["flip_rate"] != 0:
                                    raise AssertionError("fixed policy changed admission")
                                pairs.append({**key_fields, **pair})
                                for s in cfg["schedule"]:
                                    decision = pred[s][method]
                                    counts, wrong = block_counts(decision.accepted, errors[s])
                                    entry = summarize(counts, wrong, all_bad[s], B, c,
                                                      scenes[s].episode_offset)
                                    row = len(summary)
                                    if method in ("random", "oracle") and entry["local_gap"] > 1e-12:
                                        raise AssertionError("quota control does not meet target")
                                    summary.append({**key_fields, "schedule": s, **entry, "row_id": row})
                                    matrices["accepted"][row] = counts
                                    matrices["accepted_errors"][row] = wrong
                                    matrices["all_errors"][row] = all_bad[s]
                                    matrices["window"][row] = decision.window
                                    matrices["mask_packed"][row] = np.packbits(
                                        decision.accepted.ravel(), bitorder="little")
                                    if order == 0:
                                        for t, offset in enumerate(scenes[s].episode_offset):
                                            condition = (cfg["conditions"][scenes[s].condition[t, 0]]
                                                         if offset >= 0 else "mixed")
                                            cutoff = decision.cutoff[t]
                                            writer.writerow((row, t, condition, offset, counts[t],
                                                             wrong[t], all_bad[s][t],
                                                             "" if np.isnan(cutoff) else cutoff,
                                                             decision.window[t], decision.scan_stat[t]))
                print(f"replayed {path.name}: {orders} paired orders; {len(summary)} rows", flush=True)
    if len(summary) != row_count or len(pairs) != row_count // 2:
        raise RuntimeError("unexpected matrix size")
    csv_table(out / "summary.csv", summary)
    csv_table(out / "paired.csv", pairs)
    np.savez_compressed(out / "blocks.npz", **matrices)
    audit = {
        "inputs": hashes, "controller_design": sha(ROOT / "configs/controllers.json"),
        "split": split, "orders": orders, "seeds": seeds, "rows": row_count,
        "paired_rows": len(pairs), "n_blocks": T, "block_size": B,
        "storage": "blocks.npz indexed by summary.csv zero-based row_id. "
                   "Unpack mask_packed with np.unpackbits(row, bitorder='little', count=T*B) "
                   "and reshape (T,B) for admissions in arrival order. "
                   "Recover image IDs from make_orders and score archives.",
        "outputs": {k: sha(out / k) for k in (
            "summary.csv", "paired.csv", "blocks.npz", "blocks_order0.csv")},
    }
    (out / "manifest.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    timing["wall_seconds_including_checks_and_serialization"] = time.perf_counter() - started
    (out / "timing.json").write_text(json.dumps(timing, indent=2) + "\n", encoding="utf-8")
    print(f"PASS {len(summary):,} streams, {len(pairs):,} schedule pairs, "
          f"{timing['wall_seconds_including_checks_and_serialization']:.2f} s.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--streams", type=Path, default=ROOT / "results/streams")
    parser.add_argument("--out", type=Path, default=ROOT / "results/controller")
    parser.add_argument("--orders", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    run(parser.parse_args())

