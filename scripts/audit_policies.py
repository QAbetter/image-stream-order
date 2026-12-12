"""Re-derive all released admission masks and memory lengths from raw scores.

This check deliberately does not import src.controllers or run_controllers.
It consumes the scenario generator (independently checked by audit_decisions),
but estimates empirical cutoffs by full sorts and computes suffix counts from
elementary slices. Fixed numeric design constants are repeated intentionally
to expose deviations from the registered parameterization.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scenarios import make_orders, random_ranks


def reference(x, clean, c, ranks):
    """A separate implementation of the frozen estimator family."""
    T, b = x.shape
    k = round(b * c)
    if not (b == 50 and k in (40, 45) and len(clean) == 5000):
        raise ValueError("unknown protocol")
    # All pool sizes in this design make c*M integral.
    initial = np.sort(clean)[len(clean) - round(c * len(clean))]
    cuts = np.full((9, T), initial, dtype=float)
    clock = np.arange(T)
    pool = {}
    for depth in range(1, 9):
        # Index histories by the actual decision time, not by the start
        # of a NumPy sliding window. Each observation is strictly before t.
        t = clock[depth:]
        h = x[t[:, None] - np.arange(depth, 0, -1)]
        pool[depth] = h
        cuts[depth, depth:] = np.sort(h.reshape(len(t), depth*b), axis=1)[:, depth*(b-k)]
    answer = {}
    no_history = np.zeros(T, int)
    answer["fixed"] = x >= initial, no_history
    for length in (1, 4):
        depth = np.minimum(clock, length)
        answer[f"lag{length}"] = x >= cuts[depth, clock, None], depth

    # Equivalent dyadic weights 1,2,...,2^(h-1). Compare cumulative counts
    # using integer multiplication to avoid a rounding-induced rank change.
    weighted = np.full(T, initial, dtype=float)
    for depth in range(1, 9):
        data = pool[depth] if depth == 8 else pool[depth][:1]
        x2 = data.reshape(len(data), -1)
        descending = np.argsort(x2, axis=1)[:, ::-1]
        w = 2 ** (np.arange(x2.shape[1]) // b)
        mass = w[descending].cumsum(axis=1)
        cutoff_index = (b * mass < (k * w.sum())).sum(axis=1)
        weighted[depth:depth + len(data)] = x2[
            np.arange(len(data)), descending[np.arange(len(data)), cutoff_index]]
    answer["ew"] = x >= weighted[:, None], np.minimum(clock, 8)

    for name, eta in (("sgd", .2), ("sgd_slow", .05), ("sgd_fast", .8)):
        admitted = np.zeros_like(x, dtype=bool)
        q = float(initial)
        for t in range(T):
            admitted[t] = x[t] >= q
            observed = int(admitted[t].sum()) / b
            q = max(0., min(1., q + eta * (observed - c)))
        answer[name] = admitted, no_history

    # Nested suffix checks do not touch the current scores. Count marked
    # samples directly for each suffix instead of taking a reversed cumsum.
    discrepancy = np.zeros((9, T))
    winner = np.zeros((9, T), int)
    for h in range(2, 9):
        d = pool[h] if h in (2, 4, 8) else pool[h][:1]
        time = np.arange(h, h+len(d))
        flags = d >= cuts[h, time, None, None]
        p = flags.sum((1, 2)) / (h * b)
        for ell in range(1, h):
            count = flags[:, -ell:].sum((1, 2))
            m = b * ell
            sigma = np.sqrt(m * p * (1-p) * (h*b-m) / (h*b-1))
            score = np.zeros_like(p)
            nonzero = sigma > 0
            score[nonzero] = abs(count - p*m)[nonzero] / sigma[nonzero]
            replace = score > discrepancy[h, time]
            discrepancy[h, time[replace]] = score[replace]
            winner[h, time[replace]] = ell
    for name, h, limit in (("scan", 4, 2), ("scan_z1", 4, 1), ("scan_z3", 4, 3),
                           ("scan_h2", 2, 2), ("scan_h8", 8, 2)):
        lengths = np.minimum(clock, h)
        change = discrepancy[lengths, clock] > limit
        lengths[change] = winner[lengths[change], clock[change]]
        answer[name] = x >= cuts[lengths, clock, None], lengths

    # Lexicographic (descending score, then arrival position), not thresholding.
    rank = np.lexsort((np.broadcast_to(np.arange(b), x.shape), -x), axis=1)
    best = np.argsort(rank, axis=1) < k
    answer["oracle"] = best, no_history
    answer["random"] = ranks < k, no_history
    return answer


def audit(results: Path, split: str):
    folder = results / "controller" / split
    cfg = json.loads((ROOT / "configs/controllers.json").read_text(encoding="utf-8"))
    group = defaultdict(dict)
    with (folder / "summary.csv").open(encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            key = (row["dataset"], int(row["seed"]), int(row["order"]), row["schedule"],
                   row["score"], float(row["target"]))
            if i != int(row["row_id"]) or row["method"] in group[key] or row["split"] != split:
                raise ValueError("unexpected row identity")
            group[key][row["method"]] = i
    if len(group) != 1920:
        raise ValueError("incomplete experiment")
    with np.load(folder / "blocks.npz", allow_pickle=False) as table:
        masks = table["mask_packed"]
        windows = table["window"]
    T = 196 if split == "test" else 98
    n = 10000 if split == "test" else 5000
    orders = {j: make_orders(n, split, j, cfg) for j in range(24)}
    ranks = {j: random_ranks(split, j, (T, 50), cfg) for j in range(24)}
    streams = 0
    views = {}
    for (ds, seed, order, schedule, score, target), lookup in group.items():
        if (ds, seed) not in views:
            with np.load(results / "streams" / f"{ds}_s{seed}_{split}.npz", allow_pickle=False) as arr:
                views[ds, seed] = {k: arr[k].astype(float) for k in
                                   ("score", "margin", "cal_score", "cal_margin")}
        token = orders[order][schedule]
        key = {"msp": "score", "margin": "margin"}[score]
        x = views[ds, seed][key][token.condition, token.origin]
        recomputed = reference(x, views[ds, seed]["cal_"+key], target, ranks[order])
        if set(recomputed) != set(lookup):
            raise RuntimeError("incomplete policy list")
        for name, (mask, lengths) in recomputed.items():
            row = lookup[name]
            if not np.array_equal(np.packbits(mask.ravel(), bitorder="little"), masks[row]):
                raise RuntimeError(f"admission discrepancy for {name} row {row}")
            if not np.array_equal(lengths, windows[row]):
                raise RuntimeError(f"memory discrepancy for {name} row {row}")
            streams += 1
    return {"split": split, "status": "passed", "streams": streams,
            "methods": 14, "decision_positions": streams * T * 50,
            "window_entries": streams * T, "shared_input": "src.scenarios",
            "controller_manifest_sha256":
                hashlib.sha256((folder / "manifest.json").read_bytes()).hexdigest(),
            "audit_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    cli.add_argument("--split", choices=["val", "test"], required=True)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    result = audit(args.results, args.split)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result))
