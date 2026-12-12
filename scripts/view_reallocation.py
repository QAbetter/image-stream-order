"""Rebuild the 14 held-out policies directly from the archived test scores.

From the repository root:
    python scripts/view_reallocation.py > view_reallocation.csv

The CSV is an exploratory reviewer diagnostic, not an additional primary
test. All rates are computed *within* the named assigned view. This script
does not import the experiment code, refit the CNNs or alter source results.
It expects exactly the published test design, not arbitrary configurations.
"""
import csv
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "results"
DATA = ROOT / "controller" / "test"
VIEWS = ("clean", "noise1", "noise2", "blur1", "blur2", "translate1", "translate2")
PRIMARY = ("fixed", "lag1", "lag4", "ew", "sgd", "scan", "random", "oracle")
DATASETS = ("mnist", "fashion")
BLOCK, STEPS, SIZE, SEED = 50, 196, 10_000, 20261212


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def rowkey(r):
    return r["dataset"], int(r["seed"]), int(r["order"]), r["score"], float(r["target"])


def orders(draw):
    """Encode the selected view and row number in a single integer."""
    def rng(*key):
        return np.random.default_rng([SEED, 1, *key])

    ids = rng(0).permutation(SIZE)[:9800].reshape(7, 1400)
    p, q = rng(1, draw), rng(2, draw)
    pools = np.stack([p.permutation(v) for v in ids]).reshape(7, 4, 350)
    blocked, shuffled = [], []
    last = -1
    for j in range(4):
        sequence = p.permutation(7)
        while sequence[0] == last:
            sequence = p.permutation(7)
        last = sequence[-1]
        tokens = (pools[sequence, j] + SIZE * sequence[:, None]).reshape(-1)
        blocked.append(tokens)
        shuffled.append(q.permutation(tokens))
    rank = rng(3, draw).permuted(np.tile(np.arange(BLOCK), (STEPS, 1)), axis=-1)
    b, u = [np.concatenate(v).reshape(STEPS, BLOCK) for v in (blocked, shuffled)]
    ix = np.argsort(u.ravel())[np.argsort(np.argsort(b.ravel()))]
    np.testing.assert_array_equal(u.ravel()[ix], b.ravel())
    assert len(np.unique(b % SIZE)) == 9800
    return b, u, ix, rank


def calculate(x, cal, target, positional_rank):
    """Sort historical scores; use integer weights for the dyadic EW rule."""
    masks = {}
    n = round(target * BLOCK)
    prior = float(np.sort(cal)[-round(len(cal) * target)])
    masks["fixed"] = x >= prior
    masks["random"] = positional_rank < n
    kth = np.sort(x, axis=1)[:, -n, None]
    quota_left = n - (x > kth).sum(axis=1, keepdims=True)
    masks["oracle"] = (x > kth) | ((x == kth) & ((x == kth).cumsum(axis=1) <= quota_left))

    for name, eta in [("sgd", .2), ("sgd_slow", .05), ("sgd_fast", .8)]:
        a = np.zeros_like(x, dtype=bool)
        cut = prior
        for j, block in enumerate(x):
            a[j] = block >= cut
            cut = max(0., min(1., cut + eta * (float(a[j].sum()) / BLOCK - target)))
        masks[name] = a

    # Row h stores decisions with exactly h past blocks. Column 0 uses the
    # clean prior; later columns use short warm-up histories where necessary.
    cuts = np.full((9, STEPS), prior)
    ew = cuts[0].copy()
    peak = np.zeros((9, STEPS))
    best = np.zeros((9, STEPS), dtype=int)
    for h in range(1, 9):
        # Recently completed blocks first. No padding or current-block scores.
        hist = np.concatenate([x[h-j:STEPS-j] for j in range(1, h+1)], axis=1)
        cuts[h, h:] = np.sort(hist, axis=1)[:, -n*h]
        sel = hist if h == 8 else hist[:1]
        order = np.argsort(-sel, axis=1)
        cumulative = np.cumsum(2**(h-1-order//BLOCK), axis=1)
        idx = np.argmax(cumulative >= n*(2**h-1), axis=1)
        ew[h:h+len(sel)] = sel[np.arange(len(sel)), order[np.arange(len(sel)), idx]]
        if h == 1:
            continue
        hits = (hist >= cuts[h, h:, None]).reshape(-1, h, BLOCK).sum(axis=2)
        size = h * BLOCK
        p = hits.sum(axis=1) / size
        for j in range(1, h):
            # Increasing suffix length + strict improvement keeps the shortest
            # suffix in an exact tie. A zero-variance count has no discrepancy.
            count = BLOCK * j
            var = count * p * (1-p) * (size-count) / (size-1)
            delta = np.abs(hits[:, :j].sum(axis=1) - p*count)
            z = delta / np.sqrt(np.where(var > 0, var, 1.))
            change = z > peak[h, h:]
            best[h, h:][change] = j
            peak[h, h:][change] = z[change]

    ticks = np.arange(STEPS)
    for h in (1, 4):
        masks["lag" + str(h)] = x >= cuts[np.minimum(h, ticks), ticks, None]
    masks["ew"] = x >= ew[:, None]
    selected = {}
    variants = [("scan", 4, 2), ("scan_z1", 4, 1), ("scan_z3", 4, 3),
                ("scan_h2", 2, 2), ("scan_h8", 8, 2)]
    for name, maximum, level in variants:
        cap = np.minimum(maximum, ticks)
        win = np.where(peak[cap, ticks] > level, best[cap, ticks], cap)
        masks[name] = x >= cuts[win, ticks, None]
        selected[name] = win
    return masks, selected


def write_views(totals):
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["dataset", "method", "assigned_view", "arrivals", "flips",
                  "blocked_minus_interleaved_admissions", "blocked_minus_interleaved_errors",
                  "flip_percent", "delta_coverage_pp", "delta_wrong_per_100"])
    for ds in ("both", *DATASETS):
        for method in PRIMARY:
            matrix = (sum(totals[d, method] for d in DATASETS)
                      if ds == "both" else totals[ds, method])
            for view, row in zip(VIEWS, matrix):
                assert row[0] == (960 if ds == "both" else 480) * 1400
                out.writerow([ds, method, view, *row,
                              *(f"{100*v/row[0]:.9f}" for v in row[1:])])


def main():
    if not __debug__:
        raise RuntimeError("Run without -O so that all assertions are enabled.")
    ix = {rowkey(r)+(r["schedule"], r["method"]): int(r["row_id"])
          for r in rows(DATA / "summary.csv")}
    intact = {rowkey(r)+(r["method"],): int(r["flip_count"])
              for r in rows(ROOT / "analysis" / "whole_block_control.csv")}
    assert len(ix) == 26880 and len(intact) == 1280
    with np.load(DATA / "blocks.npz") as z:
        archived, windows = z["mask_packed"], z["window"]
    totals = defaultdict(lambda: np.zeros((7, 4), dtype=np.int64))
    checked = whole_n = scan_n = 0
    schedules = [orders(d) for d in range(24)]
    for ds, seed in product(DATASETS, range(5)):
        with np.load(ROOT / "streams" / f"{ds}_s{seed}_test.npz") as z:
            data = {k: z[k] for k in z.files}
        assert list(data["conditions"]) == list(VIEWS)
        for draw, (bf, uf, align, rank) in enumerate(schedules):
            view = bf.ravel() // SIZE
            wrong = data["pred"].ravel()[bf.ravel()] != data["y"][bf.ravel() % SIZE]
            for key, target in product(("msp", "margin"), (.8, .9)):
                raw = "score" if key == "msp" else "margin"
                cal = data["cal_" + raw].astype(float)
                base = (ds, seed, draw, key, target)
                sets = []
                for layout, order in [("blocked", bf), ("interleaved", uf)]:
                    x = data[raw].ravel()[order].astype(float)
                    masks, lengths = calculate(x, cal, target, rank)
                    for method, mask in masks.items():
                        coord = ix[base+(layout, method)]
                        packed = np.packbits(mask, bitorder="little")
                        if not np.array_equal(packed, archived[coord]):
                            raise RuntimeError((base, layout, method, "mask"))
                        if method in lengths:
                            if not np.array_equal(lengths[method], windows[coord]):
                                raise RuntimeError((base, layout, method, "window"))
                            scan_n += 1
                        checked += 1
                    sets.append(masks)
                if draw < 4:
                    perm_rng = np.random.default_rng([SEED, 0xB10C, draw])
                    perm = np.hstack([perm_rng.permutation(49)+49*i for i in range(4)])
                    x = data[raw].ravel()[bf[perm]].astype(float)
                    moved, _ = calculate(x, cal, target, rank)
                    for method in PRIMARY:
                        changed = np.count_nonzero(sets[0][method][perm] != moved[method])
                        assert intact[base+(method,)] == changed, (base, method)
                        whole_n += 1
                for method in PRIMARY:
                    b = sets[0][method].ravel()
                    u = sets[1][method].ravel()[align]
                    d = b.astype(int) - u.astype(int)
                    for f, weight in enumerate([None, b != u, d, d * wrong]):
                        bins = np.bincount(view, weights=weight, minlength=7)
                        totals[ds, method][:, f] += bins.astype(np.int64)
    assert (checked, scan_n, whole_n) == (26880, 9600, 1280)
    write_views(totals)
    print(f"PASS: {checked} policy masks ({checked*BLOCK*STEPS} bits), "
          f"{scan_n} scan-family window sequences ({scan_n*STEPS} blocks), "
          f"{whole_n} intact-block flip counts.", file=sys.stderr)


if __name__ == "__main__":
    main()
