"""Independent numerical audit of the released benchmark, not a training job.

No project modules are imported. Recreate all origin/view assignments and
thresholds from the saved confidences, verify the entire bit-packed archive
and all rate denominators, and recompute the primary order-level contrasts.
With --cache, verify the original IDX files, splits and view pixels, and run
a separate NumPy (float64 patch matrices) forward check on spaced source rows.

    python tests/audit_release.py --split test --cache data/idx
    python tests/audit_release.py --split val --cache data/idx
    python tests/audit_release.py --split tables
    python tests/audit_release.py --split latex

Expected values are deliberately specific to the published frozen protocol.
Use the untouched release as the default --results directory. No downloads.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import math
import os
import re
import subprocess
import tempfile
import zipfile
from pathlib import Path
import struct
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import softmax
from scipy.stats import t
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
DATA = ["mnist", "fashion"]
VIEWS = ["clean", "noise1", "noise2", "blur1", "blur2", "translate1", "translate2"]
PRIMARY = ["fixed", "lag1", "lag4", "ew", "sgd", "scan", "random", "oracle"]
SENS = ["scan_z1", "scan_z3", "scan_h2", "scan_h8", "sgd_fast", "sgd_slow"]
SCHEDULES = ["blocked", "interleaved"]
KEY = ["dataset", "seed", "order", "score", "target", "method"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def raw_sha(a):
    return hashlib.sha256(a.tobytes()).hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def eq(x, y):
    np.testing.assert_array_equal(x, y)


def close(x, y):
    np.testing.assert_allclose(x, y, atol=3e-12, rtol=2e-12, equal_nan=True)


def verify_ledger(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, fname = line.split("  ", 1)
        assert digest(ROOT / fname) == expected, fname


def load_idx(cache, name, test):
    cfg = read(ROOT / "configs/vision.json")["sources"][name]["sha256"]
    n, prefix = (10000, "t10k") if test else (60000, "train")
    a = []
    for suffix, dims in [("images-idx3-ubyte", (2051, n, 28, 28)),
                         ("labels-idx1-ubyte", (2049, n))]:
        file = cache / name / f"{prefix}-{suffix}.gz"
        assert digest(file) == cfg[file.name]
        raw = gzip.decompress(file.read_bytes())
        assert struct.unpack_from(">" + len(dims) * "I", raw) == dims
        a.append(np.frombuffer(raw, dtype=np.uint8, offset=4 * len(dims)).reshape(dims[1:]))
    return a


def regenerate(x, name, split):
    """Make paired transformations independently, including padding and truncation."""
    x = x.astype("f4") / 255
    seed = [215289, DATA.index(name), 1 if split == "val" else 2]
    yield x
    noise = np.random.default_rng(seed + [0]).standard_normal(x.shape, dtype=np.float32)
    for sd in (0.15, 0.35):
        yield (x + sd * noise).clip(0, 1)
    for sd in (1., 2.):
        yield gaussian_filter1d(gaussian_filter1d(x, sd, axis=1), sd, axis=2)
    dirs = np.random.default_rng(seed + [2]).integers(4, size=len(x))
    for d in (2, 5):
        z = np.empty_like(x)
        for i, (dy, dx) in enumerate(((d, 0), (-d, 0), (0, d), (0, -d))):
            at = dirs == i
            pad = np.pad(x[at], ((0, 0), (d, d), (d, d)))
            z[at] = pad[:, d-dy:d-dy+28, d-dx:d-dx+28]
        yield z


def forward(x, w):
    a = x.astype(float)[:, None]
    for layer, p in (("0", 2), ("2", 1)):
        k = 2 * p + 1
        padded = np.pad(a, ((0, 0), (0, 0), (p, p), (p, p)))
        patches = np.lib.stride_tricks.sliding_window_view(padded, (k, k), axis=(2, 3))
        patches = patches[:, :, ::2, ::2].transpose(0, 2, 3, 1, 4, 5)
        out = patches.reshape(*patches.shape[:3], -1) @ w[layer+".weight"].reshape(
            len(w[layer+".bias"]), -1).T + w[layer+".bias"]
        a = np.maximum(out, 0.).transpose(0, 3, 1, 2)
    a = np.maximum(0., a.reshape(len(a), -1) @ w["5.weight"].T + w["5.bias"])
    a = softmax(a @ w["7.weight"].T + w["7.bias"], axis=1)
    top = np.sort(a, axis=1)[:, -2:]
    return top[:, 1], top[:, 1] - top[:, 0], a.argmax(axis=1)


def verify_scores(root, name, split, cache):
    parts_path = root / "vision" / f"{name}_split.npz"
    parts = arrays(parts_path)
    eq(np.sort(np.concatenate(list(parts.values()))), np.arange(60000))
    assert [len(parts[k]) for k in ("train", "cal", "val")] == [50000, 5000, 5000]
    ids = parts["val"] if split == "val" else np.arange(10000, dtype=np.int32)
    report = {"n_rows": len(ids), "n_models": 5, "source_idx_checked": cache is not None}
    if cache is not None:
        x, y = load_idx(cache, name, False)
        train, reserve = train_test_split(np.arange(60000, dtype=np.int32), stratify=y,
                                          random_state=73109, test_size=10000)
        cal, val = train_test_split(reserve, stratify=y[reserve], random_state=73110, test_size=5000)
        for key, a in zip(("train", "cal", "val"), (train, cal, val)):
            eq(a, parts[key])
        groups = {k: x[arr] for k, arr in parts.items()}
        y0 = y[val]
        if split == "test":
            groups["test"], y0 = load_idx(cache, name, True)
        seen = {k: set(im.tobytes() for im in images) for k, images in groups.items()}
        report["repeated_pixels_within"] = {k: len(groups[k])-len(v) for k, v in seen.items()}
        report["shared_pixels_across"] = {a + "_" + b: len(seen[a] & seen[b])
                                           for a, b in itertools.combinations(seen, 2)}
        pick = np.linspace(0, len(ids) - 1, 64, dtype=int)
        prior_pick = np.linspace(0, len(cal) - 1, 64, dtype=int)
        views, hashes = [], []
        for arr in regenerate(groups[split], name, split):
            views.append(arr[pick])
            hashes.append(raw_sha(arr))
        worst = 0.
    records = []
    for seed in range(5):
        tag = f"{name}_s{seed}"
        log = read(root / "vision" / f"{tag}_{split}.json")
        dev = read(root / "vision" / f"{tag}_val.json")
        src = root / "streams" / f"{tag}_{split}.npz"
        weights = root / "weights" / f"{tag}.npz"
        assert log["status"] == dev["status"] == "complete"
        assert log["stage"] == split and log["dataset"] == name and log["seed"] == seed
        assert dev["train_n"] == 50000 and len(dev["history"]) == 4
        assert dev["train_id_sha256"] == raw_sha(parts["train"])
        assert dev["output_sha256"]["weights"] == digest(weights)
        assert log["output_sha256"] == dict(weights=digest(weights), scores=digest(src),
                                             ids=digest(parts_path))
        for f in ["configs/vision.json", "src/vision_streams.py", "scripts/build_scores.py"]:
            assert log["input_sha256"][Path(f).name] == digest(ROOT / f)
        raw = arrays(src)
        eq(raw["id"], ids)
        eq(raw["cal_id"], parts["cal"])
        eq(raw["conditions"], VIEWS)
        if records:
            eq(records[0]["y"], raw["y"])
        assert log["label_sha256"] == raw_sha(raw["y"]) and log["id_sha256"] == raw_sha(ids)
        if split == "test":
            val_scores = arrays(root / "streams" / f"{tag}_val.npz")
            for field in ("cal_id", "cal_score", "cal_margin"):
                eq(raw[field], val_scores[field])
        if cache is not None:
            eq(raw["y"], y0)
            w = arrays(weights)
            assert sum(a.size for a in w.values()) == log["parameters"] == 39546
            q, m, _ = forward(groups["cal"][prior_pick].astype("f4") / 255, w)
            worst = max(worst, abs(q-raw["cal_score"][prior_pick]).max(),
                        abs(m-raw["cal_margin"][prior_pick]).max())
        assert raw["score"].shape == raw["margin"].shape == raw["pred"].shape == (7, len(ids))
        assert np.all((raw["margin"] >= 0) & (raw["margin"] <= raw["score"]) &
                      (raw["score"] <= 1) & (raw["pred"] <= 9))
        for j, cond in enumerate(VIEWS):
            info = log["condition_metrics"][cond]
            correct = np.count_nonzero(raw["pred"][j] == raw["y"])
            assert correct == info["n_correct"] and info["n"] == len(ids)
            close(correct / len(ids), info["accuracy"])
            close(raw["score"][j].astype(float).mean(), info["mean_msp"])
            if cache is not None:
                assert info["view_sha256"] == hashes[j]
                q, m, pred = forward(views[j], w)
                eq(pred, raw["pred"][j, pick])
                worst = max(worst, abs(q-raw["score"][j, pick]).max(),
                            abs(m-raw["margin"][j, pick]).max())
        records.append(raw)
    if cache is not None:
        assert worst < 1e-5
        report.update(n_numpy_prediction_checks=64 * 7 * 5, n_numpy_prior_checks=64 * 5,
                      max_numpy_abs_error=float(worst))
    return records, report


def schedules(split):
    """Represent scenes as single tokens: 7 * source row + view index."""
    n = {"val": 5000, "test": 10000}[split]
    sweeps = n // 2450
    base = [20261212, int(split == "test")]
    pool = np.random.default_rng(base + [0]).permutation(n)[:2450*sweeps].reshape(7, -1)
    tokens = 7 * pool + np.arange(7)[:, None]
    streams, ranks = [], []
    for order in range(24):
        order_rng = np.random.default_rng(base + [1, order])
        inter = np.random.default_rng(base + [2, order])
        bag = [order_rng.permutation(a) for a in tokens]
        blocked, shuffled = [], []
        last = None
        for s in range(sweeps):
            seq = order_rng.permutation(7)
            while seq[0] == last:
                seq = order_rng.permutation(7)
            last = seq[-1]
            chunk = np.concatenate([bag[v][s*350:(s+1)*350] for v in seq])
            blocked.extend(chunk)
            shuffled.extend(inter.permutation(chunk))
        for seq in (blocked, shuffled):
            eq(np.sort(seq), np.sort(tokens.ravel()))
            assert len(np.unique(np.array(seq) // 7)) == 2450 * sweeps
            streams.append(seq)
        rng = np.random.default_rng(base + [3, order])
        r = np.array([rng.permutation(50) for _ in range(49*sweeps)])
        ranks += [r, r]
    q = np.array(streams).reshape(48, 49*sweeps, 50)
    a = q[::2, :, 0] % 7
    eq((a == np.roll(a, 1, axis=1))[:, 1:],
       np.broadcast_to(np.arange(1, a.shape[1]) % 7 != 0, a[:, 1:].shape))
    assert np.all(q[::2] % 7 == a[..., None])
    assert len(set(row.tobytes() for row in q)) == 48
    return q // 7, q % 7, np.array(ranks)


def policies(x, cal, c, random, tie_report):
    """Alternate sort-based reference, with integer ranks and integer EW weights.

    Histories are grown one past block at a time (never read x[:, t] to set
    threshold t). Semantics are for these two targets and blocks of 50 only.
    """
    R, T, B = x.shape
    k = round(c*B)
    prior = sorted(cal, reverse=True)[round(c*len(cal))-1]
    q = np.full((R, T), float(prior))
    zero = np.zeros((R, T), dtype=int)
    yield "fixed", x >= q[..., None], q, zero, zero
    for label, gain in (("sgd", .2), ("sgd_fast", .8), ("sgd_slow", .05)):
        old = q.copy()
        for t0 in range(T-1):
            rate = (x[:, t0] >= old[:, t0, None]).mean(axis=-1)
            old[:, t0+1] = np.clip(old[:, t0] + gain*(rate-c), 0, 1)
        yield label, x >= old[..., None], old, zero, zero
    yield "random", random < k, np.full_like(q, np.nan), zero, zero
    top = np.zeros_like(x, dtype=bool)
    np.put_along_axis(top, np.argsort(-x, axis=-1, kind="stable")[:, :, :k], True, axis=2)
    yield "oracle", top, np.full_like(q, np.nan), zero, zero
    quantile = np.repeat(q[None, :, :], 9, axis=0)
    best = np.zeros_like(quantile, dtype=int)
    zmax = np.zeros_like(quantile)
    ref_best = np.zeros_like(best)
    exact_num, exact_den = np.zeros_like(best), np.ones_like(best)
    weighted = q.copy()
    for h in range(1, 9):
        # At most eight prior blocks, ordered from oldest to newest.
        hist = np.stack([x[:, h-lag:T-lag] for lag in range(h, 0, -1)], axis=2)
        values = hist.reshape(R, T-h, h*B)
        quantile[h, :, h:] = np.sort(values, axis=-1)[:, :, -k*h]
        end = 1 if h < 8 else T-h
        v = values[:, :end]
        order = np.argsort(-v, axis=-1)
        mass = np.repeat(2**np.arange(h), B)[order].cumsum(axis=-1)
        crossed = (mass < k*(2**h - 1)).sum(axis=-1)
        ids = np.take_along_axis(order, crossed[..., None], axis=-1)
        weighted[:, h:h+end] = np.take_along_axis(v, ids, axis=-1)[..., 0]
        if h == 1:
            continue
        marks = (hist >= quantile[h, :, h:, None, None]).sum(axis=-1)
        K, M = marks.sum(axis=-1), h*B
        p = K / M
        candidate = np.zeros_like(p)
        rational = np.zeros_like(K)
        den = np.ones_like(K)
        for j in range(1, h):
            m = j*B
            a = marks[:, :, -j:].sum(axis=-1)
            sd = np.sqrt(m*p*(1-p)*(M-m)/(M-1))
            z = abs(a - m*p) / np.where(sd == 0, np.inf, sd)
            best[h, :, h:][z > candidate] = j
            np.maximum(candidate, z, out=candidate)
            # Compare exact rational squares to diagnose mathematical vs
            # machine ties. The frozen implementation compares float64 z.
            num, d = (a*M - m*K)**2, m*(M-m)
            better = num*den > rational*d
            ref_best[h, :, h:][better] = j
            rational[better], den[better] = num[better], d
        zmax[h, :, h:] = candidate
        exact_num[h, :, h:] = rational*(M-1)
        exact_den[h, :, h:] = den*K*(M-K)
    tick = np.broadcast_to(np.arange(T), q.shape)
    ii = np.arange(R)[:, None]
    yield "ew", x >= weighted[..., None], weighted, np.minimum(8, tick), zero
    for name, horizon, level in (("lag1", 1, None), ("lag4", 4, None), ("scan", 4, 2),
                                 ("scan_z1", 4, 1), ("scan_z3", 4, 3),
                                 ("scan_h2", 2, 2), ("scan_h8", 8, 2)):
        win = np.minimum(tick, horizon)
        stat = zero
        if level is not None:
            stat = zmax[win, ii, tick]
            trigger = stat > level
            exact_trigger = exact_num[win, ii, tick] > level**2 * exact_den[win, ii, tick]
            rational = np.where(exact_trigger, ref_best[win, ii, tick], win)
            win = np.where(trigger, best[win, ii, tick], win)
            if tie_report is not None:
                exact_mask = x >= quantile[rational, ii, tick][..., None]
                actual = x >= quantile[win, ii, tick][..., None]
                for side, layout in enumerate(SCHEDULES):
                    data = tie_report[name][layout]
                    data["n_blocks"] += int(win[side::2].size)
                    data["n_trigger_changes"] += int(np.count_nonzero(
                        exact_trigger[side::2] != trigger[side::2]))
                    data["n_window_changes"] += int(np.count_nonzero(
                        win[side::2] != rational[side::2]))
                    delta = abs(exact_mask[side::2].sum(-1)-k) - abs(actual[side::2].sum(-1)-k)
                    data["abs_gap_count_delta"] += int(delta.sum())
                    data["n_mask_flips"] += int(np.count_nonzero(
                        exact_mask[side::2] != actual[side::2]))
        cutoff = quantile[win, ii, tick]
        yield name, x >= cutoff[..., None], cutoff, win, stat


def tie_ledger():
    return {m: {s: dict(n_blocks=0, n_trigger_changes=0, n_window_changes=0,
                        n_mask_flips=0, abs_gap_count_delta=0) for s in SCHEDULES}
            for m in PRIMARY+SENS if "scan" in m}


@lru_cache(None)
def shuffle_gap(K, k):
    # Exact integer sums before final division. No block-independence assumption.
    return sum(abs(n-k)*math.comb(K, n)*math.comb(2450-K, 50-n)
               for n in range(51))/(50*math.comb(2450, 50))


def check_rows(frame, **columns):
    for key, y in columns.items():
        try:
            close(frame[key].to_numpy(), y)
        except AssertionError as error:
            raise AssertionError(f"Mismatch in {key}") from error


def block_rates(mask, wrong, k, summary, stored, window):
    count = mask.sum(axis=2)
    errors = (mask & wrong).sum(axis=2)
    all_wrong = wrong.sum(axis=2)
    for field, x in (("accepted", count), ("accepted_errors", errors),
                     ("all_errors", all_wrong), ("window", window),
                     ("mask_packed", np.packbits(mask.reshape(len(mask), -1), axis=1,
                                                bitorder="little"))):
        eq(stored[field][summary.row_id.to_numpy()], x)
    delta = count - k
    absolute = abs(delta)
    n, m = mask.shape[1]*50, count.sum(axis=1)
    misses = errors.sum(axis=1)
    assert np.all(m > 0)  # Actual benchmark, not a convention for empty sets.
    glob = abs(delta.sum(axis=1)) / n
    local = absolute.sum(axis=1) / n
    onset = np.full(len(mask), np.nan)
    later = onset.copy()
    onset[::2] = absolute[::2, 7::7].mean(axis=1) / 50
    later[::2] = absolute[::2].reshape(len(onset)//2, -1, 7)[:, :, 1:].mean((1, 2)) / 50
    check_rows(summary, n_blocks=mask.shape[1], block_size=50, n=n, accepted=m,
               all_errors=all_wrong.sum(1), accepted_errors=misses, coverage=m/n,
               risk=misses/m, wrong_admission_rate=misses/n, signed_gap=delta.sum(1)/n,
               local_gap=local, global_gap=glob, cancellation=local-glob,
               excess=delta.clip(min=0).sum(1)/n, deficit=(-delta).clip(min=0).sum(1)/n,
               onset_gap=onset, steady_gap=later)


def compare_pair(mask, wrong, to_b, to_i, k, pair, moved, name):
    b, i = (mask[j::2].reshape(24, -1) for j in range(2))
    z = np.take_along_axis(i, to_b, 1)
    e = wrong[::2].reshape(24, -1)
    eq(e, np.take_along_axis(wrong[1::2].reshape(24, -1), to_b, 1))
    n = b.shape[1]
    if name == "fixed":
        eq(b, z)
    for field, selected in [("both", b & z), ("blocked_only", b & ~z),
                            ("interleaved_only", z & ~b), ("neither", ~z & ~b)]:
        eq(pair[field].to_numpy(), selected.sum(1))
        eq(pair["errors_"+field].to_numpy(), (selected & e).sum(1))
    check_rows(pair, n=n, flip_rate=(b != z).mean(1),
               jaccard=(b & z).sum(1)/(b | z).sum(1))
    if moved is not None:
        def gap(a):
            return abs(a.reshape(24, -1, 50).sum(2)-k).sum(1)/n
        bb, bi, ib, ii = gap(b), gap(z), gap(np.take_along_axis(b, to_i, 1)), gap(i)
        expected = np.full(24, np.nan)
        if name == "fixed":
            expected = np.array([np.mean([shuffle_gap(int(K), k) for K in row])
                                 for row in b.reshape(24, -1, 2450).sum(2)])
        check_rows(moved, BB=bb, BI=bi, IB=ib, II=ii, total=bb-ii,
                   grouping_B=bb-ib, grouping_I=bi-ii, mask_B=bb-bi, mask_I=ib-ii,
                   grouping=(bb+bi-ib-ii)/2, mask=(bb+ib-bi-ii)/2, expected_fixed=expected)


def check_whole_blocks(x, cal, c, ranks, wrong, orig, table):
    perms = []
    for order in range(4):
        g = np.random.default_rng([20261212, 0xB10C, order])
        perms.append(np.concatenate([j+g.permutation(49) for j in range(0, 196, 49)]))
    perm = np.asarray(perms)
    moved = np.take_along_axis(x[:8:2], perm[:, :, None], 1)
    e = wrong[:8:2]
    for method, m, *_ in policies(moved, cal, c, ranks[:8:2], None):
        if method not in PRIMARY:
            continue
        a = orig[method]
        z = np.take_along_axis(m, np.argsort(perm)[:, :, None], 1)
        delta = (a != z).sum((1, 2))
        sub = table.loc[table.method == method].sort_values("order")
        eq(sub.order.to_numpy(), np.arange(4))
        check_rows(sub, n=9800, flip_count=delta, flip_rate=delta/9800)
        for label, mask in (("original", a), ("shuffled", z)):
            check_rows(sub, **{label+"_local_gap": abs(mask.mean(2)-c).mean(1),
                               label+"_coverage": mask.mean((1, 2)),
                               label+"_risk": (mask & e).sum((1, 2))/mask.sum((1, 2))})


def illustrative_case(out, name, x, raw, ids, cond, m, cutoff, to_b, wrong, detail):
    frame = pd.read_csv(out / "case_ids.csv")
    row = frame.loc[frame.dataset == name]
    assert len(row) == 1
    assert row.method.iloc[0] == "scan" and row.score.iloc[0] == "msp"
    assert row["view"].iloc[0] == "translate2"
    b = int(np.flatnonzero(cond[0, :, 0] == 6)[0])
    ok = m[0] & wrong[0]
    only = ok & ~m[1].ravel()[to_b[0]].reshape(ok.shape)
    j = b*50 + np.flatnonzero(only[b:b+7])[0]
    u = to_b[0, j]
    origin = ids[0].ravel()[j]
    check_rows(row, seed=0, order=0, target=.9, id=raw["id"][origin],
               label=raw["y"][origin], prediction=raw["pred"][6, origin],
               msp=x[0].ravel()[j], blocked_block=j//50, blocked_position=j%50,
               interleaved_block=u//50, interleaved_position=u%50, blocked_accept=1,
               interleaved_accept=0, blocked_cutoff=cutoff[0, j//50],
               interleaved_cutoff=cutoff[1, u//50], episode_start=b,
               episode_wrong_admissions=ok[b:b+7].sum(), episode_admissions=m[0,b:b+7].sum(),
               episode_wrong_b_only=only[b:b+7].sum())
    example = pd.read_csv(out / "case_blocks.csv")
    selected = example.loc[example.dataset == name]
    eq(selected.block.to_numpy(), np.arange(b, b+7))
    assert (selected.condition == "translate2").all()
    for key in ("row_id", "episode_offset", "accepted", "accepted_errors", "all_errors",
                "cutoff", "window", "scan_stat"):
        close(selected[key].to_numpy(), detail[key].to_numpy()[b:b+7])


def check_tables(out, full, paired):
    """Rebuild every value in the stratum, sensitivity, and churn summaries."""
    d = full.assign(full_error=full.all_errors/full.n)
    f = paired.copy()
    f["signed_change"] = (f.blocked_only-f.interleaved_only)/f.n
    f["absolute_change"] = abs(f.signed_change)
    f["wrong_change"] = (f.errors_blocked_only-f.errors_interleaved_only)/f.n
    f["volume"] = f.signed_change*f.filter(regex="^errors_").sum(axis=1)/f.n
    f["reallocation"] = f.wrong_change - f.volume
    for col in ("blocked_only", "interleaved_only"):
        f[col+"_rate"] = f[col]/f.n
        f["error_rate_"+col] = f["errors_"+col]/f[col].replace(0, np.nan)
    total = 0
    for stem, raw, keys in [("main", d, ["method", "schedule"]), ("flips", f, ["method"])]:
        for label, groups in [("", []), ("by_dataset", ["dataset"]), ("by_score", ["score"]),
                              ("by_target", ["target"]), ("by_seed", ["seed"]),
                              ("strata", ["dataset", "target", "score"])]:
            file = (stem if not label else label if stem == "main" else stem+"_"+label) + ".csv"
            cols = keys + groups
            tested = pd.read_csv(out / file).set_index(cols).sort_index()
            g = raw.groupby(cols)
            counts = g.size().sort_index()
            assert tested.index.equals(counts.index)
            eq(tested.n_streams.to_numpy(), counts.to_numpy())
            for suffix, operation in [("_mean", "mean"), ("_total", "sum"), ("_defined", "count"),
                                      ("_sd", "std")]:
                fields = [c for c in tested.columns if c.endswith(suffix)]
                if not fields:
                    continue
                names = [c[:-len(suffix)] for c in fields]
                if operation == "std":
                    fit = raw.groupby(cols+["seed"])[names].mean().reset_index()
                    assert (fit.groupby(cols).size() == 5).all()
                    expected = fit.groupby(cols)[names].agg(lambda a: a.std(ddof=1))
                else:
                    expected = g[names].agg(operation)
                close(tested[fields].to_numpy(), expected.sort_index().to_numpy())
            total += tested.size
    return total


def check_contrasts(out, full):
    tested = pd.read_csv(out / "comparisons.csv")
    draws = pd.read_csv(out / "order_deltas.csv")
    deltas = pd.read_csv(out / "paired_deltas.csv")
    assert len(tested) == 4 and len(draws) == 96 and len(deltas) == 3840
    report = []
    for schedule, baseline in itertools.product(SCHEDULES, ("lag1", "lag4")):
        def lookup(table):
            return table.loc[(table.schedule == schedule) & (table.baseline == baseline)]
        d = full.loc[full.schedule == schedule].set_index(KEY).local_gap.unstack("method")
        diffs = d.scan - d[baseline]
        stored = lookup(deltas).set_index(KEY[:-1]).delta
        assert diffs.sort_index().index.equals(stored.sort_index().index)
        close(diffs.sort_index().to_numpy(), stored.sort_index().to_numpy())
        vals = diffs.groupby("order").apply(lambda v: math.fsum(v)/40).sort_index().to_numpy()
        assert len(vals) == 24 and (diffs.groupby("order").size() == 40).all()
        check_rows(lookup(draws).sort_values("order"), order=np.arange(24), n_cells=40, delta=vals)
        critical = -t.ppf(.05/8, 23)
        mu = np.mean(vals)
        sd = np.std(vals, ddof=1)
        se = sd / np.sqrt(24)
        assert se > 0
        p = min(1., 8*t.cdf(-abs(mu/se), 23))
        loo = [np.delete(vals, i).mean() for i in range(24)]
        row = lookup(tested)
        assert len(row) == 1 and row.method.iloc[0] == "scan"
        check_rows(row, n_orders=24, mean=mu, sd_order=sd, mc_se=se,
                   lo=mu-critical*se, hi=mu+critical*se, minimum=vals.min(),
                   maximum=vals.max(), loo_min=min(loo), loo_max=max(loo),
                   negative_orders=np.count_nonzero(vals<0), zero_orders=np.count_nonzero(vals==0),
                   t_critical=critical, n_abs_z_above_3=np.count_nonzero(abs(vals-mu)>3*sd))
        assert math.isclose(row.p_bonferroni.iloc[0], p, rel_tol=1e-10, abs_tol=0.)
        report.append(dict(schedule=schedule, baseline=baseline, mean=float(mu),
                           lo=float(mu-critical*se), hi=float(mu+critical*se), p=float(p)))
    return report


def check_times(root, split, out):
    timer = read(root / "controller" / split / "timing.json")["benchmark"]
    table = pd.read_csv(out / "controller_latency.csv")
    assert len(table) == 6
    for method, info in timer["policies"].items():
        x = info["replay_mean_us_per_block"]
        assert len(x) == 31 and timer["warmup"] == 5 and min(x) > 0
        row = table[table.method == method]
        assert len(row) == 1
        for col in ("seed", "order", "target", "score", "dataset", "schedule", "block_size",
                    "n_blocks", "warmup", "repeats"):
            assert row[col].iloc[0] == timer[col]
        check_rows(row, median_us_per_block=np.median(x), q25_us_per_block=np.percentile(x,25),
                   q75_us_per_block=np.percentile(x,75), p95_us_per_block=np.percentile(x,95))
    if split == "test":
        stats = read(root / "vision" / "summary.json")
        for name in DATA:
            logs = [read(root / "vision" / f"{name}_s{i}_test.json") for i in range(5)]
            times = np.array([v for log in logs for v in log["latency"]["raw_ms"]])
            train = [sum(h["seconds"] for h in read(
                root / "vision" / f"{name}_s{i}_val.json")["history"]) for i in range(5)]
            assert len(times) == 155
            for key, series in [("clean_calibration_50_image_batch_ms", times),
                                ("training_seconds", train)]:
                s = stats[name][key]
                close([s["mean"], s["sample_sd"], s["median"], s["p95"]],
                      [np.mean(series), np.std(series, ddof=1), np.median(series),
                       np.percentile(series, 95)])
            close(stats[name]["training_seconds"]["total"], sum(train))
            for v in VIEWS:
                a = [log["condition_metrics"][v]["accuracy"] for log in logs]
                field = stats[name]["test"]["accuracy"][v]
                close([field["mean"], field["sample_sd"]], [np.mean(a), np.std(a, ddof=1)])


def check_views(counts):
    """Check all review-time strata, not just the seven printed Scan examples."""
    p = ROOT / "reviews/view_reallocation.csv"
    f = pd.read_csv(p).set_index(["dataset", "method", "assigned_view"])
    assert len(f) == 3*8*7 and f.index.is_unique
    fields = ["arrivals", "flips", "blocked_minus_interleaved_admissions",
              "blocked_minus_interleaved_errors"]
    fields_pct = ["flip_percent", "delta_coverage_pp", "delta_wrong_per_100"]
    for n, name in enumerate(DATA+["both"]):
        for j, method in enumerate(PRIMARY):
            group = counts[n,j] if n < 2 else counts[:,j].sum(0)
            sub = f.loc[(name,method,slice(None)), :].reset_index().set_index("assigned_view")
            eq(sub.loc[VIEWS, fields].to_numpy(), group)
            np.testing.assert_allclose(sub.loc[VIEWS, fields_pct].to_numpy(),
                                       100*group[:,1:]/group[:,0:1], rtol=0., atol=5.01e-10)
    return len(f)


def run(root, split, cache):
    verify_ledger(root / "vision" / "preflight.sha256")
    for part in ("DESIGN", "FREEZE"):
        verify_ledger(ROOT / "refine-logs" / f"CONTROLLER_{part}.sha256")
    base = root / "controller" / split
    out = root / "analysis" / ("" if split == "test" else "val")
    manifest = read(base / "manifest.json")
    assert manifest["controller_design"] == digest(ROOT / "configs/controllers.json")
    for folder, key in ((root / "streams", "inputs"), (base, "outputs")):
        for fname, sha in manifest[key].items():
            assert digest(folder / fname) == sha
    full = pd.read_csv(base / "summary.csv", float_precision="round_trip")
    paired = pd.read_csv(base / "paired.csv", float_precision="round_trip")
    detail = pd.read_csv(base / "blocks_order0.csv", float_precision="round_trip")
    stored = arrays(base / "blocks.npz")
    ids, cond, ranks = schedules(split)
    T, B = ids.shape[1:]
    sizes = dict(summary_rows=26880, paired_rows=13440, n_per_stream=T*B,
                 blocks=26880*T, decision_bits=26880*T*B, order_zero_blocks=1120*T,
                 n_true_onsets=T//7-1, n_later=T-T//7)
    assert len(full) == sizes["summary_rows"] and len(paired) == sizes["paired_rows"]
    assert len(detail) == sizes["order_zero_blocks"]
    assert (full.split == split).all() and (paired.split == split).all()
    assert not full.duplicated(KEY+["schedule"]).any() and not paired.duplicated(KEY).any()
    eq(full.row_id.to_numpy(), np.arange(len(full)))
    detail = detail.sort_values(["row_id", "block"]).reset_index(drop=True)
    eq(detail.row_id.to_numpy(), np.repeat(full[full.order == 0].row_id.to_numpy(), T))
    eq(detail.block.to_numpy(), np.tile(np.arange(T), len(detail)//T))
    for field in ("accepted", "accepted_errors", "all_errors", "window"):
        eq(detail[field].to_numpy(), stored[field][detail.row_id, detail.block])
    seq = ids.reshape(48, -1)
    # Invert by stable rank of each unique source index, not by numeric order of arrivals.
    to_b = np.take_along_axis(np.argsort(seq[1::2]), np.argsort(np.argsort(seq[::2])), 1)
    to_i = np.argsort(to_b, axis=1)
    eq(np.take_along_axis(seq[1::2], to_b, 1), seq[::2])
    eq(np.take_along_axis(cond[1::2].reshape(24,-1), to_b, 1), cond[::2].reshape(24,-1))
    assert np.all(to_b//2450 == np.arange(T*B)//2450)
    if split == "test":
        by_view = np.zeros((2,8,7,4), dtype=np.int64)
        arch = read(out / "paper_schedule_order0.json")
        assert arch["sweep"] == 0 and arch["row_order"] == VIEWS
        for j, name in enumerate(SCHEDULES):
            eq(np.asarray(arch["counts"][name]),
               np.array([(cond[j, :49] == z).sum(1) for z in range(7)]))
        transport = pd.read_csv(out / "mask_transport_streams.csv")
        whole = pd.read_csv(out / "whole_block_control.csv")
        assert len(transport) == 7680 and len(whole) == 1280
        for frame in (transport, whole):
            assert not frame.duplicated(KEY).any()
    report = dict(split=split, counts=sizes, vision={}, exact_arithmetic=tie_ledger())
    order0 = {row: group for row, group in detail.groupby("row_id")}
    for dataset in DATA:
        records, report["vision"][dataset] = verify_scores(root, dataset, split, cache)
        for seed, raw in enumerate(records):
            wrong = raw["pred"][cond, ids] != raw["y"][ids]
            for (score, label), c in itertools.product((("msp","score"), ("margin","margin")), (.8,.9)):
                def cohort(frame):
                    return frame.loc[(frame.dataset == dataset) & (frame.seed == seed) &
                                     (frame.score == score) & (frame.target == c)]
                df, pf = cohort(full), cohort(paired)
                if split == "test":
                    tf = cohort(transport)
                x, cal = raw[label][cond, ids].astype(float), raw["cal_"+label].astype(float)
                k = round(50*c)
                original = {}
                for method, m, cutoff, win, stat in policies(x, cal, c, ranks, report["exact_arithmetic"]):
                    rows = df[df.method == method].sort_values(["order", "schedule"])
                    pair = pf[pf.method == method].sort_values("order")
                    eq(rows.order.to_numpy(), np.repeat(np.arange(24), 2))
                    eq(rows.schedule.to_numpy(), np.tile(SCHEDULES, 24))
                    eq(pair.order.to_numpy(), np.arange(24))
                    block_rates(m, wrong, k, rows, stored, win)
                    moved = None
                    if split == "test" and method in PRIMARY:
                        moved = tf[tf.method == method].sort_values("order")
                        eq(moved.order.to_numpy(), np.arange(24))
                        original[method] = m[:8:2]
                        delta = m[::2].astype(np.int16) - np.take_along_axis(
                            m[1::2].reshape(24, -1), to_b, 1).reshape(24,T,B)
                        views = cond[::2,:,0].ravel()
                        acc = by_view[DATA.index(dataset),PRIMARY.index(method)]
                        acc[:,0] += np.bincount(views)*50
                        for h, num in enumerate((abs(delta), delta, delta*wrong[::2]), 1):
                            acc[:,h] += np.bincount(views, num.sum(2).ravel()).astype(np.int64)
                    compare_pair(m, wrong, to_b, to_i, k, pair, moved, method)
                    for j, row in enumerate(rows.row_id.iloc[:2]):
                        group = order0[row]
                        close(group.cutoff.to_numpy(), cutoff[j])
                        close(group.scan_stat.to_numpy(), stat[j])
                        eq(group.condition.to_numpy(), np.array(VIEWS)[cond[j,:,0]] if j == 0
                           else np.repeat("mixed", T))
                        eq(group.episode_offset.to_numpy(), np.arange(T)%7 if j == 0
                           else np.full(T, -1))
                    if (split, seed, score, c, method) == ("test", 0, "msp", .9, "scan"):
                        illustrative_case(out, dataset, x, raw, ids, cond, m, cutoff,
                                          to_b, wrong, order0[rows.row_id.iloc[0]])
                if split == "test":
                    check_whole_blocks(x, cal, c, ranks, wrong, original, cohort(whole))
            print(f"{split}: {dataset}, seed {seed}: full mask and metric replay passed.", flush=True)
    if split == "test":
        for raw, f in ((transport, "mask_transport"), (whole, "whole_block_summary")):
            aggregate = pd.read_csv(out / (f + ".csv")).set_index("method").sort_index()
            close(aggregate.to_numpy(), raw.groupby("method")[list(aggregate.columns)].mean().to_numpy())
        sizes.update(transport_pairs=len(transport), whole_block_pairs=len(whole),
                     adverse_episodes=2, view_breakdown_rows=check_views(by_view),
                     architecture_heatmap_entries=2*7*49)
    report["stratum_table_values"] = check_tables(out, full, paired)
    report["contrasts"] = check_contrasts(out, full)
    check_times(root, split, out)
    for method, outcomes in report["exact_arithmetic"].items():
        for layout, numbers in outcomes.items():
            numbers["local_gap_delta_pp"] = 100*numbers["abs_gap_count_delta"]/(50*numbers["n_blocks"])
    report["inputs"] = {"controller_manifest_sha256": digest(base / "manifest.json"),
                        "vision_freeze_sha256": digest(root / "vision" / "preflight.sha256"),
                        "controller_freeze_sha256": digest(ROOT / "refine-logs/CONTROLLER_FREEZE.sha256")}
    for f, sha in read(out / "diagnostics.json")["input_sha256"].items():
        p = (root / f) if f.startswith("controller/") else (ROOT / f)
        assert digest(p) == sha, f
    report["inputs"]["analysis_diagnostics_sha256"] = digest(out / "diagnostics.json")
    if split == "test":
        report["inputs"]["view_breakdown_sha256"] = digest(ROOT / "reviews/view_reallocation.csv")
    report["status"] = "passed"
    return report


def check_tex(root):
    """Reconcile the printed numeric tables separately from the author's generator.

    This is a deterministic source check, not a natural-language claim review.
    Paper rows/labels, including level names, are checked, not just multisets.
    """
    tables = ROOT / "paper" / "tables"
    out = root / "analysis"
    def data(stem, index):
        return pd.read_csv(out / (stem+".csv"), float_precision="round_trip").set_index(index)
    a = data("main", ["schedule", "method"])
    f = data("flips", "method")
    g = data("mask_transport", "method")
    u = data("whole_block_summary", "method")
    l = data("controller_latency", "method")
    d = data("comparisons", ["schedule", "baseline"])
    v = read(root / "vision" / "summary.json")
    b, i = SCHEDULES
    labels = dict(zip(PRIMARY, (r"\fixed", r"\lagone", r"\lagfour", r"\ew", r"\sgd",
                                r"\scan", r"\randomquota", r"\topquota")))
    checked, inputs = {}, {}

    def rows(stem):
        p = tables / (stem+".tex")
        inputs[p.name] = digest(p)
        return [line.split(" & ") for line in p.read_text(encoding="utf-8").splitlines()
                if " & " in line]

    def test(stem, expected, scale=100):
        lines = rows(stem)
        assert len(lines) == len(expected)
        count = 0
        for parts, (tag, actual) in zip(lines, expected.items()):
            tags = list(tag) if isinstance(tag, tuple) else [tag]
            assert parts[:len(tags)] == tags, (stem, tag, parts)
            cells = " ".join(parts[len(tags):])
            cells = re.sub(r"\\times\s*10\^\{(-?[0-9]+)\}", r"e\1", cells)
            printed = re.findall(r"[+-]?\d+\.\d+(?:e-?\d+)?", cells)
            assert len(printed) == len(actual), (stem, tag, printed, actual)
            for value, raw in zip(printed, actual):
                mantissa, _, power = value.partition("e")
                place = len(mantissa.split(".")[1])
                unit = 10.**(int(power or 0)-place)
                ref = raw*scale
                # Comparisons use scale=1 with each non-P field already in pp.
                assert abs(float(value)-ref) <= .500000001*unit, (stem, tag, value, ref)
                count += 1
        checked[stem] = count

    fields = ["coverage_mean", "local_gap_mean", "local_gap_sd", "global_gap_mean",
              "risk_mean", "wrong_admission_rate_mean"]
    test("main", {labels[m]: [a.at[(s,m),k] for s in SCHEDULES for k in fields]
                  for m in PRIMARY})
    test("transport", {labels[m]: list(g.loc[m, ["BB","BI","IB","II","grouping","mask","total"]])
                       + [u.at[m,"flip_rate"]] for m in PRIMARY[:6]})
    fields = ["flip_rate_mean","flip_rate_sd","signed_change_mean","absolute_change_mean",
              "wrong_change_mean","volume_mean","reallocation_mean",
              "blocked_only_rate_mean","interleaved_only_rate_mean"]
    test("flips", {labels[m]: list(f.loc[m, fields]) for m in PRIMARY})
    fields = ["flip_rate","original_local_gap","shuffled_local_gap","original_coverage",
              "shuffled_coverage","original_risk","shuffled_risk"]
    test("whole", {labels[m]: list(u.loc[m, fields]) for m in PRIMARY})
    test("onset", {labels[m]: [a.at[(b,m),"onset_gap_mean"], a.at[(b,m),"steady_gap_mean"],
                               a.at[(b,m),"cancellation_mean"], a.at[(i,m),"cancellation_mean"]]
                   for m in PRIMARY[:6]})
    test("timing", {labels[m]: [l.at[m,k+"_us_per_block"] for k in ("median","q25","q75","p95")]
                    for m in PRIMARY[:6]}, 1)
    variants = {"No trigger":"lag4", r"\scan{} default":"scan", "Level 1":"scan_z1",
                "Level 3":"scan_z3", "Cap 2":"scan_h2", "Cap 8":"scan_h8",
                r"\sgd{} 0.05":"sgd_slow", r"\sgd{} 0.20":"sgd", r"\sgd{} 0.80":"sgd_fast"}
    test("ablation", {tag: [a.at[(s,m),k+"_gap_mean"] for s in SCHEDULES for k in ("local","global")]
                      for tag,m in variants.items()})
    levels = {"dataset": [("Fashion","fashion"),("MNIST","mnist")],
              "score": [("Gap","margin"),("MSP","msp")],
              "target": [("$c=0.80$",.8),("$c=0.90$",.9)],
              "seed": [(f"Seed {j}",j) for j in range(5)]}
    strata = {}
    for level, entries in levels.items():
        sub = data("by_"+level, [level,"schedule","method"])
        for name, code in entries:
            strata[name] = [sub.at[(code,s,m),"local_gap_mean"] for s in SCHEDULES for m in PRIMARY[:6]]
    test("strata", strata)
    cats = ("Clean","Noise 0.15","Noise 0.35","Blur 1","Blur 2","Shift 2","Shift 5")
    test("accuracy", {tag:[v[n]["test"]["accuracy"][view][k] for n in DATA
                          for k in ("mean","sample_sd")] for tag,view in zip(cats, VIEWS)})
    views = pd.read_csv(ROOT / "reviews/view_reallocation.csv")
    views = views.loc[(views.dataset == "both") & (views.method == "scan")].set_index("assigned_view")
    assert len(views) == 7 and (views.arrivals == 1344000).all()
    fields = ["flips", "blocked_minus_interleaved_admissions", "blocked_minus_interleaved_errors"]
    test("view", {tag: [views.at[view,field]/1344000 for field in fields]
                  for tag,view in zip(cats, VIEWS)})
    contrast = {}
    for s, m in itertools.product(SCHEDULES, ("lag1","lag4")):
        contrast[(s.title(), labels[m])] = [d.at[(s,m),k]*(1 if k=="p_bonferroni" else 100)
                                            for k in ("mean","lo","hi","p_bonferroni",
                                                      "minimum","maximum","loo_min","loo_max")]
    test("comparisons", contrast, 1)
    macro = {"LagFourFlip":100*f.at["lag4","flip_rate_mean"],
             "LagFourAbs":100*f.at["lag4","absolute_change_mean"],
             "ScanFlip":100*f.at["scan","flip_rate_mean"],
             "ScanAbs":100*f.at["scan","absolute_change_mean"],
             "ScanWhole":100*u.at["scan","flip_rate"],
             "ScanCov":100*f.at["scan","reallocation_mean"],
             "ScanVol":100*f.at["scan","volume_mean"],
             "ScanWrong":100*f.at["scan","wrong_change_mean"],
             "ScanBlock":100*d.at[(b,"lag4"),"mean"],
             "ScanMix":100*d.at[(i,"lag4"),"mean"],
             "ScanBlockAbs":100*abs(d.at[(b,"lag4"),"mean"]),
             "ScanBlockRisk":100*a.at[(b,"scan"),"risk_mean"],
             "ScanMixRisk":100*a.at[(i,"scan"),"risk_mean"],
             "FixedExpected":100*g.at["fixed","expected_fixed"],
             "FixedObserved":100*g.at["fixed","II"],
             "ScanTime":l.at["scan","median_us_per_block"],
             "PoolTime":l.at["lag4","median_us_per_block"]}
    for n,prefix in zip(DATA, ("Digits", "Fashion")):
        macro[prefix+"Train"] = v[n]["training_seconds"]["total"]
        macro[prefix+"Time"] = v[n]["clean_calibration_50_image_batch_ms"]["median"]
        macro[prefix+"Tail"] = v[n]["clean_calibration_50_image_batch_ms"]["p95"]
    path = tables / "values.tex"
    inputs[path.name] = digest(path)
    found = re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([+-]?\d+\.\d+)\}",
                       path.read_text(encoding="utf-8"))
    assert len(found) == len(macro) and set(dict(found)) == set(macro)
    for tag,value in found:
        assert abs(float(value)-macro[tag]) <= .500000001*10.**-len(value.split(".")[1])
    assert set(inputs) == {p.name for p in tables.glob("*.tex")}, "New table requires explicit mapping"
    return dict(status="passed", scope="Printed numbers in mapped TeX table rows and result macros; "
                "does not certify prose, citations, figures or rendered layout.",
                printed_by_table=checked, total_table_numbers=sum(checked.values()),
                macro_count=len(macro), input_tex_sha256=inputs)


def check_latex():
    """Typeset the bundled source without overwriting the published files."""
    stats = read(ROOT / "research_logs/writing/build.json")
    archive = ROOT / "paper_source.zip"
    assert not stats["draft"] and digest(archive) == stats["source_sha256"]
    result = {"scope": "Independent fresh compile from paper_source.zip; exact text and raster "
              "comparisons use the local TeX and Poppler versions. No external portability claim.",
              "source_entries": stats["source_entries"], "paper_source_sha256": digest(archive),
              "documents": {}}
    with tempfile.TemporaryDirectory(prefix="paper-check-") as folder:
        work = Path(folder)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None and len(z.filelist) == stats["source_entries"]
            assert "FIGURE_ATTRIBUTION.md" in z.namelist()
            for name in z.namelist():
                f = Path(name)
                assert not f.is_absolute() and ".." not in f.parts
                assert (ROOT / "paper" / f).read_bytes() == z.read(name), name
            for p in (ROOT / "paper").rglob("*.tex"):
                assert p.relative_to(ROOT / "paper").as_posix() in z.namelist()
            z.extractall(work)
        for name, sha in stats["template_files"].items():
            assert digest(work / name) == sha
        for src, target in (("main","paper.pdf"), ("supplementary","supplementary.pdf")):
            env = dict(os.environ, SOURCE_DATE_EPOCH="1797033600", FORCE_SOURCE_DATE="1")
            subprocess.run(["latexmk","-pdf","-interaction=nonstopmode","-halt-on-error",src+".tex"],
                           cwd=work, env=env, check=True, stdout=subprocess.DEVNULL)
            log = (work / (src+".log")).read_text(errors="replace")
            assert not re.search("Overfull |LaTeX Warning:|Package natbib Warning:|"
                                 "Package hyperref Warning:|Missing character:", log)
            trial, final = work / (src+".pdf"), ROOT / target
            assert digest(final) == stats[target]["sha256"]
            def text(path):
                return subprocess.check_output(["pdftotext","-layout",str(path),"-"])
            pages = text(trial).decode().rstrip("\f").split("\f")
            assert len(pages) == stats[target]["pages"] and all(len(p.strip()) > 40 for p in pages)
            assert text(trial) == text(final)
            fonts = subprocess.check_output(["pdffonts",str(trial)]).decode().splitlines()[2:]
            assert fonts and all(row.split()[-5] == "yes" for row in fonts)
            assert not any(m in "".join(pages) for m in ("??","[?]","[VERIFY]","TODO","TBD"))
            hashes = []
            def raster(path, page):
                data = subprocess.check_output(["pdftoppm","-f",str(page),"-l",str(page),
                                                "-singlefile","-r","96",str(path)])
                assert data.startswith(b"P6") and len(data) > 100000
                return hashlib.sha256(data).hexdigest()
            for page in range(1, len(pages)+1):
                pixels = raster(trial, page)
                assert pixels == raster(final, page)
                hashes.append(pixels)
            result["documents"][target] = dict(
                released_sha256=digest(final), recompile_sha256=digest(trial),
                byte_identical=digest(trial) == digest(final), text_identical=True,
                pages=len(pages), embedded_fonts=len(fonts), page_rasters_identical_at_dpi=96,
                page_sha256=hashes)
    result["status"] = "passed"
    return result


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Do not use -O: this audit requires assertions.")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--split", choices=["val", "test", "tables", "latex"], required=True)
    cli.add_argument("--cache", type=Path, help="Unpacked cache folders of original IDX gzip archives")
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    cli.add_argument("--out", type=Path, help="Optional path to write this audit JSON")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        if args.split == "latex":
            result = check_latex()
        elif args.split == "tables":
            result = check_tex(args.results)
        else:
            result = run(args.results, args.split, args.cache)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(text)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(text, encoding="utf-8")
