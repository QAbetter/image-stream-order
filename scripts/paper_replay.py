"""Explore regrouping vs. changed masks using archived decisions, without fitting.

Does not import any policy implementation. Off-diagonal scores are bookkeeping
on observed masks transported by ID. They are NOT alternative deployable rules.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.scenarios import make_orders


def locate(first, second, n):
    """Order in second giving the same (origin,view) sequence as first."""
    ids = second.origin.ravel()
    assert len(np.unique(ids)) == ids.size
    inv = np.full(n, -1, dtype=int)
    inv[ids] = np.arange(len(ids))
    loc = inv[first.origin.ravel()]
    assert np.all(loc >= 0)
    assert np.array_equal(ids[loc], first.origin.ravel())
    assert np.array_equal(second.condition.ravel()[loc], first.condition.ravel())
    return loc


def local(mask, target, B):
    obs = np.ascontiguousarray(mask).reshape(len(mask), -1, B).mean(axis=2)
    return np.abs(obs - target[:, None]).mean(axis=1)


def decomposition(bb, bi, ib, ii):
    """First index indicates grouping, second index indicates source mask."""
    grouping = ((bb - ib) + (bi - ii)) / 2
    mask = ((bb - bi) + (ib - ii)) / 2
    if not np.allclose(grouping + mask, bb - ii, rtol=0, atol=1e-13):
        raise AssertionError("Non-additive decomposition")
    return grouping, mask


def expected_interleaved(fixed_masks, targets, B, N):
    """Every B-item subset of the sweep is equiprobable in one block."""
    count = fixed_masks.reshape(len(fixed_masks), -1, N).sum(2)
    k, inv = np.unique(count, return_inverse=True)
    x = np.arange(B + 1, dtype=float)
    probabilities = hypergeom.pmf(x[None, :], N, k[:, None], B)
    assert np.allclose(probabilities.sum(axis=1), 1)
    return (probabilities[inv.reshape(count.shape)] *
            abs(x[None, None, :] / B - targets[:, None, None])).sum(axis=2).mean(axis=1)


def run(split="test"):
    config = json.loads((ROOT / "configs/controllers.json").read_text())
    p = ROOT / "results/controller" / split
    out = ROOT / "results/analysis"
    if split != "test":
        out = out / split
    out.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(p / "summary.csv")
    pairs = pd.read_csv(p / "paired.csv")
    with np.load(p / "blocks.npz", allow_pickle=False) as data:
        masks = data["mask_packed"]
    assert np.array_equal(summary.row_id, np.arange(len(masks)))
    n = {"val":5000, "test":10000}[split]
    B = config["block_size"]
    N = len(config["conditions"]) * config["episode_blocks"] * B
    sz = N * config["split_sweeps"][split]
    groups = ["dataset","seed","order","score","target","method"]
    rows = []
    for o in range(config["orders"]):
        scen = make_orders(n, split, o, config)
        b, i = scen["blocked"], scen["interleaved"]
        pos_i = locate(b, i, n)
        pos_b = locate(i, b, n)
        assert np.array_equal(pos_b[pos_i], np.arange(sz))
        assert np.all(pos_i // N == np.arange(sz) // N)
        sub = summary[(summary.order == o) & summary.method.isin(config["primary"])]
        left, right = (sub[sub.schedule == k].set_index(groups).sort_index()
                       for k in ["blocked", "interleaved"])
        paired = pairs[(pairs.order == o) & pairs.method.isin(config["primary"])].set_index(groups).sort_index()
        assert left.index.equals(right.index) and left.index.equals(paired.index)
        target = left.index.get_level_values("target").to_numpy()
        a, z = (np.unpackbits(masks[g.row_id.to_numpy()], axis=1, count=sz, bitorder="little")
                for g in [left, right])
        flips = np.mean(a != z[:, pos_i], axis=1)
        assert np.allclose(flips, paired.flip_rate, atol=1e-12, rtol=0)
        bb, bi, ib, ii = [local(mu, target, B) for mu in [a, z[:, pos_i], a[:, pos_b], z]]
        assert np.allclose(bb, left.local_gap, atol=1e-12, rtol=0)
        assert np.allclose(ii, right.local_gap, atol=1e-12, rtol=0)
        grouping, mask = decomposition(bb, bi, ib, ii)
        fixed = left.index.get_level_values("method") == "fixed"
        assert np.all(mask[fixed] == 0) and np.all(flips[fixed] == 0)
        e_i = np.full(len(bb), np.nan)
        e_i[fixed] = expected_interleaved(a[fixed], target[fixed], B, N)
        frame = left.index.to_frame(index=False)
        raw = {"BB":bb, "BI":bi, "IB":ib, "II":ii, "grouping":grouping,
               "mask":mask, "total":bb-ii, "grouping_B":bb-ib, "grouping_I":bi-ii,
               "mask_B":bb-bi, "mask_I":ib-ii, "expected_fixed":e_i}
        for label, vals in raw.items():
            frame[label] = vals
        rows.append(frame)
    f = pd.concat(rows, ignore_index=True)
    aggregate = f.groupby("method")[list(raw)].mean()
    assert np.allclose(aggregate.grouping + aggregate["mask"], aggregate.total)
    f.to_csv(out / "mask_transport_streams.csv", index=False, float_format="%.14g")
    aggregate.to_csv(out / "mask_transport.csv", float_format="%.14g")
    print(aggregate.to_string(float_format=lambda v: f"{100*v:.4f}"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val","test"), default="test")
    run(parser.parse_args().split)
