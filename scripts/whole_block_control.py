"""Exploratory intervention: permute whole blocks, keeping cohort order fixed."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.controllers import past_decisions
from src.scenarios import make_orders, random_ranks

METHODS = ("fixed", "lag1", "lag4", "ew", "sgd", "scan", "random", "oracle")


def diagnostics(accept, errors, target):
    count = int(accept.sum())
    return (float(np.abs(accept.mean(axis=1) - target).mean()), count / accept.size,
            float((accept & errors).sum()) / count if count else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--streams", type=Path, default=ROOT / "results/streams")
    p.add_argument("--output", type=Path, default=ROOT / "results/analysis/whole_block_control.csv")
    args = p.parse_args()
    cfg = json.loads((ROOT / "configs/controllers.json").read_text())
    per_sweep = cfg["episode_blocks"] * len(cfg["conditions"])
    out = []
    for dataset, seed in product(cfg["datasets"], cfg["seeds"]):
        with np.load(args.streams / f"{dataset}_s{seed}_test.npz", allow_pickle=False) as data:
            for order in range(4):
                block = make_orders(len(data["id"]), "test", order, cfg)["blocked"]
                t, b = block.origin.shape
                gen = np.random.default_rng(np.random.SeedSequence([20261212, 0xB10C, order]))
                perm = np.concatenate([gen.permutation(np.arange(i, i + per_sweep))
                                       for i in range(0, t, per_sweep)])
                inv = np.argsort(perm)
                assert np.array_equal(block.origin, block.origin[perm][inv])
                err = data["pred"][block.condition, block.origin] != data["y"][block.origin]
                ranks = random_ranks("test", order, (t, b), cfg)
                for score, target in product(cfg["scores"], cfg["targets"]):
                    k = {"msp": "score", "margin": "margin"}[score]
                    x, cal = data[k][block.condition, block.origin], data["cal_"+k]
                    orig = past_decisions(x, cal, target, ranks, cfg)
                    moved = past_decisions(x[perm], cal, target, ranks, cfg)
                    for method in METHODS:
                        a = orig[method].accepted
                        z_in_orig = moved[method].accepted[inv]
                        ma, ca, ra = diagnostics(a, err, target)
                        mz, cz, rz = diagnostics(z_in_orig, err, target)
                        flip_count = int(np.count_nonzero(a != z_in_orig))
                        if method in {"fixed","oracle"}:
                            assert flip_count == 0
                            assert (ma,ca,ra) == (mz,cz,rz)
                        out.append(dict(dataset=dataset, seed=seed, order=order, score=score,
                                        target=target, method=method, n=a.size,
                                        flip_count=flip_count, flip_rate=flip_count/a.size,
                                        original_local_gap=ma, shuffled_local_gap=mz,
                                        original_coverage=ca, shuffled_coverage=cz,
                                        original_risk=ra, shuffled_risk=rz))
    assert len(out) == 1280
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(out[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    print(f"PASS: {len(out)} paired policy cases; fixed and oracle masks invariant.")
if __name__ == "__main__":
    main()
