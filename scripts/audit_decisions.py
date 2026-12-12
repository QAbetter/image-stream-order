"""Recount the released masks against frozen labels, without the policy code.

This audit does not refit the CNN or use the summary builder, metrics library,
scenario builder, or controller implementations. It reconstructs the experiment
units from the seed specification, matches integer tokens, and checks masks.
"""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PAIR = ["dataset", "seed", "split", "order", "score", "target", "method"]
SCHEDULES = ("blocked", "interleaved")
CELLS = ("neither", "interleaved_only", "blocked_only", "both")


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def representation(cfg, split, draw, size):
    """Return unique integer origin-view tokens, using a separate implementation."""
    base = [cfg["base_seed"], int(split == "test")]
    nview = len(cfg["conditions"])
    episodes = cfg["split_sweeps"][split]
    m = cfg["episode_blocks"] * cfg["block_size"]
    n = m * nview * episodes
    selected = np.random.default_rng([*base, 0]).permutation(size)[:n]
    if len(selected) != n:
        raise ValueError("population too small")
    permute = np.random.default_rng([*base, 1, draw]).permutation
    shuffle = np.random.default_rng([*base, 2, draw]).permutation
    pool = [np.split(permute(chunk + view * size), episodes)
            for view, chunk in enumerate(np.split(selected, nview))]
    previous = -1
    b, i = [], []
    for episode in range(episodes):
        order = permute(nview)
        while order[0] == previous:
            order = permute(nview)
        previous = order[-1]
        tokens = np.concatenate([pool[j][episode] for j in order])
        b.append(tokens)
        i.append(shuffle(tokens))
    result = [np.concatenate(b), np.concatenate(i)]
    if np.unique(result[0] % size).size != n:
        raise ValueError("repeated origin")
    np.testing.assert_array_equal(np.sort(result[0]), np.sort(result[1]))
    return result


def geometry(d, counts, cfg):
    """Recompute block summaries in admission-count units, including switches."""
    B = cfg["block_size"]
    E = cfg["episode_blocks"]
    dev = counts.astype(np.int32) - np.rint(B * d.target.to_numpy()).astype(int)[:, None]
    abs_dev = np.abs(dev)
    onset = np.arange(E, dev.shape[1], E)
    later = np.arange(dev.shape[1]) % E != 0
    mean = dev.mean(axis=1)
    local = abs_dev.mean(axis=1)
    fields = {"local_gap": local, "global_gap": abs(mean), "signed_gap": mean,
              "cancellation": local - abs(mean), "excess": (local + mean) / 2,
              "deficit": (local - mean) / 2}
    for name, col in fields.items():
        np.testing.assert_allclose(d[name], col / B, rtol=0, atol=1e-12, err_msg=name)
    for name, loc in [("onset_gap", onset), ("steady_gap", later)]:
        expected = np.where(d.schedule == "blocked", abs_dev[:, loc].mean(axis=1) / B, np.nan)
        np.testing.assert_allclose(d[name], expected, rtol=0, atol=1e-12, err_msg=name)


def check_pair_counts(f, accepted, errors):
    """Encode rows as 0: neither, 1: I only, 2: B only, 3: both."""
    codes = 2 * accepted[0] + accepted[1]
    np.testing.assert_array_equal(errors[0], errors[1])
    for code, name in enumerate(CELLS):
        take = codes == code
        np.testing.assert_array_equal(f[name], take.sum(axis=1), err_msg=name)
        np.testing.assert_array_equal(f["errors_" + name], (take & errors[0]).sum(axis=1),
                                      err_msg="errors_" + name)


def audit(results, split, streams):
    cfg_file = ROOT / "configs/controllers.json"
    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    source = results / "controller" / split
    manifest = json.loads((source / "manifest.json").read_text(encoding="utf-8"))
    if manifest["controller_design"] != digest(cfg_file) or manifest["split"] != split:
        raise ValueError("manifest is not for this configuration or split")
    for name in ("summary.csv", "paired.csv", "blocks.npz", "blocks_order0.csv"):
        if digest(source / name) != manifest["outputs"][name]:
            raise ValueError("checksum mismatch: " + name)
    d = pd.read_csv(source / "summary.csv").sort_values("row_id").reset_index(drop=True)
    f = pd.read_csv(source / "paired.csv")
    np.testing.assert_array_equal(d.row_id, np.arange(len(d)))
    if len(d) != len(f) * 2 or d.duplicated(PAIR + ["schedule"]).any() or f.duplicated(PAIR).any():
        raise ValueError("unaligned row keys")
    pairs_index = pd.MultiIndex.from_frame(f[PAIR])
    row = [d.loc[d.schedule == schedule].set_index(PAIR).loc[pairs_index, "row_id"].to_numpy()
           for schedule in SCHEDULES]
    with np.load(source / "blocks.npz", allow_pickle=False) as archive:
        matrices = {k: archive[k] for k in ("accepted", "accepted_errors", "all_errors", "mask_packed")}
    B = int(cfg["block_size"])
    T = cfg["episode_blocks"] * cfg["split_sweeps"][split] * len(cfg["conditions"])
    n = B * T
    for key in ["accepted", "accepted_errors", "all_errors"]:
        np.testing.assert_array_equal(matrices[key].shape, (len(d), T))
        np.testing.assert_array_equal(matrices[key].sum(axis=1), d[key], err_msg=key)
    geometry(d, matrices["accepted"], cfg)
    size = 10_000 if split == "test" else 5_000
    episodes = [representation(cfg, split, i, size) for i in range(cfg["orders"])]
    assignments = np.sort(episodes[0][0])
    for blocked, _ in episodes:
        np.testing.assert_array_equal(np.sort(blocked), assignments)
    loaded, base, fixed_checks = {}, {}, 0
    for (dataset, seed, order), indices in f.groupby(["dataset", "seed", "order"]).indices.items():
        file = streams / f"{dataset}_s{seed}_{split}.npz"
        if file not in loaded:
            if digest(file) != manifest["inputs"][file.name]:
                raise ValueError(f"wrong source score file: {file.name}")
            with np.load(file, allow_pickle=False) as z:
                raw = loaded[file] = {k: z[k] for k in z.files}
            if len(raw["id"]) != size or np.unique(raw["id"]).size != size:
                raise ValueError("source IDs not unique")
            template = base.setdefault(dataset, raw)
            for k in ["id", "y", "cal_id"]:
                np.testing.assert_array_equal(raw[k], template[k])
            np.testing.assert_array_equal(raw["conditions"], cfg["conditions"])
        raw = loaded[file]
        selected = f.iloc[indices]
        fixed = np.flatnonzero(selected.method.to_numpy() == "fixed")
        aligned_masks, aligned_errors = [], []
        for j, tokens in enumerate(episodes[order]):
            view, pos = np.divmod(tokens, size)
            errors = raw["pred"][view, pos] != raw["y"][pos]
            ids = row[j][indices]
            mask = np.unpackbits(matrices["mask_packed"][ids], axis=1,
                                 count=n, bitorder="little")
            hits = mask.reshape(-1, T, B).sum(axis=2)
            wrong = (mask & errors).reshape(-1, T, B).sum(axis=2)
            np.testing.assert_array_equal(matrices["accepted"][ids], hits)
            np.testing.assert_array_equal(matrices["accepted_errors"][ids], wrong)
            np.testing.assert_array_equal(matrices["all_errors"][ids],
                                          np.broadcast_to(errors.reshape(T, B).sum(axis=1),
                                                          hits.shape))
            for k in fixed:
                cell = selected.iloc[k]
                key = "score" if cell.score == "msp" else "margin"
                clean = raw["cal_" + key]
                threshold = np.sort(clean)[-int(np.ceil(cell.target * len(clean)))]
                np.testing.assert_array_equal(mask[k], raw[key][view, pos] >= threshold)
                fixed_checks += 1
            idx = np.argsort(raw["id"][pos])
            aligned_masks.append(mask[:, idx])
            aligned_errors.append(errors[idx])
        check_pair_counts(selected, aligned_masks, aligned_errors)
    receipt = {"split": split, "controller_manifest_sha256": digest(source / "manifest.json"),
               "audit_code_sha256": digest(Path(__file__)), "streams": len(d), "pairs": len(f),
               "individual_mask_bits": int(n * len(d)), "blocks": int(T * len(d)),
               "contingency_counts": int(8 * len(f)), "fixed_stream_masks": fixed_checks,
               "n_per_stream": n, "distinct_origin_assignments_per_dataset": 1,
               "status": "passed"}
    out = results / "analysis" / ("val" if split == "val" else "")
    out.mkdir(parents=True, exist_ok=True)
    (out / "mask_audit.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results", type=Path, default=ROOT / "results")
    cli.add_argument("--streams", type=Path, help="default: RESULTS/streams")
    cli.add_argument("--split", choices=["val", "test"], default="test")
    args = cli.parse_args()
    audit(args.results, args.split, args.streams or args.results / "streams")
