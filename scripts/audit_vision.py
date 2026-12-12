"""Verify released scores against IDX labels and a second forward implementation.

Consumes the verified local archives; never downloads anything. To audit a
replay without touching the release, pass --results replay.
"""
from __future__ import annotations

import argparse
from collections import Counter
from itertools import combinations
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import softmax
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vision_streams as v  # noqa: E402


def stats(values):
    a = np.asarray(values, dtype=np.float64)
    return dict(n=len(a), mean=float(a.mean()), sample_sd=float(a.std(ddof=1)),
                minimum=float(a.min()), median=float(np.median(a)),
                p95=float(np.percentile(a, 95)), maximum=float(a.max()))


def overlaps(sets):
    """Byte-exact pixel overlaps; no labels or nearest-neighbor criteria."""
    keys = {k: Counter(hashlib.sha256(row.tobytes()).digest() for row in x)
            for k, x in sets.items()}
    out = dict(repeated_rows_within={k: len(sets[k]) - len(c) for k, c in keys.items()})
    for a, b in combinations(keys, 2):
        both = keys[a].keys() & keys[b].keys()
        out[a + "_vs_" + b] = {"shared_distinct_images": len(both),
                                a + "_rows": sum(keys[a][k] for k in both),
                                b + "_rows": sum(keys[b][k] for k in both)}
    return out


@torch.inference_mode()
def rescore(x, w):
    """Explicit tensor layers, independent float64 softmax and sorting."""
    logits = []
    for image in torch.from_numpy(x).unsqueeze(1).split(256):
        a = F.relu(F.conv2d(image, w["0.weight"], w["0.bias"], stride=2, padding=2))
        b = F.relu(F.conv2d(a, w["2.weight"], w["2.bias"], stride=2, padding=1))
        c = F.relu(F.linear(b.flatten(1), w["5.weight"], w["5.bias"]))
        logits.append(F.linear(c, w["7.weight"], w["7.bias"]).numpy())
    z = np.concatenate(logits).astype(np.float64)
    sorted_p = np.sort(softmax(z, axis=1), axis=1)
    return sorted_p[:, -1], sorted_p[:, -1] - sorted_p[:, -2], z.argmax(axis=1)


def check(a, b, folder, tag):
    diff = float(np.abs(a - b).max())
    if diff > 1e-6:
        raise ValueError(f"{tag}: {folder} maximum absolute error {diff:.3g}")
    return diff


def verify_dataset(name, cfg, cache, results):
    train_x, train_y = v.idx(cache, cfg, name, "train")
    test_x, test_y = v.idx(cache, cfg, name, "test")
    p = v.split_origins(train_y, cfg)
    ids_file = results / "vision" / (name + "_split.npz")
    with np.load(ids_file, allow_pickle=False) as recorded:
        for key in p:
            np.testing.assert_array_equal(p[key], recorded[key])
    np.testing.assert_array_equal(np.sort(np.concatenate(list(p.values()))), np.arange(60000))
    parts = {k: train_x[p[k]] for k in p}
    parts["test"] = test_x
    audit = {"pixel_overlap": overlaps(parts)}
    summary = {}
    train_seconds, calibration_times = [], []
    for split in ("val", "test"):
        labels = train_y[p["val"]] if split == "val" else test_y
        expected_ids = p["val"] if split == "val" else np.arange(10000)
        clean = v.normalized(parts[split])
        cal = v.normalized(parts["cal"])
        views = {c: v.view(clean, cfg, name, split, c) for c in cfg["conditions"]}
        hashes = {k: v.array_digest(x) for k, x in views.items()}
        acc_by_condition = {c: [] for c in views}
        diffs, elapsed = [], []
        for seed in cfg["seeds"]:
            tag = f"{name}_s{seed}"
            log = json.loads((results / "vision" / f"{tag}_{split}.json").read_text(encoding="utf-8"))
            assert log["status"] == "complete" and log["seed"] == seed and log["dataset"] == name
            assert log["stage"] == split and log["parameters"] == 39546
            assert log["environment"]["torch_threads"] == 1
            for source in ("configs/vision.json", "src/vision_streams.py", "scripts/build_scores.py"):
                assert v.digest(ROOT / source) == log["input_sha256"][Path(source).name]
            weights = results / "weights" / f"{tag}.npz"
            scores = results / "streams" / f"{tag}_{split}.npz"
            for key, path in (("weights", weights), ("scores", scores), ("ids", ids_file)):
                assert log["output_sha256"][key] == v.digest(path)
            with np.load(weights, allow_pickle=False) as save:
                w = {k: torch.from_numpy(save[k]) for k in save.files}
            assert sum(t.numel() for t in w.values()) == 39546
            with np.load(scores, allow_pickle=False) as z:
                np.testing.assert_array_equal(z["id"], expected_ids)
                np.testing.assert_array_equal(z["cal_id"], p["cal"])
                np.testing.assert_array_equal(z["y"], labels)
                np.testing.assert_array_equal(z["conditions"], cfg["conditions"])
                s, m, _ = rescore(cal, w)
                diffs.extend((check(s, z["cal_score"], tag, "cal_msp"),
                              check(m, z["cal_margin"], tag, "cal_margin")))
                all_s, all_m, all_pred = z["score"], z["margin"], z["pred"]
                assert all_s.shape == all_m.shape == all_pred.shape == (7, len(expected_ids))
                for j, (cond, x) in enumerate(views.items()):
                    s, m, pred = rescore(x, w)
                    np.testing.assert_array_equal(pred, all_pred[j])
                    diffs.extend((check(s, all_s[j], tag, cond), check(m, all_m[j], tag, cond)))
                    stat = log["condition_metrics"][cond]
                    assert hashes[cond] == stat["view_sha256"]
                    assert stat["n_correct"] == int(np.sum(pred == labels))
                    assert stat["accuracy"] == float(np.mean(pred == labels))
                    acc_by_condition[cond].append(stat["accuracy"])
                if split == "test":
                    with np.load(results / "streams" / f"{tag}_val.npz", allow_pickle=False) as val:
                        for key in ("cal_id", "cal_score", "cal_margin"):
                            np.testing.assert_array_equal(z[key], val[key])
                    assert len(log["latency"]["raw_ms"]) == 31
                    calibration_times += log["latency"]["raw_ms"]
                else:
                    assert log["train_n"] == 50000 and len(log["history"]) == 4
                    train_seconds.append(sum(row["seconds"] for row in log["history"]))
                elapsed.append(log["seconds"])
        audit[split] = dict(checked_predictions=sum(len(a) for a in views.values()) * len(cfg["seeds"]),
                            checked_calibration_rows=len(cal) * len(cfg["seeds"]),
                            confidence_max_abs_difference=max(diffs))
        summary[split] = dict(stage_seconds_by_seed=elapsed, stage_total_seconds=sum(elapsed),
                              accuracy={c: stats(val) for c, val in acc_by_condition.items()})
    summary["training_seconds"] = stats(train_seconds)
    summary["training_seconds"]["total"] = sum(train_seconds)
    summary["clean_calibration_50_image_batch_ms"] = stats(calibration_times)
    return audit, summary


def main():
    if not __debug__:
        raise SystemExit("Run without -O to enable validation checks")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "idx")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "configs/vision.json").read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    audit, summary = {}, {}
    for name in cfg["datasets"]:
        audit[name], summary[name] = verify_dataset(name, cfg, args.cache, args.results)
        print(name, json.dumps(audit[name]), flush=True)
    summary["timing_scope"] = (
        "Training: sum of epoch wall times, excluding initialization. Inference: per seed "
        "5 warmup passes then 31 measurements of a 50-image clean calibration batch in RAM "
        "during the test stage. Single Torch CPU thread, forward, softmax, top-2, and argmax; "
        "no data I/O, preprocessing, device transfer, or controller. Shared VM, not service latency.")
    for k, obj in (("audit", audit), ("summary", summary)):
        (args.results / "vision" / f"{k}.json").write_text(
            json.dumps(obj, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")
    print("PASS: source IDs, labels, split integrity, view hashes, full logits replay, confidence and timings.")


if __name__ == "__main__":
    main()
