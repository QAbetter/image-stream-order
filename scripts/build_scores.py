"""CPU-only, resumable score archive builder. See refine-logs/VISION_PLAN.md."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import scipy
import sklearn
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import vision_streams as v  # noqa: E402

CONFIG = ROOT / "configs/vision.json"


def record(path, content):
    temp = path.with_suffix(".partial.json")
    temp.write_text(json.dumps(content, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def locations(base, stage, dataset, seed):
    prefix = "pilot_" if stage == "pilot" else ""
    split = "test" if stage == "test" else "val"
    tag = f"{dataset}_s{seed}"
    return {
        "scores": base / f"{prefix}streams" / f"{tag}_{split}.npz",
        "weights": base / f"{prefix}weights" / f"{tag}.npz",
        "log": base / "vision" / f"{tag}_{stage}.json",
        "ids": base / "vision" / f"{dataset}_split.npz",
    }


def assert_done(paths, fingerprint):
    if not paths["log"].is_file():
        return False
    meta = json.loads(paths["log"].read_text(encoding="utf-8"))
    if meta["status"] != "complete":
        return False
    if meta["input_sha256"] != fingerprint:
        raise ValueError("Protocol differs from existing run. Use a fresh --out directory.")
    for k in ("scores", "weights", "ids"):
        if v.digest(paths[k]) != meta["output_sha256"][k]:
            raise ValueError(f"Missing or inconsistent {k}: {paths[k]}")
    return True


def execute(args, cfg, dataset, seed, x, y, parts, heldout):
    stage = args.stage
    split = "test" if stage == "test" else "val"
    paths = locations(args.out, stage, dataset, seed)
    for path in paths.values():
        path.parent.mkdir(exist_ok=True, parents=True)
    fp = {p.name: v.digest(p) for p in (CONFIG, Path(v.__file__), Path(__file__))}
    if stage == "test":
        val = locations(args.out, "val", dataset, seed)
        if not assert_done(val, fp):
            raise RuntimeError("Test requires the same seed's completed validation run.")
    if assert_done(paths, fp):
        print(f"Reusing verified {paths['scores'].name}", flush=True)
        return
    t0 = time.perf_counter()
    meta = dict(status="running", stage=stage, dataset=dataset, seed=seed,
                input_sha256=fp, environment=dict(python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                torch=torch.__version__, torch_threads=torch.get_num_threads(),
                interop_threads=torch.get_num_interop_threads()))
    print(json.dumps(meta), flush=True)
    record(paths["log"], meta)
    try:
        if not paths["ids"].exists():
            v.save_arrays(paths["ids"], **parts)
        with np.load(paths["ids"], allow_pickle=False) as ids:
            assert all(np.array_equal(ids[k], parts[k]) for k in parts)
        if stage == "test":
            model = v.restore(paths["weights"], cfg)
            eval_x, eval_y = heldout
            eval_id = np.arange(len(eval_y), dtype=np.int32)
            assert len(eval_id) == 10000
            meta["weights_origin"] = val["log"].name
        else:
            train_id, epochs = parts["train"], cfg["training"]["epochs"]
            if stage == "pilot":
                train_id = train_id[:cfg["pilot"]["train_n"]]
                epochs = cfg["pilot"]["epochs"]
            eval_id = parts["val"]
            eval_x, eval_y = x[eval_id], y[eval_id]
            assert not np.intersect1d(train_id, eval_id).size
            model, hist = v.train(x[train_id], y[train_id], cfg, seed, epochs)
            meta.update(train_n=len(train_id), history=hist, train_id_sha256=v.array_digest(train_id))
            v.save_arrays(paths["weights"], **{k: a.cpu().numpy() for k, a in model.state_dict().items()})
            model = v.restore(paths["weights"], cfg)
        meta["parameters"] = sum(p.numel() for p in model.parameters())
        batch = cfg["training"]["batch"]
        clean_cal = v.normalized(x[parts["cal"]])
        cal_score, cal_margin, _ = v.infer(model, clean_cal, batch)
        if stage == "test":
            with np.load(val["scores"], allow_pickle=False) as dev:
                for name, a in (("cal_score", cal_score), ("cal_margin", cal_margin)):
                    if not np.array_equal(dev[name], a):
                        raise ValueError("Calibration differs from validation run; check model and environment.")
        meta["latency"] = v.latency(model, clean_cal, cfg)
        clean = v.normalized(eval_x)
        condition_metrics, rows = {}, []
        for name in cfg["conditions"]:
            transformed = v.view(clean, cfg, dataset, split, name)
            score, margin, pred = v.infer(model, transformed, batch)
            assert score.shape == margin.shape == pred.shape == eval_y.shape
            assert np.all(margin <= score) and np.all(pred < 10)
            rows.append((score, margin, pred))
            condition_metrics[name] = dict(view_sha256=v.array_digest(transformed),
                                           n_correct=int(np.sum(pred == eval_y)),
                                           n=len(eval_y), accuracy=float(np.mean(pred == eval_y)),
                                           mean_msp=float(np.mean(score, dtype=np.float64)))
        if stage == "pilot" and condition_metrics["clean"]["accuracy"] <= .5:
            raise RuntimeError("Sanity pilot failed: clean validation accuracy at or below 50%.")
        score, margin, pred = (np.stack(column) for column in zip(*rows))
        v.save_arrays(paths["scores"], score=score, margin=margin, pred=pred,
                      y=eval_y, id=eval_id, cal_score=cal_score, cal_margin=cal_margin,
                      cal_id=parts["cal"], conditions=np.asarray(cfg["conditions"]))
        meta.update(status="complete", seconds=time.perf_counter()-t0,
                    condition_metrics=condition_metrics, id_sha256=v.array_digest(eval_id),
                    label_sha256=v.array_digest(eval_y),
                    output_sha256={k: v.digest(paths[k]) for k in ("scores", "weights", "ids")})
        record(paths["log"], meta)
        print(json.dumps(dict(dataset=dataset, stage=stage, seed=seed, seconds=meta["seconds"],
                              clean_acc=condition_metrics["clean"]["accuracy"],
                              output_sha256=meta["output_sha256"])), flush=True)
    except BaseException as exc:
        meta.update(status="failed", failure_type=type(exc).__name__, seconds=time.perf_counter()-t0)
        record(paths["log"], meta)
        raise


def main():
    cfg = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, choices=("pilot", "val", "test"))
    parser.add_argument("--dataset", choices=cfg["datasets"], default=None)
    parser.add_argument("--seed", type=int, default=None, choices=cfg["seeds"])
    parser.add_argument("--cache", type=Path, default=ROOT / "data" / "idx")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    parser.add_argument("--download", action="store_true",
                        help="Fetch missing public archives, accepting only pinned SHA-256.")
    args = parser.parse_args()
    torch.set_num_threads(cfg["training"]["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if args.stage == "pilot" and args.seed not in (None, cfg["pilot"]["seed"]):
        parser.error("The pilot has a prespecified seed.")
    for dataset in ([args.dataset] if args.dataset else cfg["datasets"]):
        x, y = v.idx(args.cache, cfg, dataset, "train", args.download)
        parts = v.split_origins(y, cfg)
        assert np.array_equal(np.sort(np.concatenate(list(parts.values()))), np.arange(len(y)))
        heldout = (v.idx(args.cache, cfg, dataset, "test", args.download)
                   if args.stage == "test" else None)
        seeds = [cfg["pilot"]["seed"]] if args.stage == "pilot" else cfg["seeds"]
        for seed in ([args.seed] if args.seed is not None else seeds):
            execute(args, cfg, dataset, seed, x, y, parts, heldout)


if __name__ == "__main__":
    main()
