"""Frozen clean CNN and synthetic views that retain stored labels.

Some shifts obscure semantic content; retaining a label does not assert that a viewer can recognize it.
No controller or threshold policy lives here. The only inputs are public IDX
data, a frozen JSON config, and an explicitly selected seed and data split.
"""
import hashlib
import gzip
import json
from pathlib import Path
import struct
import time
import urllib.request

import numpy as np
from scipy.ndimage import gaussian_filter
from sklearn.model_selection import train_test_split
import torch
from torch import nn


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_digest(a):
    """SHA-256 over contiguous array bytes; shapes and dtypes declared separately."""
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def source_file(cache, cfg, dataset, filename, download=False):
    expected = cfg["sources"][dataset]["sha256"][filename]
    path = Path(cache) / dataset / filename
    if not path.exists() and download:
        path.parent.mkdir(parents=True, exist_ok=True)
        failures = []
        for mirror in cfg["sources"][dataset]["mirrors"]:
            try:
                with urllib.request.urlopen(mirror + filename, timeout=90) as handle:
                    data = handle.read()
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError("SHA256 mismatch")
                path.write_bytes(data)
                break
            except (OSError, ValueError) as exc:
                failures.append(f"{mirror} ({exc})")
        else:
            raise RuntimeError("Could not fetch verified file: " + "; ".join(failures))
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Pass --download or populate the verified cache.")
    if digest(path) != expected:
        raise ValueError(f"Digest mismatch for {filename}; do not use this file.")
    return path


def idx(cache, cfg, dataset, partition, download=False):
    prefix, n = {"train": ("train", 60000), "test": ("t10k", 10000)}[partition]
    def read(name, image):
        path = source_file(cache, cfg, dataset, prefix + name, download)
        with gzip.open(path, "rb") as f:
            dims = (2051, n, 28, 28) if image else (2049, n)
            if struct.unpack(">" + "I" * len(dims), f.read(4 * len(dims))) != dims:
                raise ValueError(f"Incorrect IDX header: {path.name}")
            return np.frombuffer(f.read(), dtype=np.uint8).reshape(dims[1:])
    x, y = read("-images-idx3-ubyte.gz", True), read("-labels-idx1-ubyte.gz", False)
    if not np.array_equal(np.unique(y), np.arange(10)):
        raise ValueError("Expected ten classes")
    return x, y


def split_origins(labels, cfg):
    train, rest = train_test_split(
        np.arange(len(labels), dtype=np.int32), test_size=cfg["cal_n"] + cfg["val_n"],
        random_state=cfg["split_seed"], stratify=labels,
    )
    cal, val = train_test_split(
        rest, test_size=cfg["val_n"], random_state=cfg["split_seed"] + 1, stratify=labels[rest],
    )
    return dict(train=train, cal=cal, val=val)


def view(x, cfg, dataset, split, name):
    """One paired condition from [N,28,28], no label-dependent operations."""
    if name == "clean":
        return x
    if name not in cfg["conditions"]:
        raise ValueError(name)
    family, severity = name[:-1], int(name[-1]) - 1
    gen = np.random.default_rng(np.random.SeedSequence([
        cfg["view_seed"], cfg["datasets"].index(dataset),
        {"val": 1, "test": 2}[split], ["noise", "blur", "translate"].index(family),
    ]))
    if family == "noise":
        z = gen.standard_normal(x.shape, dtype=np.float32)
        return np.clip(x + z * cfg["gaussian_noise_sigma"][severity], 0, 1)
    if family == "blur":
        sigma = cfg["gaussian_blur_sigma"][severity]
        return gaussian_filter(x, sigma=(0, sigma, sigma), mode="reflect", truncate=4.0)
    if family == "translate":
        d = cfg["translation_px"][severity]
        direction = gen.integers(0, 4, size=x.shape[0])
        shifted = np.zeros_like(x)
        for axis in range(4):
            k = direction == axis
            if axis == 0:
                shifted[k, d:, :] = x[k, :-d, :]
            elif axis == 1:
                shifted[k, :-d, :] = x[k, d:, :]
            elif axis == 2:
                shifted[k, :, d:] = x[k, :, :-d]
            else:
                shifted[k, :, :-d] = x[k, :, d:]
        return shifted
    raise ValueError(name)


def network(cfg):
    h = cfg["training"]
    c1, c2 = h["channels"]
    return nn.Sequential(
        nn.Conv2d(1, c1, kernel_size=5, stride=2, padding=2), nn.ReLU(),
        nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1), nn.ReLU(),
        nn.Flatten(), nn.Linear(7 * 7 * c2, h["hidden"]), nn.ReLU(), nn.Linear(h["hidden"], 10)
    )


def normalized(x):
    return x.astype(np.float32) / np.float32(255.0)


def train(x_u8, labels, cfg, seed, epochs):
    h = cfg["training"]
    torch.manual_seed(seed)
    perm_gen = torch.Generator().manual_seed(seed + 10000)
    model = network(cfg)
    x = torch.from_numpy(normalized(x_u8)).unsqueeze(1)
    y = torch.from_numpy(labels.astype(np.int64))
    optimizer = torch.optim.AdamW(model.parameters(), lr=h["lr"], weight_decay=h["weight_decay"])
    model.train()
    history = []
    for epoch in range(epochs):
        t0 = time.perf_counter()
        total_loss = 0.0
        for ids in torch.randperm(len(y), generator=perm_gen).split(h["batch"]):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(x[ids]), y[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite training loss")
            total_loss += float(loss.detach()) * len(ids)
            loss.backward()
            optimizer.step()
        log = dict(epoch=epoch + 1, mean_update_loss=total_loss / len(y), seconds=time.perf_counter() - t0)
        print(json.dumps(log), flush=True)
        history.append(log)
    return model.eval(), history


@torch.inference_mode()
def score_tensor(model, x):
    probs = model(x).softmax(dim=1)
    top = probs.topk(2, dim=1).values
    return top[:, 0], top[:, 0] - top[:, 1], probs.argmax(dim=1)


@torch.inference_mode()
def infer(model, x, batch):
    x = torch.from_numpy(np.ascontiguousarray(x)).unsqueeze(1)
    pieces = [score_tensor(model, sub) for sub in x.split(batch)]
    score, margin, pred = [torch.cat(col).numpy() for col in zip(*pieces)]
    for v in (score, margin):
        if not np.isfinite(v).all() or not ((v >= 0) & (v <= 1)).all():
            raise ValueError("Invalid confidence")
    return score, margin, pred.astype(np.uint8)


@torch.inference_mode()
def latency(model, clean, cfg):
    timing = cfg["timing"]
    x = torch.from_numpy(np.ascontiguousarray(clean[:timing["batch"]])).unsqueeze(1)
    for _ in range(timing["warmup"]):
        score_tensor(model, x)
    milliseconds = []
    for _ in range(timing["repeats"]):
        t0 = time.perf_counter_ns()
        score_tensor(model, x)
        milliseconds.append((time.perf_counter_ns() - t0) / 1e6)
    return dict(batch=len(x), warmup=timing["warmup"], repeats=timing["repeats"],
                min_ms=float(min(milliseconds)), median_ms=float(np.median(milliseconds)),
                p95_ms=float(np.percentile(milliseconds,95)), raw_ms=milliseconds)


def save_arrays(path, **arrays):
    # Atomic within a destination directory; no model object, no pickle.
    temp = path.with_suffix(".partial.npz")
    np.savez_compressed(temp, **arrays)
    temp.replace(path)


def restore(path, cfg):
    model = network(cfg)
    with np.load(path, allow_pickle=False) as z:
        model.load_state_dict({k: torch.from_numpy(z[k]) for k in z.files})
    return model.eval()
