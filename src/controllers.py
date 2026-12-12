"""Causal controllers for a prescribed acceptance fraction, not risk control.

The offline vectorization uses strictly past blocks to choose each threshold.
No routine in the policy path consumes a label; metrics are downstream only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


@dataclass(frozen=True)
class Decisions:
    accepted: np.ndarray  # bool [n_blocks, block_size]
    cutoff: np.ndarray    # [n_blocks], NaN for exact quota controls
    window: np.ndarray    # selected history size at each block, 0 for initialization
    scan_stat: np.ndarray # maximum standardized discrepancy, 0 if not scanned


def quota(c: float, size: int) -> int:
    if not 0 < c < 1 or size < 1:
        raise ValueError("target must lie in (0,1) and size must be positive")
    # nextafter removes a single floating point ulp above an exact integer.
    return max(1, math.ceil(float(np.nextafter(c * size, 0))))


def top_cut(x: np.ndarray, c: float) -> np.ndarray:
    """k-th largest, with equality accepted (no hidden tie trimming)."""
    k = quota(c, x.shape[-1])
    return np.partition(x, -k, axis=-1)[..., -k]


def scan_choice(hist: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scan every temporal split of past h blocks in independent windows.

    hist: shape [windows,h,B], oldest first. The null variance is the univariate
    hypergeometric variance for a suffix count *given* the pooled exceedance
    count. The selected maximum statistic is NOT a hypothesis test.
    """
    n, h, b = hist.shape
    full = top_cut(hist.reshape(n, -1), c)
    if h == 1:
        return full, np.ones(n, dtype=int), np.zeros(n)
    marks = (hist >= full[:, None, None]).sum(axis=2)
    total = h * b
    p = marks.sum(axis=1, keepdims=True) / total
    suffix_n = b * np.arange(1, h)
    suffix_hits = marks[:, ::-1].cumsum(axis=1)[:, :-1]
    variance = suffix_n * p * (1 - p) * (total - suffix_n) / (total - 1)
    z = np.divide(abs(suffix_hits - suffix_n * p), np.sqrt(variance),
                  out=np.zeros_like(variance), where=variance > 0)
    # np.argmax resolves equal maxima in favor of the shortest suffix.
    return full, 1 + np.argmax(z, axis=1), z.max(axis=1)


def ew_cut(hist: np.ndarray, c: float, decay: float) -> np.ndarray:
    """Weighted empirical survival quantile; newest block has weight 1."""
    n, h, b = hist.shape
    x = hist.reshape(n, -1)
    weight = np.repeat(decay ** np.arange(h - 1, -1, -1, dtype=float), b)
    rank = np.argsort(-x, axis=1, kind="stable")
    crossing = np.cumsum(weight[rank], axis=1) >= c * weight.sum()
    k = np.argmax(crossing, axis=1)
    return x[np.arange(n), rank[np.arange(n), k]]


def past_decisions(scores: np.ndarray, calibration: np.ndarray, c: float,
                   random_rank: np.ndarray, cfg: dict) -> dict[str, Decisions]:
    """All causal policies and two exact quota controls for a single stream.

    The clean prior initializes each causal policy at t=0. The scan's pooled
    historical distribution is the prior at t>0; a change trigger discounts
    its older prefix completely, never conditioning on the current block.
    """
    x = np.asarray(scores, dtype=float)
    cal = np.asarray(calibration, dtype=float)
    if x.ndim != 2 or cal.ndim != 1 or not cal.size or not x.size:
        raise ValueError("expected nonempty 2D score stream and 1D calibration")
    if (not np.isfinite(x).all() or not np.isfinite(cal).all() or
            x.min() < 0 or x.max() > 1 or cal.min() < 0 or cal.max() > 1):
        raise ValueError("need finite normalized [0,1] confidence scores")
    T, B = x.shape
    prior = float(top_cut(cal, c))
    zero = np.zeros(T)
    ticks = np.arange(T)
    answer = {}

    def from_cut(name, threshold, window=None, stat=None):
        answer[name] = Decisions(x >= threshold[:, None], threshold,
                                 np.zeros(T, dtype=int) if window is None else window,
                                 zero if stat is None else stat)

    from_cut("fixed", np.full(T, prior))
    # Every row cutoff[h,t] is computed solely using x[t-h:t]. No padding:
    # short histories during warm-up select their actual length directly.
    max_h = max(8, cfg["scan_max_blocks"], cfg["ew_max_blocks"])
    cuts = np.full((max_h + 1, T), prior)
    best = np.zeros((max_h + 1, T), dtype=int)
    stat = np.zeros_like(cuts)
    ew = np.full(T, prior)
    ew_h = cfg["ew_max_blocks"]
    for h in range(1, min(T, max_h + 1)):
        hist = sliding_window_view(x[:-1], (h, B))[:, 0]   # row 0 = x[0:h], used at t=h
        # Only score all windows where necessary. Within a fixed scan window
        # every suffix cutoff candidate is cached for vectorized lookup.
        cuts[h, h:] = top_cut(hist.reshape(T - h, -1), c)
        if h <= ew_h:
            stop = T if h == ew_h else h + 1
            ew[h:stop] = ew_cut(hist[:stop - h], c, cfg["ew_decay"])
        if h in (2, 8, cfg["scan_max_blocks"]):
            stop = T
        else:
            stop = h + 1
        _, best[h, h:stop], stat[h, h:stop] = scan_choice(hist[:stop - h], c)
    for h in (1, 4):
        count = np.minimum(ticks, h)
        from_cut(f"lag{h}", cuts[count, ticks], count)
    from_cut("ew", ew, np.minimum(ticks, ew_h))
    for name, gain in [("sgd", cfg["sgd_eta"]), ("sgd_slow", cfg["sgd_eta_sensitivity"][0]),
                       ("sgd_fast", cfg["sgd_eta_sensitivity"][1])]:
        threshold = np.empty(T)
        threshold[0] = prior
        for t in range(1, T):
            rate = np.count_nonzero(x[t-1] >= threshold[t-1]) / B
            threshold[t] = min(1.0, max(0.0, threshold[t-1] + gain * (rate - c)))
        from_cut(name, threshold)
    H, z0 = cfg["scan_max_blocks"], cfg["scan_z"]
    for name, h, z in [("scan", H, z0), ("scan_z1", H, 1), ("scan_z3", H, 3),
                       ("scan_h2", 2, z0), ("scan_h8", 8, z0)]:
        count = np.minimum(ticks, h)
        discrepancy = stat[count, ticks]
        used = np.where(discrepancy > z, best[count, ticks], count)
        from_cut(name, cuts[used, ticks], used, discrepancy)
    # Non-threshold references: random ranks are independently drawn before
    # seeing any data. The noncausal score quota knows the full current block
    # and resolves boundary ties by arrival index. It is NOT an accuracy oracle.
    k = quota(c, B)
    if random_rank.shape != x.shape:
        raise ValueError("random ranks must match stream shape")
    rank_idx = np.argsort(-x, axis=1, kind="stable")[:, :k]
    top = np.zeros(x.shape, dtype=bool)
    top[ticks[:, None], rank_idx] = True
    for name, mask in [("random", random_rank < k), ("oracle", top)]:
        answer[name] = Decisions(mask, np.full(T, np.nan), np.zeros(T, dtype=int), zero)
    return answer


def replay_online(name: str, x: np.ndarray, clean_cutoff: float, c: float,
                  cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Direct block loop for causal policies and wall-clock measurements only.

    All masks in the study are evaluated with past_decisions. This small
    alternative, sequential implementation additionally checks their replay.
    The clean cutoff is supplied once at initialization, outside the timer.
    """
    T, b = x.shape
    thresholds = np.empty(T, float)
    accepted = np.empty_like(x, dtype=bool)
    q = clean_cutoff
    for t in range(T):
        if t:
            if name == "fixed":
                pass
            elif name == "sgd":
                r = np.count_nonzero(accepted[t-1]) / b
                q = min(1., max(0., q + cfg["sgd_eta"] * (r - c)))
            elif name in ("lag1", "lag4"):
                h = min(t, 1 if name == "lag1" else 4)
                q = top_cut(x[t-h:t].ravel(), c)
            elif name == "ew":
                h = min(t, cfg["ew_max_blocks"])
                q = ew_cut(x[None, t-h:t], c, cfg["ew_decay"])[0]
            elif name == "scan":
                h = min(t, cfg["scan_max_blocks"])
                pooled, suffix_len, z = scan_choice(x[None, t-h:t], c)
                q = (top_cut(x[t-suffix_len[0]:t].ravel(), c)
                     if z[0] > cfg["scan_z"] else pooled[0])
            else:
                raise ValueError(f"unknown causal policy {name}")
        thresholds[t] = q
        accepted[t] = x[t] >= q
    return thresholds, accepted
