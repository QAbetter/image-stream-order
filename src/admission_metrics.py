"""Evaluation follows mask creation. Labels never enter the threshold pipeline."""
from __future__ import annotations

import numpy as np


def block_counts(admit: np.ndarray, errors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if admit.shape != errors.shape or admit.ndim != 2:
        raise ValueError("expected equally shaped block matrices")
    return admit.sum(axis=1), (admit & errors).sum(axis=1)


def summarize(counts: np.ndarray, wrong: np.ndarray, all_wrong: np.ndarray, b: int,
              target: float, offsets: np.ndarray) -> dict:
    """Compute rates within one stream; None means there is no denominator."""
    if not (counts.shape == wrong.shape == all_wrong.shape == offsets.shape):
        raise ValueError("expected matching block dimensions")
    if np.any((wrong < 0) | (wrong > counts) | (wrong > all_wrong) |
              (counts > b) | (all_wrong - wrong > b - counts)):
        raise ValueError("inconsistent admission counts")
    T = counts.size
    n = T * b
    k = int(counts.sum())
    misses = int(wrong.sum())
    residual = counts.astype(float) / b - target
    absolute = abs(residual)
    onset = (offsets == 0) & (np.arange(T) > 0)
    steady = offsets > 0
    coverage = k / n
    local_gap = float(absolute.mean())
    global_gap = abs(coverage - target)
    excess = float(np.maximum(residual, 0).mean())
    deficit = float(np.maximum(-residual, 0).mean())
    if abs(local_gap - global_gap - 2 * min(excess, deficit)) > 1e-12:
        raise ValueError("cancellation identity failed")
    return {
        "n_blocks": T, "block_size": b, "n": n, "accepted": k,
        "accepted_errors": misses, "all_errors": int(all_wrong.sum()),
        "coverage": coverage, "risk": misses / k if k else None,
        "wrong_admission_rate": misses / n, "signed_gap": coverage - target,
        "global_gap": global_gap, "local_gap": local_gap,
        "cancellation": 2 * min(excess, deficit), "excess": excess, "deficit": deficit,
        "onset_gap": float(absolute[onset].mean()) if onset.any() else None,
        "steady_gap": float(absolute[steady].mean()) if steady.any() else None,
    }


def paired_counts(blocked: np.ndarray, interleaved: np.ndarray, errors: np.ndarray) -> dict:
    """All inputs must be Boolean and aligned on the *same origin IDs*."""
    if (blocked.shape != interleaved.shape or blocked.shape != errors.shape
            or any(a.dtype != np.bool_ for a in (blocked, interleaved, errors))):
        raise ValueError("expected aligned Boolean arrays")
    n = blocked.size
    cells = {"both": blocked & interleaved, "neither": ~blocked & ~interleaved,
             "blocked_only": blocked & ~interleaved, "interleaved_only": ~blocked & interleaved}
    out = {"n": n}
    out.update({k: int(v.sum()) for k, v in cells.items()})
    out.update({"errors_" + k: int((v & errors).sum()) for k, v in cells.items()})
    union = n - out["neither"]
    out["jaccard"] = out["both"] / union if union else None
    out["flip_rate"] = (out["blocked_only"] + out["interleaved_only"]) / n
    return out


def align(first, second) -> np.ndarray:
    """Return flat indices that put second schedule into first schedule's order."""
    a = first.origin.ravel()
    b = second.origin.ravel()
    if len(a) != len(b) or np.unique(a).size != a.size or np.unique(b).size != b.size:
        raise ValueError("origins must be unique")
    inv = np.empty(len(a), dtype=int)
    inv[np.argsort(a)] = np.argsort(b)
    if (not np.array_equal(a, b[inv]) or
            not np.array_equal(first.condition.ravel(), second.condition.ravel()[inv])):
        raise ValueError("the views or origins do not match")
    return inv
