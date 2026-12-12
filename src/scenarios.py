"""Fixed origin/view assignments, paired counterfactual temporal orders.

The inputs are one scored public dataset split. The very same image-condition
pairs are presented under either ordering, to all classifiers and score rules.
The policy never receives identifiers, condition labels, or correctness labels.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Scenario:
    origin: np.ndarray       # [T,B] local row numbers, not class labels
    condition: np.ndarray    # [T,B]
    episode_offset: np.ndarray  # [T], 0=onset, -1=undefined


def make_orders(n_origins: int, split: str, order: int, cfg: dict) -> dict[str, Scenario]:
    """Draw one reproducible pair of schedules on the same, fixed population.

    Assignment precedes the order draw and is fixed even across draw numbers.
    Each sweep uses the same pairs in both schedules. Each origin is used once.
    RNGs are separated by split and purpose, and shared across model seeds.
    """
    sweeps = cfg["split_sweeps"][split]
    n_cond = len(cfg["conditions"])
    episode = cfg["episode_blocks"]
    b = cfg["block_size"]
    slice_n = episode * b
    count = sweeps * n_cond * slice_n
    if n_origins < count or n_cond < 2:
        raise ValueError("not enough origins or conditions for balanced episodes")
    base = [cfg["base_seed"], {"val": 0, "test": 1}[split]]

    def rand(*tag):
        return np.random.default_rng(np.random.SeedSequence(base + list(tag)))

    assigned = rand(0).permutation(n_origins)[:count].reshape(n_cond, -1)
    rng = rand(1, order)
    # No resampling: independently shuffle each condition's pool for this draw.
    pools = np.stack([rng.permutation(a) for a in assigned]).reshape(n_cond, sweeps, slice_n)
    prev = None
    pairs = []
    for sweep in range(sweeps):
        permutation = rng.permutation(n_cond)
        while prev is not None and permutation[0] == prev:
            permutation = rng.permutation(n_cond)
        prev = permutation[-1]
        pairs.append((pools[permutation, sweep, :].reshape(-1),
                      np.repeat(permutation, slice_n)))
    blocked = np.stack([np.stack(pair) for pair in pairs], axis=0)   # [S,2,C*E*B]
    interleaved = np.empty_like(blocked)
    inter_rng = rand(2, order)
    for j, sweep in enumerate(blocked):
        interleaved[j] = sweep[:, inter_rng.permutation(sweep.shape[1])]
    n_blocks = count // b
    offsets = np.tile(np.arange(episode), n_cond * sweeps)
    return {
        "blocked": Scenario(blocked[:, 0].reshape(n_blocks, b),
                            blocked[:, 1].reshape(n_blocks, b), offsets),
        "interleaved": Scenario(interleaved[:, 0].reshape(n_blocks, b),
                                interleaved[:, 1].reshape(n_blocks, b),
                                np.full(n_blocks, -1, dtype=int)),
    }


def random_ranks(split: str, order: int, shape: tuple[int, int], cfg: dict) -> np.ndarray:
    """An independent, presampled quota ordering, not a confidence threshold."""
    rng = np.random.default_rng(np.random.SeedSequence(
        [cfg["base_seed"], {"val": 0, "test": 1}[split], 3, order]))
    # Each row is a permutation of 0,...,B-1; prefixes are nested for two targets.
    return rng.permuted(np.broadcast_to(np.arange(shape[1]), shape), axis=1)
