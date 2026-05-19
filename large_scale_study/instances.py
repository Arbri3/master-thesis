"""
Instance generators for the large-scale benchmark (n = 50, 100, 150, 200).
"""
from __future__ import annotations
import numpy as np


def random_uniform(n: int, k: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 10, (n, 2))


def gaussian_blobs(n: int, k: int, seed: int = 0) -> np.ndarray:
    """k+1 random Gaussian blobs with varying spread (n total points)."""
    rng = np.random.default_rng(seed)
    n_blobs = k + 1
    centres = rng.uniform(0, 12, (n_blobs, 2))
    # ensure clusters not too close
    for _ in range(50):
        ok = True
        for i in range(n_blobs):
            for j in range(i+1, n_blobs):
                if np.linalg.norm(centres[i] - centres[j]) < 2.0:
                    centres[j] = rng.uniform(0, 12, 2)
                    ok = False
        if ok: break
    sizes = rng.integers(low=2, high=2 + n // n_blobs, size=n_blobs)
    sizes = np.maximum(sizes, 1)
    sizes = (sizes * n / sizes.sum()).astype(int)
    sizes[-1] += n - sizes.sum()
    scales = rng.uniform(0.2, 0.7, n_blobs)
    out = []
    for c, s, sc in zip(centres, sizes, scales):
        if s > 0:
            out.append(c + rng.normal(scale=sc, size=(s, 2)))
    return np.vstack(out)[:n]


def k_plus_one_clumps(n: int, k: int, seed: int = 0,
                      separation: float = 4.0,
                      tightness: float = 0.15) -> np.ndarray:
    """The hardest LP-stressing family: exactly k+1 tight clumps."""
    rng = np.random.default_rng(seed)
    n_clumps = k + 1
    # place clump centres on a circle of radius `separation`
    th = np.linspace(0, 2*np.pi, n_clumps, endpoint=False)
    centres = separation * np.column_stack([np.cos(th), np.sin(th)])
    centres = centres + rng.normal(scale=0.05, size=centres.shape)
    per = n // n_clumps
    out = []
    for c in centres:
        out.append(c + rng.normal(scale=tightness, size=(per, 2)))
    # fill remainder
    for _ in range(n - n_clumps * per):
        c = centres[rng.integers(n_clumps)]
        out.append(c + rng.normal(scale=tightness, size=(1, 2)))
    return np.vstack(out)[:n]


def regular_polygon_n(n: int, k: int, seed: int = 0) -> np.ndarray:
    """Plain regular polygon (no noise) with n vertices."""
    th = np.linspace(0, 2*np.pi, n, endpoint=False)
    return np.column_stack([np.cos(th), np.sin(th)])


GENERATORS = {
    "uniform":            random_uniform,
    "gaussian_blobs":     gaussian_blobs,
    "k_plus_one_clumps":  k_plus_one_clumps,
    "regular_polygon":    regular_polygon_n,
}
