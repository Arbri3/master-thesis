"""
Synthetic cluster generators in R^2 for testing the MSR algorithm.

We provide several datasets:
  * Easy "well-separated" cases (gaussian_blobs, rings).
  * Cases that show MSR's defining strength (unequal_blobs).
  * Hard *overlapping* cases — these are the ones where the (3+epsilon)
    approximation actually has to do work, because the natural ground-
    truth clusters have non-empty intersection of their balls.

For every dataset we return:
    X       -- (n, 2) array of points
    k       -- target number of clusters
    truth   -- (n,) array of integer ground-truth labels (or None)
"""
from __future__ import annotations
import numpy as np

# ---------------------------------------------------------------------------
# Easy cases (kept for reference)
# ---------------------------------------------------------------------------

def gaussian_blobs(seed: int = 0):
    """Three well-separated equal blobs."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [5.0, 8.0]])
    pts, lbl = [], []
    for c_idx, c in enumerate(centres):
        pts.append(c + rng.normal(scale=0.7, size=(10, 2)))
        lbl.append(np.full(10, c_idx))
    return np.vstack(pts), 3, np.concatenate(lbl)


def unequal_blobs(seed: int = 1):
    """Medium blob + two tight blobs (k-Center vs MSR contrast)."""
    rng = np.random.default_rng(seed)
    big    = np.array([0.0, 0.0]) + rng.normal(scale=0.9,  size=(18, 2))
    small1 = np.array([8.0, 0.0]) + rng.normal(scale=0.25, size=(6, 2))
    small2 = np.array([4.0, 6.5]) + rng.normal(scale=0.25, size=(6, 2))
    truth = np.concatenate([np.full(18, 0), np.full(6, 1), np.full(6, 2)])
    return np.vstack([big, small1, small2]), 3, truth


def rings(seed: int = 3):
    """Two ring point clouds."""
    rng = np.random.default_rng(seed)
    th = np.linspace(0, 2*np.pi, 14, endpoint=False)
    r1 = np.column_stack([np.cos(th), np.sin(th)])
    r2 = 0.7*np.column_stack([np.cos(th), np.sin(th)]) + np.array([5.0, 0.0])
    pts = np.vstack([r1, r2]) + rng.normal(scale=0.05, size=(28, 2))
    truth = np.concatenate([np.zeros(14, int), np.ones(14, int)])
    return pts, 2, truth


# ---------------------------------------------------------------------------
# Hard cases with overlap
# ---------------------------------------------------------------------------

def overlapping_blobs(seed: int = 10):
    """Three Gaussian blobs whose 1-sigma circles already overlap.

    Here the *ground-truth* balls share area, so any ball-cover
    necessarily contains stray points from neighbouring clusters.
    """
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [3.0, 0.0], [1.5, 2.6]])
    sizes   = [12, 12, 12]
    pts, lbl = [], []
    for c_idx, (c, n) in enumerate(zip(centres, sizes)):
        pts.append(c + rng.normal(scale=1.1, size=(n, 2)))
        lbl.append(np.full(n, c_idx))
    return np.vstack(pts), 3, np.concatenate(lbl)


def heavy_overlap(seed: int = 11):
    """Two blobs that strongly overlap plus a third tight far-away blob.

    Designed so the MSR optimum has to make a trade-off between
    'one big merged ball + one tight ball' and 'three smaller balls'.
    """
    rng = np.random.default_rng(seed)
    a = np.array([0.0, 0.0]) + rng.normal(scale=1.4, size=(14, 2))
    b = np.array([2.0, 0.5]) + rng.normal(scale=1.4, size=(14, 2))
    c = np.array([8.5, 5.0]) + rng.normal(scale=0.3, size=(8, 2))
    truth = np.concatenate([np.zeros(14, int), np.ones(14, int),
                            np.full(8, 2)])
    return np.vstack([a, b, c]), 3, truth


def chain_blobs(seed: int = 12):
    """Four blobs arranged in a chain so consecutive ones overlap.

    Connected components of overlapping balls quickly merge to one.
    """
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [2.5, 0.0], [5.0, 0.0], [7.5, 0.0]])
    pts, lbl = [], []
    for c_idx, c in enumerate(centres):
        pts.append(c + rng.normal(scale=0.9, size=(8, 2)))
        lbl.append(np.full(8, c_idx))
    return np.vstack(pts), 4, np.concatenate(lbl)


def mixed_scales(seed: int = 13):
    """One sprawling cloud + two tight clumps placed *inside* its envelope.

    Looks impossible by eye -- many points of the small clumps are also
    inside the big cluster's natural ball.
    """
    rng = np.random.default_rng(seed)
    big    = np.array([0.0, 0.0]) + rng.normal(scale=2.5, size=(20, 2))
    tight1 = np.array([1.5, 1.5]) + rng.normal(scale=0.2, size=(7, 2))
    tight2 = np.array([-1.0, -1.5]) + rng.normal(scale=0.2, size=(7, 2))
    truth = np.concatenate([np.zeros(20, int), np.ones(7, int),
                            np.full(7, 2)])
    return np.vstack([big, tight1, tight2]), 3, truth


def half_moons(seed: int = 14):
    """Two interleaved half-moons (the textbook hard k-Means case)."""
    rng = np.random.default_rng(seed)
    n = 14
    th = np.linspace(0, np.pi, n)
    upper = np.column_stack([np.cos(th), np.sin(th)])
    lower = np.column_stack([1.0 - np.cos(th), 0.5 - np.sin(th)])
    pts = np.vstack([upper, lower]) + rng.normal(scale=0.07, size=(2*n, 2))
    truth = np.concatenate([np.zeros(n, int), np.ones(n, int)])
    return pts, 2, truth


def two_lines(seed: int = 2):
    """Two parallel narrow lines (kept for the 'weird' MSR demo)."""
    rng = np.random.default_rng(seed)
    line1 = np.column_stack([np.linspace(0, 8, 12),
                             rng.normal(scale=0.15, size=12)])
    line2 = np.column_stack([np.linspace(0, 8, 12),
                             3.0 + rng.normal(scale=0.15, size=12)])
    truth = np.concatenate([np.zeros(12, int), np.ones(12, int)])
    return np.vstack([line1, line2]), 2, truth


# ---------------------------------------------------------------------------
# Tiny instances -- small enough that exact OPT can be computed by k^n
# enumeration.  We use these to pin down the *realised* approximation ratio.
# ---------------------------------------------------------------------------

def tiny_overlap(seed: int = 20):
    """3 small overlapping blobs; n = 12 so 3^12 enumeration is fast."""
    rng = np.random.default_rng(seed)
    a = np.array([0.0, 0.0]) + rng.normal(scale=0.7, size=(4, 2))
    b = np.array([1.5, 0.0]) + rng.normal(scale=0.7, size=(4, 2))
    c = np.array([0.7, 1.3]) + rng.normal(scale=0.7, size=(4, 2))
    truth = np.concatenate([np.zeros(4, int), np.ones(4, int), np.full(4, 2)])
    return np.vstack([a, b, c]), 3, truth


def tiny_separated(seed: int = 21):
    """3 small clean blobs; n = 12 so exact OPT is fast."""
    rng = np.random.default_rng(seed)
    a = np.array([0.0, 0.0]) + rng.normal(scale=0.4, size=(4, 2))
    b = np.array([4.0, 0.0]) + rng.normal(scale=0.4, size=(4, 2))
    c = np.array([2.0, 3.5]) + rng.normal(scale=0.4, size=(4, 2))
    truth = np.concatenate([np.zeros(4, int), np.ones(4, int), np.full(4, 2)])
    return np.vstack([a, b, c]), 3, truth


def tiny_two_overlap(seed: int = 22):
    """k = 2, n = 14 -- 2^14 = 16k assignments to enumerate."""
    rng = np.random.default_rng(seed)
    a = np.array([0.0, 0.0]) + rng.normal(scale=1.0, size=(7, 2))
    b = np.array([2.0, 0.0]) + rng.normal(scale=1.0, size=(7, 2))
    truth = np.concatenate([np.zeros(7, int), np.ones(7, int)])
    return np.vstack([a, b]), 2, truth


DATASETS = {
    # tiny -- exact OPT computable
    "tiny_separated":      tiny_separated,
    "tiny_overlap":        tiny_overlap,
    "tiny_two_overlap":    tiny_two_overlap,
    # easy / sanity-check
    "gaussian_blobs":      gaussian_blobs,
    "rings":               rings,
    "two_lines":           two_lines,
    "unequal_blobs":       unequal_blobs,
    # hard / overlapping
    "overlapping_blobs":   overlapping_blobs,
    "heavy_overlap":       heavy_overlap,
    "chain_blobs":         chain_blobs,
    "mixed_scales":        mixed_scales,
    "half_moons":          half_moons,
}
