"""
Reference solvers for the MSR objective.

We provide three:

  exact_msr_partition(X, k)
      TRUE exact OPT.  Enumerates all partitions of the n points into
      <= k non-empty groups (using the standard k^n labelling), and for
      each part picks the smallest enclosing ball whose centre lies in X.
      Cost: O(k^n * n).  Practical only for n <= ~14 with k=3.

  upper_bound_centres_subset(X, k)
      HEURISTIC upper bound on OPT.  Tries every subset of <= k centres
      in X; for each subset, every point is assigned to its nearest
      centre and the per-cluster radius is max distance.
      Returns a valid solution (so its cost is >= OPT) but is NOT exact.
      Cost: O(C(n, k) * n).  Practical for n <= ~25 with k=3.

  best_reference(X, k)
      Calls the exact solver if n is small enough, otherwise falls back
      to the heuristic upper bound. Returns (cost, centre_indices,
      assignment, label) where label says which solver was used.
"""
from __future__ import annotations
from itertools import combinations, product
from typing import List, Tuple, Optional
import numpy as np


def _pairwise(X: np.ndarray) -> np.ndarray:
    return np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)


# ---------------------------------------------------------------------------
# True exact OPT  (cost is k^n)
# ---------------------------------------------------------------------------

def _smallest_enclosing_centre(points_idx, X, D):
    """For a subset of point indices, find centre i in X (any!) and
       radius r = max d(i, j) such that r is minimal."""
    pts = list(points_idx)
    if not pts:
        return -1, 0.0
    best_r = float("inf")
    best_i = pts[0]
    for i in range(len(X)):
        r = float(D[i, pts].max())
        if r < best_r:
            best_r = r
            best_i = i
    return best_i, best_r


def exact_msr_partition(X: np.ndarray, k: int):
    """Enumerate all assignments of points to {0, ..., k-1} (k^n).

    Vectorised inner loop: for a fixed assignment, computing the smallest
    enclosing ball per cluster is O(n^2). Over k^n assignments that gives
    O(k^n * n^2) -- the bottleneck.
    """
    n = len(X)
    D = _pairwise(X).astype(np.float32)        # (n, n)

    best_sum = float("inf")
    best_centres: List[int] = []
    best_assign = np.zeros(n, dtype=int)

    for assignment in product(range(k), repeat=n):
        a = np.asarray(assignment, dtype=np.int8)
        s = 0.0
        centres = [-1] * k
        for c_idx in range(k):
            mask = a == c_idx
            if not mask.any():
                continue
            # for each candidate centre i: max distance to members
            Dm = D[:, mask]                    # (n_centres, |cluster|)
            r_per_centre = Dm.max(axis=1)      # (n_centres,)
            ci = int(r_per_centre.argmin())
            centres[c_idx] = ci
            s += float(r_per_centre[ci])
            if s >= best_sum:
                break       # already worse, prune
        if s < best_sum:
            best_sum = s
            best_centres = list(centres)
            best_assign = a.astype(int).copy()
    return best_sum, best_centres, best_assign


# ---------------------------------------------------------------------------
# Heuristic upper bound on OPT  (cost is C(n,k))
# ---------------------------------------------------------------------------

def upper_bound_centres_subset(X: np.ndarray, k: int):
    """Try every subset of <= k centres; nearest-centre assignment."""
    n = len(X)
    D = _pairwise(X)

    best_sum = float("inf")
    best_centres: List[int] = []
    best_assign = np.zeros(n, dtype=int)

    for ell in range(1, k + 1):
        for centres in combinations(range(n), ell):
            d_to_centres = D[:, list(centres)]
            assign = np.argmin(d_to_centres, axis=1)
            radii = np.zeros(ell)
            for c_idx in range(ell):
                pts = np.where(assign == c_idx)[0]
                if len(pts) == 0:
                    continue
                radii[c_idx] = float(d_to_centres[pts, c_idx].max())
            s = float(radii.sum())
            if s < best_sum:
                best_sum = s
                best_centres = list(centres)
                best_assign = assign.copy()
    return best_sum, best_centres, best_assign


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def best_reference(X: np.ndarray, k: int,
                   exact_budget: int = 1_500_000):
    """
    Returns (cost, centre_indices, assignment_array, label).

    `label` is one of:
        "exact"  -- true OPT, computed by partition enumeration
        "upper"  -- a valid clustering, hence an UPPER BOUND on OPT
                    (may be loose; use only for orientation)
    """
    n = len(X)
    if k ** n <= exact_budget:
        cost, centres, assign = exact_msr_partition(X, k)
        return cost, centres, assign, "exact"
    cost, centres, assign = upper_bound_centres_subset(X, k)
    return cost, centres, assign, "upper"
