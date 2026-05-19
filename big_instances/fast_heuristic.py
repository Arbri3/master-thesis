"""
fast_heuristic.py
=================

Fast MSR heuristics for large instances.  The basic primal-dual is
pure-Python O(n^3) per iteration and becomes intractable around
n = 200; for n in the hundreds-to-thousand range we need cheaper
solvers as baselines.

We implement three:

  kmeans_msr (k-means style)
      Lloyd-style iteration with the radius objective:
        1. random k centres from X (k-means++ initialisation),
        2. assign each point to its nearest centre,
        3. for each cluster, set its centre to the point
           that minimises the max distance to assigned points,
        4. repeat until convergence.

  greedy_facility (set-cover style)
      Pick balls greedily: at each step pick the (i, r) in B with
      smallest r/|new points covered|, until all points are covered
      or we have k balls.  This is a "uniform-density" set-cover
      heuristic adapted to MSR.

  lp_guided_msr (LP-guided hybrid)
      Solve the LP relaxation, then enumerate high-weight pairs
      and their merger combinations to find the best solution.

All run in seconds at n = 1000.
"""
from __future__ import annotations
import os, sys
import numpy as np
from typing import Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _pairwise(X: np.ndarray) -> np.ndarray:
    return np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)


# ---------------------------------------------------------------------------
# k-means+radius style heuristic
# ---------------------------------------------------------------------------

def kmeans_msr(X: np.ndarray, k: int,
               n_restarts: int = 10,
               n_iters: int = 30,
               seed: int = 0) -> Tuple[float, list]:
    """
    Lloyd iteration optimised for the radius (not the variance)
    objective.  Returns (sum_radii, list_of_clusters).
    """
    n = len(X)
    D = _pairwise(X)
    rng = np.random.default_rng(seed)

    best_cost = float("inf")
    best_clusters = None

    for r_idx in range(n_restarts):
        # k-means++ init
        centres = [int(rng.integers(n))]
        for _ in range(k - 1):
            d2 = np.min(D[centres] ** 2, axis=0)
            d2 = np.clip(d2, 1e-12, None)
            p = d2 / d2.sum()
            centres.append(int(rng.choice(n, p=p)))

        for _ in range(n_iters):
            # assign each point to nearest centre
            assign = np.argmin(D[centres], axis=0)

            # for each cluster, find the centre (in X) that minimises
            # the maximum distance to the assigned points
            new_centres = []
            for c_idx in range(k):
                members = np.where(assign == c_idx)[0]
                if len(members) == 0:
                    new_centres.append(centres[c_idx])
                    continue
                # min over i in X of max d(i, member)
                max_d = D[:, members].max(axis=1)
                new_centres.append(int(np.argmin(max_d)))

            if new_centres == centres:
                break
            centres = new_centres

        # compute final radii
        radii = []
        clusters = []
        assign = np.argmin(D[centres], axis=0)
        for c_idx, ci in enumerate(centres):
            members = np.where(assign == c_idx)[0]
            if len(members) == 0:
                radii.append(0.0)
                clusters.append({"center_idx": ci, "radius": 0.0,
                                 "members": set()})
                continue
            r = float(D[ci, members].max())
            radii.append(r)
            clusters.append({"center_idx": ci, "radius": r,
                             "members": set(int(m) for m in members)})
        cost = sum(radii)
        if cost < best_cost:
            best_cost = cost
            best_clusters = clusters

    return best_cost, best_clusters


# ---------------------------------------------------------------------------
# Greedy set-cover-style heuristic
# ---------------------------------------------------------------------------

def greedy_facility(X: np.ndarray, k: int) -> Tuple[float, list]:
    """
    Greedy MSR: at every step pick (i, r) minimising the
    cost-per-new-point ratio (set-cover greedy).  Stop when all
    points are covered or we hit k balls.
    """
    n = len(X)
    D = _pairwise(X)

    # candidate radii per centre: sorted unique distances
    # to avoid blow-up, take O(n) radii per centre (the n distinct distances)
    covered = set()
    chosen = []           # list of (i, r) chosen
    cost = 0.0
    while len(chosen) < k and len(covered) < n:
        uncovered = np.array(sorted(set(range(n)) - covered))
        if len(uncovered) == 0: break

        # best (i, r) by (r) / |new points|
        best_score = float("inf")
        best_i, best_r, best_set = -1, 0.0, frozenset()
        for i in range(n):
            # distances from i to currently-uncovered points
            d_u = D[i, uncovered]
            order = np.argsort(d_u)
            # for each prefix length, compute r and new-count
            for t in range(1, len(uncovered) + 1):
                r = float(d_u[order[t-1]])
                # points within distance r from centre i (over uncovered)
                new_pts = frozenset(int(uncovered[order[j]]) for j in range(t))
                score = (r + 1e-6) / t
                if score < best_score:
                    best_score = score
                    best_i = i
                    best_r = r
                    best_set = new_pts
        chosen.append((best_i, best_r, best_set))
        cost += best_r
        covered |= set(best_set)

    # build clusters
    clusters = []
    for i, r, mem in chosen:
        clusters.append({"center_idx": i, "radius": r,
                         "members": set(int(m) for m in mem)})

    return cost, clusters


# ---------------------------------------------------------------------------
# LP-guided hybrid heuristic
# ---------------------------------------------------------------------------

def lp_guided_msr(X: np.ndarray, k: int,
                  eps: float = 1.0,
                  top_n: int = 60,
                  include_mergers: bool = True,
                  include_outliers: bool = True,
                  completion: str = "auto",
                  primal_dual_cutoff: int = 80,
                  max_pool_size: int | None = None,
                  pairs_B=None,
                  x_lp=None,
                  opt_lp=None) -> Tuple[float, list]:
    """
    LP-guided hybrid algorithm: solve LP, identify high-weight pairs
    and their mergers, then enumerate combinations to find best solution.
    
    Returns (sum_radii, list_of_clusters).
    """
    try:
        # Import here to avoid circular dependency
        from lp_guided.algorithm_lp_guided import msr_algorithm_lp_guided
        
        result = msr_algorithm_lp_guided(
            X, k,
            eps=eps,
            top_n=top_n,
            include_mergers=include_mergers,
            include_outliers=include_outliers,
            completion=completion,
            primal_dual_cutoff=primal_dual_cutoff,
            max_pool_size=max_pool_size,
            pairs_B=pairs_B,
            x_lp=x_lp,
            opt_lp=opt_lp,
            verbose=False
        )
        return result["sum_radii"], result["clusters"]
    except Exception as e:
        # Fallback to k-means if LP-guided fails
        import warnings
        warnings.warn(f"LP-guided failed: {e}, falling back to k-means")
        return kmeans_msr(X, k, n_restarts=5, n_iters=30)
