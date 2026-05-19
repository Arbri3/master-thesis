"""
algorithm_full.py
=================

The full (3+epsilon)-MSR algorithm including the Lemma 1 preprocessing
("guess the 1/epsilon centres of OPT with the largest radii").

Recall the structure of the paper's algorithm:

1.  Set m = 1/epsilon (assumed integer).
2.  If k <= m, solve by enumeration in time n^O(1/eps).
3.  Otherwise, *guess* the m centres i_1, ..., i_m of OPT with the
    largest radii r_1 >= ... >= r_m.  There are O(n^{2m}) candidate
    guesses (each centre from X, each radius from the n possible
    distances).  For each guess:
      a. let X' = X minus the union of the guessed balls,
         k' = k - m.
      b. run the primal-dual phase on (X', k'),
      c. return the union of the guessed balls and the primal-dual
         output.
4.  Return the cheapest combined solution.

Practical caveat
----------------
The exact enumeration is O(n^{2m}); for n = 100 and m = 2 that is
1e8 candidates.  We prune by considering only the top-N candidate
pairs sorted by radius, and additionally only ordered combinations
with non-increasing radii (Lemma 1's structural assumption).

The implementation defaults to m = 1 (epsilon = 1) and a tunable
top-N cap.  Setting m = 0 falls back to the basic primal-dual
algorithm.
"""
from __future__ import annotations
import os, sys
import numpy as np
from itertools import combinations
from typing import List, Tuple, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msr_algorithm import (
    Pair, build_pair_set, msr_algorithm, smallest_covering_ball,
)


# ---------------------------------------------------------------------------
# 1. Helper -- run primal-dual on a sub-instance and remap indices
# ---------------------------------------------------------------------------

def _solve_subproblem(X: np.ndarray, k_sub: int,
                      eps: float = 0.1) -> Tuple[float, List[Dict]]:
    """Run the basic primal-dual on (X, k) and return cost + clusters."""
    if k_sub <= 0:
        return float("inf"), []
    if len(X) == 0:
        return 0.0, []
    if len(X) <= k_sub:
        # singleton clusters of zero radius
        clusters = []
        for j in range(len(X)):
            clusters.append({"center_idx": j, "center_xy": X[j],
                             "radius": 0.0, "members": {int(j)}})
        return 0.0, clusters
    res = msr_algorithm(X, k_sub, eps=eps)
    return res["sum_radii"], res["clusters"]


def _remap_cluster(cluster, remaining_indices, X_full):
    """Translate sub-instance indices back to original X."""
    return {
        "center_idx": int(remaining_indices[cluster["center_idx"]]),
        "center_xy":  X_full[remaining_indices[cluster["center_idx"]]],
        "radius":     float(cluster["radius"]),
        "members":    {int(remaining_indices[m]) for m in cluster["members"]},
    }


# ---------------------------------------------------------------------------
# 2. The full algorithm
# ---------------------------------------------------------------------------

def msr_algorithm_full(X: np.ndarray, k: int,
                       eps: float = 1.0,
                       top_n: int = 60,
                       enumerate_all: bool = False,
                       verbose: bool = False) -> Dict:
    """
    The full (3+epsilon)-MSR algorithm with Lemma 1 preprocessing.

    Parameters
    ----------
    X       : (n, d) point set.
    k       : cluster budget.
    eps     : approximation parameter; m = round(1/eps) "large" centres
              are guessed in the preprocessing.
    top_n   : pruning cap -- only the top-N candidate pairs (sorted by
              radius) are considered as guesses (ignored if
              `enumerate_all=True`).
    enumerate_all : if True, try EVERY pair (i, r) in B as a guess.
                    Required to faithfully implement Lemma 1.
    verbose : print progress.

    Returns
    -------
    dict with keys:  sum_radii, clusters, best_guess, m, n_guesses.
    """
    n = len(X)
    m = max(0, round(1.0 / eps)) if eps > 0 else 0

    pairs_B = build_pair_set(X)

    # baseline: pure primal-dual (m = 0 or k <= m)
    base_res = msr_algorithm(X, k, eps=eps)
    best_cost = base_res["sum_radii"]
    best_clusters = base_res["clusters"]
    best_guess = ()
    n_guesses_evaluated = 1

    if m == 0 or k <= m:
        return {
            "sum_radii": best_cost,
            "clusters":  best_clusters,
            "best_guess": best_guess,
            "m":         m,
            "n_guesses": n_guesses_evaluated,
        }

    # rank pairs by radius DESC; cap to top_n unless enumerate_all
    sorted_pairs = sorted(pairs_B, key=lambda p: -p.r)
    if enumerate_all:
        candidates_pool = sorted_pairs
    else:
        candidates_pool = sorted_pairs[:top_n]

    # generate guesses: m-tuples with non-increasing radii
    if m == 1:
        all_guesses = [(p,) for p in candidates_pool]
    else:
        all_guesses = list(combinations(candidates_pool, m))
        # combinations from a sorted-DESC list are already
        # ordered by decreasing radius across the tuple in iteration order
        # but each combination keeps the original DESC ordering
        all_guesses = [tuple(sorted(g, key=lambda p: -p.r))
                       for g in all_guesses]

    if verbose:
        print(f"  msr_algorithm_full: m={m}, "
              f"top_n={top_n}, |guesses|={len(all_guesses)}")

    # try each guess
    for g_idx, guess in enumerate(all_guesses):
        # collect points covered by the guessed balls
        covered = set()
        for p in guess:
            covered |= set(p.covered)
        remaining = [j for j in range(n) if j not in covered]

        if not remaining:
            cost = sum(p.r for p in guess)
            if cost < best_cost:
                best_cost = cost
                best_clusters = [
                    {"center_idx": p.i, "center_xy": X[p.i],
                     "radius": float(p.r),
                     "members": {int(j) for j in p.covered}}
                    for p in guess
                ]
                best_guess = guess
            n_guesses_evaluated += 1
            continue

        k_sub = k - m
        if k_sub < 0:
            n_guesses_evaluated += 1
            continue

        X_sub = X[remaining]
        sub_cost, sub_clusters = _solve_subproblem(X_sub, k_sub, eps=eps)
        total_cost = sum(p.r for p in guess) + sub_cost
        n_guesses_evaluated += 1

        if total_cost < best_cost:
            best_cost = total_cost
            big_clusters = [
                {"center_idx": p.i, "center_xy": X[p.i],
                 "radius": float(p.r),
                 "members": {int(j) for j in p.covered}}
                for p in guess
            ]
            small_clusters = [_remap_cluster(c, remaining, X)
                              for c in sub_clusters]
            best_clusters = big_clusters + small_clusters
            best_guess = guess

        if verbose and (g_idx + 1) % max(1, len(all_guesses)//10) == 0:
            print(f"    {g_idx+1}/{len(all_guesses)}  "
                  f"current best = {best_cost:.4f}")

    return {
        "sum_radii": best_cost,
        "clusters":  best_clusters,
        "best_guess": best_guess,
        "m":         m,
        "n_guesses": n_guesses_evaluated,
    }
