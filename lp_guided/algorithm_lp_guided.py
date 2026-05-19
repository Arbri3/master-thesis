"""
algorithm_lp_guided.py
======================

The LP-guided hybrid algorithm for MSR.

Motivation
----------
In the large_scale_study report we observed two facts:

  (a) The basic primal-dual algorithm's loss to OPT_IP is recovered
      by Lemma 1 preprocessing when the enumeration is exhaustive.

  (b) On larger instances we cannot afford to enumerate all O(n^2)
      candidate pairs. The natural pruning rule -- "top-N by radius" --
      misses the pairs that OPT actually uses, because OPT's merger
      balls usually have *moderate* radius, not the largest.

Idea
----
The LP solution x* tells us which pairs OPT_LP "wants" to use. The
high-weight pairs in x* are exactly the candidates worth trying as
Lemma 1 guesses. We propose:

  LP-guided Lemma 1:
    1. Solve the LP relaxation -> x*_{i,r}.
    2. Sort pairs (i, r) by x*_{i,r} descending (break ties by r desc).
    3. Take the top-N from this LP-guided ordering.
    4. Run Lemma 1 enumeration over these top-N pairs.
    5. Return the best solution found.

The key empirical question: does LP-guided pruning find the right
"merger" pair where radius-guided pruning fails?
"""
from __future__ import annotations
import math
import os, sys
import numpy as np
from itertools import combinations
from typing import List, Tuple, Dict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msr_algorithm import Pair, build_pair_set
from lp_solver import solve_msr_lp
from large_scale_study.algorithm_full import _solve_subproblem, _remap_cluster


def _pair_key(p: Pair) -> Tuple[int, float]:
    """Stable key for deduplicating candidate pairs from different sources."""
    return int(p.i), round(float(p.r), 12)


def _mask_from_covered(covered) -> int:
    mask = 0
    for j in covered:
        mask |= 1 << int(j)
    return mask


def _indices_from_mask(mask: int) -> List[int]:
    out: List[int] = []
    while mask:
        bit = mask & -mask
        out.append(bit.bit_length() - 1)
        mask ^= bit
    return out


def _singleton_clusters(X: np.ndarray) -> List[Dict]:
    return [
        {"center_idx": j, "center_xy": X[j], "radius": 0.0, "members": {int(j)}}
        for j in range(len(X))
    ]


def _solve_completion(
    X_sub: np.ndarray,
    k_sub: int,
    eps: float,
    mode: str,
    primal_dual_cutoff: int,
    fast_restarts: int,
) -> Tuple[float, List[Dict]]:
    """
    Complete a guessed solution on the remaining points.

    ``primal_dual`` preserves the original algorithmic completion.
    ``kmeans`` is a fast large-instance heuristic. ``auto`` uses the
    primal-dual completion for small residuals and k-means otherwise.
    """
    if k_sub <= 0:
        return (0.0, []) if len(X_sub) == 0 else (float("inf"), [])
    if len(X_sub) == 0:
        return 0.0, []
    if len(X_sub) <= k_sub:
        return 0.0, _singleton_clusters(X_sub)

    if mode == "auto":
        mode = "primal_dual" if len(X_sub) <= primal_dual_cutoff else "kmeans"

    if mode == "primal_dual":
        return _solve_subproblem(X_sub, k_sub, eps=eps)
    if mode == "kmeans":
        from big_instances.fast_heuristic import kmeans_msr
        return kmeans_msr(
            X_sub,
            k_sub,
            n_restarts=max(3, fast_restarts),
            n_iters=30,
        )

    raise ValueError(
        "completion must be one of {'primal_dual', 'kmeans', 'auto'}"
    )


def lp_guided_candidate_ranking(X: np.ndarray, k: int,
                                pairs: List[Pair] | None = None
                                ) -> Tuple[np.ndarray, List[int], np.ndarray]:
    """
    Solve the LP and return a ranking of pair indices by x*_{i,r}.

    Returns
    -------
    x         : LP fractional solution, shape (|B|,)
    ranking   : list of pair indices sorted by x_{i,r} desc, ties by r desc
    pair_radii: array of pair radii (parallel to ranking)
    """
    if pairs is None:
        pairs = build_pair_set(X)
    opt_lp, x, _ = solve_msr_lp(X, k, pairs=pairs)

    # sort by x* desc, break ties by radius desc
    radii = np.array([p.r for p in pairs], dtype=float)
    order = np.lexsort((-radii, -x)).tolist()

    return x, order, radii[order]


def identify_lp_clusters(pairs_B: List[Pair], x_lp: np.ndarray,
                         threshold: float = 0.3,
                         coverage_masks: List[int] | None = None) -> List[set]:
    """
    Group the LP support into 'clusters' by union-find over high-weight
    pairs whose covered sets overlap.

    Returns a list of sets of point indices.
    """
    high_indices = [t for t in range(len(pairs_B)) if x_lp[t] >= threshold]
    if not high_indices:
        return []

    if coverage_masks is None:
        coverage_masks = [_mask_from_covered(p.covered) for p in pairs_B]

    # union-find by coverage overlap.  Instead of checking every pair of
    # high-weight balls, bucket by point: balls overlap iff some point has
    # already been seen by another high-weight ball.
    parent = list(range(len(high_indices)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    owner: Dict[int, int] = {}
    for local_idx, pair_idx in enumerate(high_indices):
        for j in pairs_B[pair_idx].covered:
            j = int(j)
            if j in owner:
                union(local_idx, owner[j])
            else:
                owner[j] = local_idx

    groups = {}
    for idx, pair_idx in enumerate(high_indices):
        root = find(idx)
        groups.setdefault(root, 0)
        groups[root] |= coverage_masks[pair_idx]
    return [set(_indices_from_mask(mask)) for mask in groups.values()]


def find_merger_candidates(X: np.ndarray, pairs_B: List[Pair],
                           lp_clusters: List[set],
                           max_clusters_to_merge: int = 2,
                           D: np.ndarray | None = None) -> List[Pair]:
    """
    For every pair of LP-identified clusters (C_a, C_b), find the
    smallest-radius pair (i, r) in B whose ball covers both
    C_a and C_b. These are the "merger" candidates that bridge two
    LP clusters into one integer ball -- exactly the pairs that
    LP-weight ranking misses but IP uses.
    """
    if D is None:
        D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)

    candidates = []
    seen = set()
    n_clusters = len(lp_clusters)
    max_size = min(max_clusters_to_merge, n_clusters)
    for size in range(2, max_size + 1):
        for combo in combinations(range(n_clusters), size):
            target = set()
            for idx in combo:
                target |= lp_clusters[idx]
            if not target:
                continue

            target_idx = np.fromiter((int(j) for j in target), dtype=int)
            r_by_centre = D[:, target_idx].max(axis=1)
            centre = int(np.argmin(r_by_centre))
            radius = float(r_by_centre[centre])
            covered = frozenset(
                int(j) for j in np.flatnonzero(D[centre] <= radius + 1e-12)
            )
            pair = Pair(i=centre, r=radius, covered=covered)
            key = _pair_key(pair)
            if key not in seen:
                candidates.append(pair)
                seen.add(key)
    return candidates


def find_outlier_singletons(X: np.ndarray, pairs_B: List[Pair],
                            x_lp: np.ndarray,
                            top_k: int = 5) -> List[Pair]:
    """
    Find candidate "outlier singletons": isolated points whose LP
    fractional coverage is small (covered mostly by big catch-all
    balls). These are the points the IP often places as zero-radius
    singletons in its solution.

    Returns the (j, 0) pairs for the top-K most-isolated points,
    measured by sum of LP weight on pairs with small support covering
    that point.
    """
    n = len(X)
    isolation_score = np.zeros(n)
    for t, p in enumerate(pairs_B):
        # high weight on a small-radius ball implies a tight cluster
        if x_lp[t] > 0.1 and len(p.covered) <= max(3, n // 6):
            for j in p.covered:
                isolation_score[j] += x_lp[t]
    # invert: low isolation score = more "outlier-like"
    # take points with the lowest score
    order = np.argsort(isolation_score)
    out = []
    seen = set()
    for j in order[:top_k]:
        # find the (j, 0) pair
        for p in pairs_B:
            if p.i == int(j) and p.r < 1e-9:
                if id(p) not in seen:
                    out.append(p); seen.add(id(p))
                break
    return out


def msr_algorithm_lp_guided(X: np.ndarray, k: int,
                            eps: float = 1.0,
                            top_n: int = 60,
                            min_x_threshold: float = 1e-5,
                            include_mergers: bool = True,
                            include_outliers: bool = True,
                            completion: str = "primal_dual",
                            primal_dual_cutoff: int = 80,
                            fast_restarts: int = 5,
                            include_baseline: bool = False,
                            max_pool_size: int | None = None,
                            pairs_B: List[Pair] | None = None,
                            x_lp: np.ndarray | None = None,
                            opt_lp: float | None = None,
                            D: np.ndarray | None = None,
                            verbose: bool = False) -> Dict:
    """
    LP-guided full (3+epsilon)-MSR algorithm.

    Parameters
    ----------
    X       : (n, d) point set.
    k       : cluster budget.
    eps     : approximation parameter; m = round(1/eps) "large" centres
              are guessed.
    top_n   : enumerate the top-N pairs ranked by LP weight x*_{i,r}.
    min_x_threshold : skip pairs with x*_{i,r} below this (they're
              outside the LP support).
    completion : one of {"primal_dual", "kmeans", "auto"}.  The first
              preserves the original completion step; "kmeans" is a
              fast heuristic completion; "auto" uses primal-dual only
              on residual instances up to ``primal_dual_cutoff``.
    pairs_B, x_lp, opt_lp, D : optional precomputed state.  Supplying
              these avoids rebuilding the candidate set and resolving
              the LP when the caller has already done so.
    verbose : print progress.

    Returns
    -------
    dict: sum_radii, clusters, best_guess, m, n_guesses, lp_value.
    """
    n = len(X)
    m = max(0, round(1.0 / eps)) if eps > 0 else 0
    if pairs_B is None:
        pairs_B = build_pair_set(X)
    if D is None:
        D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
    pair_masks = [_mask_from_covered(p.covered) for p in pairs_B]
    full_mask = (1 << n) - 1

    best_guess = ()
    n_guesses = 0
    best_cost = float('inf')
    best_clusters = []

    if include_baseline:
        best_cost, best_clusters = _solve_completion(
            X, k, eps, completion, primal_dual_cutoff, fast_restarts
        )

    # LP solve (LINEAR PROGRAMMING RELAXATION)
    if x_lp is None or opt_lp is None:
        opt_lp, x_lp, _ = solve_msr_lp(X, k, pairs=pairs_B)
    else:
        opt_lp = float(opt_lp)

    if m == 0 or k <= m:
        if not np.isfinite(best_cost):
            best_cost, best_clusters = _solve_completion(
                X, k, eps, completion, primal_dual_cutoff, fast_restarts
            )
        return {
            "sum_radii": best_cost,
            "clusters":  best_clusters,
            "best_guess": best_guess,
            "m": m, "n_guesses": n_guesses,
            "lp_value": opt_lp,
        }

    # rank pairs by LP weight (desc), break ties by radius (desc)
    radii = np.array([p.r for p in pairs_B], dtype=float)
    order = np.lexsort((-radii, -x_lp))

    # keep only pairs with x*_{i,r} > threshold AND first top_n
    candidates_pool = []
    already_in_pool = set()
    if top_n > 0:
        for t in order:
            t = int(t)
            if x_lp[t] < min_x_threshold and len(candidates_pool) >= 5:
                break
            key = _pair_key(pairs_B[t])
            if key not in already_in_pool:
                candidates_pool.append(pairs_B[t])
                already_in_pool.add(key)
            if len(candidates_pool) >= top_n:
                break

    # augment with merger candidates: pairs that union two LP clusters.
    if include_mergers:
        lp_clusters = identify_lp_clusters(
            pairs_B, x_lp, threshold=0.3, coverage_masks=pair_masks
        )
        merger_cands = find_merger_candidates(
            X, pairs_B, lp_clusters, D=D
        )
        for p in merger_cands:
            key = _pair_key(p)
            if key not in already_in_pool:
                candidates_pool.append(p)
                already_in_pool.add(key)
        if verbose:
            print(f"  LP-cluster count: {len(lp_clusters)}, "
                  f"merger candidates added: {len(merger_cands)}")

    # also add "big-ball + outlier-singletons" candidates: when the IP
    # solution keeps a few points as zero-radius singletons, the right
    # "large centre" is a pair that covers n - (k-m) - delta points.
    # For each centre i and each coverage threshold T in [n-2k, n-1],
    # take the smallest-r pair (i, r) at that exact coverage.
    if include_outliers:
        # Best pair by (centre, coverage-size), found in one pass.  This
        # replaces sorting every centre's full radius list.
        by_centre_cov: Dict[Tuple[int, int], Pair] = {}
        min_cov = max(2, n - 2 * k)
        max_cov = n - 1
        for p in pairs_B:
            cov = len(p.covered)
            if cov < min_cov or cov > max_cov:
                continue
            key = (int(p.i), cov)
            old = by_centre_cov.get(key)
            if old is None or p.r < old.r:
                by_centre_cov[key] = p

        outlier_pairs = sorted(
            by_centre_cov.values(),
            key=lambda q: (-len(q.covered), q.r),
        )
        for p in outlier_pairs:
            key = _pair_key(p)
            if key not in already_in_pool:
                candidates_pool.append(p)
                already_in_pool.add(key)
        if verbose:
            print(f"  total candidate pool: {len(candidates_pool)}")

    if max_pool_size is not None and len(candidates_pool) > max_pool_size:
        candidates_pool = candidates_pool[:max_pool_size]
        if verbose:
            print(f"  capped candidate pool: {len(candidates_pool)}")

    candidate_masks = {
        _pair_key(p): _mask_from_covered(p.covered)
        for p in candidates_pool
    }

    # m-tuples; for m > 1 we enumerate combinations (not permutations)
    if m == 1:
        all_guesses = ((p,) for p in candidates_pool)
        n_total_guesses = len(candidates_pool)
    else:
        all_guesses = combinations(candidates_pool, m)
        n_total_guesses = math.comb(len(candidates_pool), m)

    if verbose:
        print(f"  msr_lp_guided: m={m}, |candidates_pool|={len(candidates_pool)}, "
              f"|guesses|={n_total_guesses}")

    subproblem_cache: Dict[int, Tuple[float, List[Dict], List[int]]] = {}
    progress_step = max(1, n_total_guesses // 10) if n_total_guesses else 1
    for g_idx, guess in enumerate(all_guesses):
        covered_mask = 0
        guess_cost = 0.0
        for p in guess:
            covered_mask |= candidate_masks[_pair_key(p)]
            guess_cost += float(p.r)
        remaining_mask = full_mask & ~covered_mask

        if remaining_mask == 0:
            if guess_cost < best_cost:
                best_cost = guess_cost
                best_clusters = [
                    {"center_idx": p.i, "center_xy": X[p.i],
                     "radius": float(p.r),
                     "members": {int(j) for j in p.covered}}
                    for p in guess
                ]
                best_guess = guess
            n_guesses += 1
            continue

        k_sub = k - m
        if k_sub < 0:
            n_guesses += 1
            continue

        if remaining_mask in subproblem_cache:
            sub_cost, sub_clusters, remaining = subproblem_cache[remaining_mask]
        else:
            remaining = _indices_from_mask(remaining_mask)
            X_sub = X[remaining]
            sub_cost, sub_clusters = _solve_completion(
                X_sub, k_sub, eps, completion,
                primal_dual_cutoff, fast_restarts
            )
            subproblem_cache[remaining_mask] = (sub_cost, sub_clusters, remaining)

        total_cost = guess_cost + sub_cost
        n_guesses += 1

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

        if verbose and n_total_guesses and (g_idx + 1) % progress_step == 0:
            print(f"    {g_idx + 1}/{n_total_guesses}  "
                  f"current best = {best_cost:.4f}")

    if not np.isfinite(best_cost):
        best_cost, best_clusters = _solve_completion(
            X, k, eps, completion, primal_dual_cutoff, fast_restarts
        )

    return {
        "sum_radii": best_cost,
        "clusters":  best_clusters,
        "best_guess": best_guess,
        "m": m, "n_guesses": n_guesses,
        "lp_value": opt_lp,
        "candidate_pool_size": len(candidates_pool),
        "subproblem_cache_size": len(subproblem_cache),
        "completion": completion,
    }
