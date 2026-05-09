"""
(3+epsilon)-Approximation Algorithm for Minimum Sum of Radii (MSR)
==================================================================

Implementation of the algorithm by Buchem, Ettmayr, Rosado, Wiese (2023)
for the case of R^2 with the standard Euclidean metric, no outliers,
no lower bounds.

PROBLEM STATEMENT
-----------------
Given a set X of n points in R^2 and an integer k:
    Choose at most k centers i_1,...,i_l in X and radii r_1,...,r_l >= 0
    such that every point j in X is in some ball B(i_l, r_l)
    and the sum r_1 + ... + r_l is minimised.

HIGH-LEVEL IDEA OF THE ALGORITHM
--------------------------------
Classical formulation as an LP:

    (P) min   sum_{(i,r) in B} r * x_{i,r}
        s.t.  sum_{(i,r): j in B(i,r)} x_{i,r}  >= 1     for all j
              sum_{(i,r) in B} x_{i,r}          <= k
              x_{i,r} >= 0

Dual:

    (D) max   sum_j alpha_j  -  k * lambda
        s.t.  sum_{j in B(i,r)} alpha_j  <=  r + lambda    for all (i,r)
              alpha_j >= 0,  lambda >= 0

The algorithm grows the dual variables alpha_j (and lambda) uniformly
on a carefully chosen subset X''. Whenever a constraint becomes tight,
the corresponding pair (i,r) is "selected". We stop once the selected
pairs form at most k connected components (where two pairs are connected
if their balls overlap). Each component then yields one cluster.

This file implements the algorithm and exposes hooks for visualisation.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Set, Dict, Optional
import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Pair:
    """A candidate ball: centre index `i`, radius `r`, set of covered points."""
    i: int                       # index of centre point in X
    r: float                     # radius
    covered: frozenset           # frozenset of indices of points in B(i,r)

    def __hash__(self):
        return hash((self.i, round(self.r, 12)))

    def __eq__(self, other):
        return isinstance(other, Pair) and self.i == other.i and \
               abs(self.r - other.r) < 1e-12


@dataclass
class Snapshot:
    """A snapshot of the algorithm state for later visualisation."""
    iteration: int
    lam: float                   # current value of lambda
    alpha: np.ndarray            # current dual variables alpha_j
    tight_pairs: List[Pair]      # currently almost-tight pairs
    components: List[List[Pair]] # connected components of those pairs
    description: str             # human-readable note


# ---------------------------------------------------------------------------
# Building the candidate set B
# ---------------------------------------------------------------------------

def build_pair_set(X: np.ndarray) -> List[Pair]:
    """
    Build the set B of all candidate (centre, radius) pairs.
    The paper notes |B| = O(|X|^2): one pair per (i, j) with r = d(i, j).
    """
    n = len(X)
    D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)

    pairs: List[Pair] = []
    seen: Set[Tuple[int, float]] = set()
    for i in range(n):
        for j in range(n):
            r = float(D[i, j])
            key = (i, round(r, 10))
            if key in seen:
                continue
            seen.add(key)
            covered = frozenset(int(t) for t in range(n) if D[i, t] <= r + 1e-12)
            pairs.append(Pair(i=i, r=r, covered=covered))
    return pairs


# ---------------------------------------------------------------------------
# Connected components of (currently selected) pairs
# ---------------------------------------------------------------------------

def connected_components(pairs: List[Pair], X: np.ndarray) -> List[List[Pair]]:
    """
    Two pairs are connected by an edge iff their balls share a point in R^2,
    i.e. d(centre_a, centre_b) <= r_a + r_b.

    NOTE: the paper sometimes uses "share a *point of X*". For visualisation
    in R^2 we use geometric overlap, which is the standard convention.
    """
    m = len(pairs)
    parent = list(range(m))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a in range(m):
        for b in range(a + 1, m):
            d = np.linalg.norm(X[pairs[a].i] - X[pairs[b].i])
            if d <= pairs[a].r + pairs[b].r + 1e-9:
                union(a, b)

    buckets: Dict[int, List[Pair]] = {}
    for idx in range(m):
        buckets.setdefault(find(idx), []).append(pairs[idx])
    return list(buckets.values())


# ---------------------------------------------------------------------------
# Primal-dual phase  (Section 2.1 of the paper)
# ---------------------------------------------------------------------------

def slack(pair: Pair, alpha: np.ndarray, lam: float) -> float:
    """ slack_{(i,r)} = (r + lambda) - sum_{j in B(i,r)} alpha_j  >= 0 """
    return pair.r + lam - sum(alpha[j] for j in pair.covered)


def is_almost_tight(pair: Pair, alpha: np.ndarray, lam: float, mu: float) -> bool:
    """ A pair is *almost tight* if its slack is at most mu. """
    return slack(pair, alpha, lam) <= mu + 1e-12


def select_X_double_prime(tight: List[Pair], n: int) -> Set[int]:
    """
    Greedily build a maximal set X'' such that every almost-tight pair
    covers at most ONE point of X''. (Algorithm description, page 7.)

    We sweep points in arbitrary order and add j if no already-added
    almost-tight pair (covering j) also covers some j' already in X''.
    """
    X_pp: Set[int] = set()
    for j in range(n):
        ok = True
        for p in tight:
            if j in p.covered and len(p.covered & X_pp) > 0:
                ok = False
                break
        if ok:
            X_pp.add(j)
    return X_pp


def primal_dual_phase(
    X: np.ndarray,
    k: int,
    eps: float = 0.1,
    record_snapshots: bool = True,
    max_iter: int = 5000,
):
    """
    Run the primal-dual phase from Section 2.1.

    Returns (alpha, lam, structured_pairs, components, snapshots).
    """
    n = len(X)
    pairs = build_pair_set(X)

    # --- mu: the slack tolerance for "almost tight"
    # Paper uses mu = r_{1/eps} / |X|^2 . Without the guessing step we just
    # take mu small relative to the problem scale.
    diameter = float(np.max(np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)))
    mu = max(eps * diameter / n**2, 1e-9)

    alpha = np.zeros(n)
    lam = 0.0
    snapshots: List[Snapshot] = []

    def current_tight() -> List[Pair]:
        return [p for p in pairs if is_almost_tight(p, alpha, lam, mu)]

    # initial state: only zero-radius pairs (j, 0) are tight
    tight = current_tight()
    comps = connected_components(tight, X)
    if record_snapshots:
        snapshots.append(Snapshot(0, lam, alpha.copy(), tight, comps,
                                  "Initial state: every point is its own zero-radius tight pair."))

    last_tight: List[Pair] = tight
    iteration = 0
    while len(comps) > k and iteration < max_iter:
        iteration += 1

        # ---- choose X'' (maximal set covered <=1 by every tight pair)
        X_pp = select_X_double_prime(tight, n)

        # ---- compute delta: the largest amount we may raise lambda and
        # alpha_j (for j in X'') without violating any dual constraint.
        delta = float("inf")
        for p in pairs:
            if is_almost_tight(p, alpha, lam, mu):
                continue
            covered_in_pp = len(p.covered & X_pp)
            if covered_in_pp < 2:
                # raising LHS by covered_in_pp*delta and RHS by delta
                # shrinks slack only when covered_in_pp >= 2
                continue
            slk = slack(p, alpha, lam) - mu       # we only need slack <= mu
            cand = slk / (covered_in_pp - 1)
            if cand < delta:
                delta = cand

        if delta == float("inf") or delta <= 1e-15:
            # no progress possible -- shouldn't happen on generic inputs
            break

        # ---- raise variables
        lam += delta
        for j in X_pp:
            alpha[j] += delta

        # ---- recompute the tight set & components
        new_tight = current_tight()
        last_tight = tight
        tight = new_tight
        comps = connected_components(tight, X)

        if record_snapshots:
            snapshots.append(Snapshot(
                iteration, lam, alpha.copy(), tight, comps,
                f"Iter {iteration}: raised lambda and alpha on |X''|={len(X_pp)} "
                f"by delta={delta:.4f}; now {len(tight)} tight pairs, "
                f"{len(comps)} components."))

    # --- structured pairs: B' = (B0 cap B1)  union  (some prefix of B1\B0)
    # B0 := tight set just before final iteration
    # B1 := tight set after final iteration
    B0 = set(last_tight)
    B1 = set(tight)
    base = B0 & B1
    extras = list(B1 - B0)

    structured = list(base)
    comps_now = connected_components(structured, X)
    i_star: Optional[Pair] = None
    for p in extras:
        if len(comps_now) <= k:
            break
        structured.append(p)
        comps_now = connected_components(structured, X)
        i_star = p

    return alpha, lam, structured, comps_now, snapshots


# ---------------------------------------------------------------------------
# Cluster construction  (Section 2.2 / Lemma 7)
# ---------------------------------------------------------------------------

def smallest_covering_ball(
    component: List[Pair],
    X: np.ndarray,
) -> Tuple[int, float, Set[int]]:
    """
    For a component C, find a centre i in X and radius r minimal such that
    X(C) := union of all covered point sets of pairs in C  is contained in B(i, r).
    The paper proves r <= 3 * sr(C_d) <= 3 * sum alpha_j, hence the (3+eps) ratio.
    """
    pts: Set[int] = set()
    for p in component:
        pts |= set(p.covered)
    pts = sorted(pts)

    best_r = float("inf")
    best_i = component[0].i
    for i in range(len(X)):
        r = max(float(np.linalg.norm(X[i] - X[j])) for j in pts)
        if r < best_r:
            best_r = r
            best_i = i

    return best_i, best_r, set(pts)


def msr_algorithm(X: np.ndarray, k: int, eps: float = 0.1):
    """
    Top-level driver. Returns the list of clusters and the recorded snapshots.

    Each cluster is a dict with keys:
        center_idx : index in X
        center_xy  : 2D coordinates of the centre
        radius     : radius of the ball
        members    : set of indices of points in the cluster
    """
    alpha, lam, structured, comps, snaps = primal_dual_phase(
        X, k, eps=eps, record_snapshots=True)

    clusters = []
    for comp in comps:
        ci, cr, pts = smallest_covering_ball(comp, X)
        clusters.append(dict(
            center_idx=ci,
            center_xy=X[ci],
            radius=cr,
            members=pts,
        ))

    sum_radii = sum(c["radius"] for c in clusters)
    return dict(
        clusters=clusters,
        sum_radii=sum_radii,
        alpha=alpha,
        lam=lam,
        structured_pairs=structured,
        snapshots=snaps,
    )
