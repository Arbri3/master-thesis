"""
ip_solver.py
============

Exact MSR integer-program solver using scipy.optimize.milp (HiGHS MILP).

For larger n (and larger k) than the k^n partition-enumerator can handle,
this is the right tool.

We solve directly over the candidate set B:

    min     sum_{(i,r) in B}  r * x_{i,r}
    s.t.    sum_{(i,r): j in B(i,r)}  x_{i,r}  >=  1   forall j in X
            sum_{(i,r) in B}            x_{i,r}  <=  k
            x_{i,r} in {0, 1}

Returns the value, the chosen pairs, and the cluster membership.
"""
from __future__ import annotations
import numpy as np
from typing import List, Tuple, Dict, Any
from scipy.optimize import milp, LinearConstraint, Bounds

from msr_algorithm import build_pair_set, Pair


def solve_msr_ip(X: np.ndarray, k: int,
                 pairs: List[Pair] | None = None,
                 time_limit: float = 60.0,
                 ) -> Tuple[float, List[Pair], np.ndarray, List[Dict[str, Any]]]:
    """
    Solve the MSR integer program exactly.

    Returns
    -------
    opt_value : float
    chosen    : list of Pair objects with x[t] >= 0.5
    x         : np.ndarray (binary) of shape (|B|,)
    clusters  : list of dicts {center_idx, center_xy, radius, members}
                where every point is assigned to its nearest chosen ball.
    """
    n = len(X)
    if pairs is None:
        pairs = build_pair_set(X)
    m = len(pairs)

    c = np.array([p.r for p in pairs], dtype=float)

    # coverage:  for each j in X, sum_{(i,r) covers j}  x_{i,r}  >= 1
    A_cov = np.zeros((n, m), dtype=float)
    for t, p in enumerate(pairs):
        for j in p.covered:
            A_cov[j, t] = 1.0

    # cardinality
    A_card = np.ones((1, m), dtype=float)

    constraints = [
        LinearConstraint(A_cov,  lb=1.0, ub=np.inf),
        LinearConstraint(A_card, lb=0.0, ub=float(k)),
    ]

    integrality = np.ones(m)         # all binaries
    bounds = Bounds(lb=0.0, ub=1.0)

    res = milp(c, constraints=constraints, integrality=integrality,
               bounds=bounds,
               options={"time_limit": time_limit, "disp": False})
    if not res.success:
        raise RuntimeError(f"MILP failed: {res.message}")

    x = np.array(res.x)
    chosen = [pairs[t] for t in range(m) if x[t] > 0.5]

    # cluster membership: assign every point to the nearest chosen ball whose
    # ball contains it (radius is exact since we solved IP).
    clusters: List[Dict[str, Any]] = []
    assigned = np.full(n, -1, dtype=int)
    for c_idx, p in enumerate(chosen):
        clusters.append({
            "center_idx": p.i,
            "center_xy": X[p.i],
            "radius":    float(p.r),
            "members":   set(),
        })

    # for each point, choose the ball that gives smallest "incremental cost"
    # (here: any ball that contains it -- prefer smaller radius for clarity)
    for j in range(n):
        candidates = [(c_idx, cl["radius"])
                      for c_idx, cl in enumerate(clusters)
                      if np.linalg.norm(X[j] - X[cl["center_idx"]])
                         <= cl["radius"] + 1e-9]
        if not candidates:
            # numerical edge: pick nearest
            d = [np.linalg.norm(X[j] - X[cl["center_idx"]])
                 for cl in clusters]
            c_idx = int(np.argmin(d))
        else:
            candidates.sort(key=lambda t: t[1])
            c_idx = candidates[0][0]
        clusters[c_idx]["members"].add(int(j))
        assigned[j] = c_idx

    # remove empty clusters (sometimes the IP solution has redundant balls)
    clusters = [cl for cl in clusters if len(cl["members"]) > 0]

    return float(res.fun), chosen, x, clusters
