"""
lp_solver.py
============

Exact solvers for the MSR linear program (P) and its dual (D), using
scipy.optimize.linprog with the HiGHS backend.

(P)  min    sum_{(i,r) in B}  r * x_{i,r}
     s.t.   sum_{(i,r): j in B(i,r)}  x_{i,r}  >=  1     forall j in X
            sum_{(i,r) in B}            x_{i,r}  <=  k
            x_{i,r} >= 0

(D)  max    sum_j  alpha_j  -  k * lambda
     s.t.   sum_{j in B(i,r)}  alpha_j  <=  r + lambda  forall (i,r) in B
            alpha_j >= 0,  lambda >= 0

We solve both for sanity-checking strong duality (they must agree) and
because the dual returns a vector that is directly comparable with the
algorithm's (alpha, lambda).
"""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from typing import Tuple, List

from msr_algorithm import build_pair_set, Pair


def solve_msr_lp(X: np.ndarray, k: int,
                 pairs: List[Pair] | None = None
                 ) -> Tuple[float, np.ndarray, List[Pair]]:
    """
    Solve the LP relaxation (P) exactly.

    Returns
    -------
    opt_value : float
        OPT_LP, the optimal objective.
    x         : np.ndarray of shape (|B|,)
        Optimal fractional assignment, x[t] in [0, 1] for pair t.
    pairs     : List[Pair]
        The pair set in the same order as `x`.
    """
    n = len(X)
    if pairs is None:
        pairs = build_pair_set(X)
    m = len(pairs)

    # objective
    c = np.array([p.r for p in pairs], dtype=float)

    # coverage:  sum_{(i,r) covers j} x >= 1   <=>   -A x <= -1
    A_cov = np.zeros((n, m), dtype=float)
    for t, p in enumerate(pairs):
        for j in p.covered:
            A_cov[j, t] = -1.0
    b_cov = -np.ones(n)

    # cardinality:  sum x <= k
    A_card = np.ones((1, m), dtype=float)
    b_card = np.array([float(k)])

    A_ub = np.vstack([A_cov, A_card])
    b_ub = np.concatenate([b_cov, b_card])

    bounds = [(0.0, None)] * m

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method="highs")
    if not res.success:
        raise RuntimeError(f"LP solve failed: {res.message}")
    return float(res.fun), res.x, pairs


def solve_msr_dual(X: np.ndarray, k: int,
                   pairs: List[Pair] | None = None
                   ) -> Tuple[float, np.ndarray, float]:
    """
    Solve the dual LP (D) exactly.

    Returns
    -------
    opt_value : float    (must equal OPT_LP by strong duality)
    alpha     : np.ndarray of shape (n,)
    lam       : float
    """
    n = len(X)
    if pairs is None:
        pairs = build_pair_set(X)
    m = len(pairs)

    # variables: alpha_0,...,alpha_{n-1}, lambda
    # objective:  max sum alpha - k*lambda      <=>   min -sum alpha + k*lambda
    c = np.zeros(n + 1)
    c[:n] = -1.0
    c[n] = float(k)

    # constraint:  sum_{j in B(i,r)} alpha_j  -  lambda  <=  r       forall (i,r)
    A_ub = np.zeros((m, n + 1), dtype=float)
    b_ub = np.zeros(m, dtype=float)
    for t, p in enumerate(pairs):
        for j in p.covered:
            A_ub[t, j] = 1.0
        A_ub[t, n] = -1.0
        b_ub[t] = p.r

    bounds = [(0.0, None)] * (n + 1)

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds,
                  method="highs")
    if not res.success:
        raise RuntimeError(f"Dual LP solve failed: {res.message}")
    alpha = res.x[:n]
    lam = float(res.x[n])
    return -float(res.fun), alpha, lam
