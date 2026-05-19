"""
Experiments: solve LP, IP for geometric configurations across many
dimensions and budgets.

Calls the LP and MILP solvers from the parent project.
"""
from __future__ import annotations
import os, sys, json
import numpy as np

# allow importing from parent directory
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lp_solver import solve_msr_lp
from ip_solver import solve_msr_ip
from msr_algorithm import msr_algorithm

from .geometry import (regular_polygon, regular_simplex, near_equidistant,
                       closed_form_polygon, closed_form_simplex)


# ---------------------------------------------------------------------------
# 1. Pure simplex sweep:  vary k, ambient dim d = k.
# ---------------------------------------------------------------------------

def sweep_simplex(k_values=range(2, 21)) -> list[dict]:
    rows = []
    for k in k_values:
        X = regular_simplex(k)
        opt_lp, _, _   = solve_msr_lp(X, k)
        opt_ip, _, _, _ = solve_msr_ip(X, k)
        cf = closed_form_simplex(k)
        rows.append(dict(k=k, d=k, n=k+1,
                         opt_lp=opt_lp, opt_ip=opt_ip,
                         emp_intgap=opt_ip / opt_lp,
                         cf_lp=cf["lp"], cf_ip=cf["ip"],
                         cf_intgap=cf["intgap"]))
    return rows


# ---------------------------------------------------------------------------
# 2. Pure polygon sweep:  vary k, ambient dim d = 2.
# ---------------------------------------------------------------------------

def sweep_polygon(k_values=range(2, 31)) -> list[dict]:
    rows = []
    for k in k_values:
        X = regular_polygon(k)
        opt_lp, _, _   = solve_msr_lp(X, k)
        opt_ip, _, _, _ = solve_msr_ip(X, k)
        cf = closed_form_polygon(k)
        rows.append(dict(k=k, d=2, n=k+1,
                         opt_lp=opt_lp, opt_ip=opt_ip,
                         emp_intgap=opt_ip / opt_lp,
                         cf_lp=cf["lp"], cf_ip=cf["ip"],
                         cf_intgap=cf["intgap"]))
    return rows


# ---------------------------------------------------------------------------
# 3. Dimension grid:  for every (d, k) with d in [2, d_max], k in [2, k_max].
# ---------------------------------------------------------------------------

def sweep_grid(d_values=range(2, 9), k_values=range(2, 11)) -> list[dict]:
    rows = []
    for d in d_values:
        for k in k_values:
            n = k + 1
            if d == 2:
                X = regular_polygon(k)
                tag = "polygon"
            elif d >= k:
                X = regular_simplex(k, d=d)
                tag = "simplex"
            else:
                X = near_equidistant(k, d=d)
                tag = "near-equidistant"

            opt_lp, _, _   = solve_msr_lp(X, k)
            opt_ip, _, _, _ = solve_msr_ip(X, k)
            rows.append(dict(d=d, k=k, n=n, tag=tag,
                             opt_lp=opt_lp, opt_ip=opt_ip,
                             emp_intgap=opt_ip / max(opt_lp, 1e-12)))
    return rows


# ---------------------------------------------------------------------------
# 4. Algorithm comparison on the simplex:  compare ALG vs OPT_IP.
# ---------------------------------------------------------------------------

def sweep_algorithm_simplex(k_values=range(2, 16)) -> list[dict]:
    rows = []
    for k in k_values:
        X = regular_simplex(k)
        opt_lp, _, _   = solve_msr_lp(X, k)
        opt_ip, _, _, _ = solve_msr_ip(X, k)
        res            = msr_algorithm(X, k, eps=0.1)
        alg            = res["sum_radii"]
        rows.append(dict(k=k, d=k,
                         opt_lp=opt_lp, opt_ip=opt_ip, alg=alg,
                         emp_intgap=opt_ip / opt_lp,
                         alg_over_ip=alg / opt_ip,
                         alg_over_lp=alg / opt_lp))
    return rows


# ---------------------------------------------------------------------------
# Save / load helpers
# ---------------------------------------------------------------------------

def save_json(rows, path):
    with open(path, "w") as f:
        json.dump(rows, f, indent=2, default=float)


def load_json(path):
    with open(path) as f:
        return json.load(f)
