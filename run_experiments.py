"""
Driver: run the (3+epsilon)-MSR algorithm on every dataset and report
detailed results -- per-cluster radii, true approximation ratio (when
brute-force optimum is computable), and dual-variable evolution.

Usage:
    python run_experiments.py
"""
from __future__ import annotations
import os, json
import numpy as np

from cluster_data import DATASETS
from msr_algorithm import msr_algorithm
from exact_msr import best_reference
from visualize import (figure_comparison, figure_iterations,
                       figure_dual_evolution)


OUT_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def trivial_baseline(X, k):
    """Farthest-first traversal + nearest-centre + max-distance radii."""
    n = len(X)
    centres = [int(np.argmin(np.linalg.norm(X - X.mean(axis=0), axis=1)))]
    for _ in range(k - 1):
        d = np.min(np.linalg.norm(X[:, None] - X[centres], axis=-1), axis=1)
        centres.append(int(np.argmax(d)))
    assign = np.argmin(np.linalg.norm(X[:, None] - X[centres], axis=-1), axis=1)
    radii = []
    for c_idx in range(k):
        members = np.where(assign == c_idx)[0]
        if len(members) == 0:
            radii.append(0.0)
            continue
        radii.append(float(np.linalg.norm(X[members] - X[centres[c_idx]],
                                          axis=1).max()))
    return sum(radii), radii


def describe(name, X, k, truth, result, ref_sum, ref_label, baseline_sum):
    """Print a detailed per-dataset report."""
    sum_r = result["sum_radii"]
    print(f"\n=== {name}  (n={len(X)}, k={k}) ===")
    print(f"  algorithm        : Σr = {sum_r:.4f}  using "
          f"{len(result['clusters'])} cluster(s)")
    for c_idx, cl in enumerate(sorted(result["clusters"],
                                      key=lambda c: -c["radius"])):
        c_xy = cl["center_xy"]
        print(f"    cluster {c_idx:>2}: centre=({c_xy[0]:+.2f},{c_xy[1]:+.2f}) "
              f"r={cl['radius']:.3f}  |members|={len(cl['members'])}")
    print(f"  FF-traversal heur: Σr = {baseline_sum:.4f}")
    if ref_label == "exact":
        ratio = sum_r / ref_sum if ref_sum > 0 else float("inf")
        print(f"  exact OPT        : Σr = {ref_sum:.4f}    "
              f"realised approximation ratio = {ratio:.3f}×  "
              f"(theory: ≤ 3+ε)")
    else:
        print(f"  upper bnd on OPT : Σr = {ref_sum:.4f}    "
              f"(heuristic: nearest-centre over all C(n,k) centre-subsets)")
    print(f"  iterations       : {max(s.iteration for s in result['snapshots'])}")
    print(f"  final λ          : {result['lam']:.4f}")
    print(f"  Σ α_j            : {result['alpha'].sum():.4f}")


def main():
    rows = []
    for name, gen in DATASETS.items():
        X, k, truth = gen()
        result = msr_algorithm(X, k=k, eps=0.1)
        bl_sum, _ = trivial_baseline(X, k)

        # reference solution: exact OPT if feasible, else heuristic upper bound
        ref_sum, ref_centres, ref_assign, ref_label = best_reference(X, k)

        describe(name, X, k, truth, result, ref_sum, ref_label, bl_sum)

        figure_comparison(
            X, truth, result["clusters"], result["sum_radii"],
            ref_sum, ref_centres, ref_assign, ref_label,
            os.path.join(OUT_DIR, f"{name}_compare.png"))
        figure_iterations(
            X, result["snapshots"],
            os.path.join(OUT_DIR, f"{name}_iterations.png"))
        figure_dual_evolution(
            result["snapshots"],
            os.path.join(OUT_DIR, f"{name}_duals.png"))

        rows.append({
            "dataset":   name,
            "n":         len(X),
            "k":         k,
            "algo_sum":  result["sum_radii"],
            "baseline":  bl_sum,
            "reference": ref_sum,
            "ref_label": ref_label,
            "ratio":     None if ref_sum == 0
                         else result["sum_radii"] / ref_sum,
            "iterations": max(s.iteration for s in result["snapshots"]),
        })

    # final summary
    print("\n" + "=" * 86)
    print(f"{'dataset':<20}{'n':>4}{'k':>3} {'algo':>8} {'reference':>10} "
          f"{'kind':>6} {'ratio':>7} {'baseline':>10} {'iters':>6}")
    print("-" * 86)
    for r in rows:
        ref_str   = f"{r['reference']:.3f}"
        ratio_str = f"{r['ratio']:.2f}×" if r['ratio'] is not None else "  -- "
        print(f"{r['dataset']:<20}{r['n']:>4}{r['k']:>3} "
              f"{r['algo_sum']:>8.3f} {ref_str:>10} "
              f"{r['ref_label']:>6} {ratio_str:>7} "
              f"{r['baseline']:>10.3f} {r['iterations']:>6}")

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2, default=str)
    print(f"\nFigures saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
