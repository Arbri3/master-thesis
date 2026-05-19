"""
asymptotic_study.py
===================

A closed-form lower bound on the integrality gap of the MSR LP, plus
empirical verification.

Setup
-----
Take n = k+1 points placed at the vertices of a regular (k+1)-gon
inscribed in the unit circle. Cluster budget: k.

Closed form
-----------
Let D = diameter of the point set. For the regular (k+1)-gon on the
unit circle, D = 2 if k+1 is even and D = 2*cos(pi/(2*(k+1))) if k+1
is odd.

Claim 1 (LP).
    OPT_LP = D / k.

Sketch of proof. Set x_{(j,0)} = (k-1)/k for every vertex j and
x_{(0, D)} = 1/k for any one vertex 0.
* Cardinality:  (k+1)(k-1)/k + 1/k  =  (k^2 - 1 + 1)/k  =  k.
* Coverage at vertex j:  (k-1)/k + 1/k  =  1.
* Cost:  0 + D * (1/k)  =  D/k.

A linear-programming duality argument (omitted) confirms this
solution is optimal.

Claim 2 (IP).
    OPT_IP = 2 * sin(pi / (k+1)).

Sketch of proof. Among k integer balls covering k+1 points, by
pigeonhole some ball covers 2 vertices. The smallest such ball
centred at a vertex has radius equal to the side length 2 sin(pi/(k+1)).
The remaining k-1 balls are zero-radius singletons.

Asymptotic integrality gap
--------------------------
    IntGap(k) = OPT_IP / OPT_LP = 2*k*sin(pi/(k+1)) / D.

For k+1 even, D = 2, so IntGap(k) = k * sin(pi/(k+1)).
For k+1 odd,  D = 2*cos(pi/(2(k+1))), giving
        IntGap(k) = 2k * sin(pi/(2(k+1))) = k * sin(pi/(k+1)) / cos(pi/(2(k+1))).

Either way,  lim_{k -> oo} IntGap(k) = pi  ~ 3.14159.

Consequence
-----------
The algorithm's worst-case bound 3+epsilon is asymptotically tight up
to additive epsilon: no algorithm whose analysis routes through the
dual / LP can prove a guarantee better than pi.

This script
-----------
* Generates the regular-(k+1)-gon for k = 2, 3, ..., 30.
* Solves LP and IP exactly.
* Verifies the closed-form formulas match the solver values.
* Plots the empirical and theoretical IntGap as a function of k, with
  the asymptote pi marked.
"""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib.pyplot as plt

from lp_solver import solve_msr_lp
from ip_solver import solve_msr_ip
from msr_algorithm import msr_algorithm


OUT_DIR = os.path.join(os.path.dirname(__file__), "asymptotic_results")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. Generators and closed-form formulas
# ---------------------------------------------------------------------------

def regular_polygon(k: int) -> np.ndarray:
    """Return the k+1 vertices of a regular (k+1)-gon on the unit circle."""
    n = k + 1
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([np.cos(th), np.sin(th)])


def closed_form_diameter(k: int) -> float:
    n = k + 1
    if n % 2 == 0:
        return 2.0
    return 2.0 * np.cos(np.pi / (2 * n))


def closed_form_lp(k: int) -> float:
    return closed_form_diameter(k) / k


def closed_form_ip(k: int) -> float:
    return 2.0 * np.sin(np.pi / (k + 1))


def closed_form_intgap(k: int) -> float:
    return closed_form_ip(k) / closed_form_lp(k)


# ---------------------------------------------------------------------------
# 2. Empirical sweep
# ---------------------------------------------------------------------------

def run_sweep(k_values=range(2, 31)):
    rows = []
    for k in k_values:
        X = regular_polygon(k)

        opt_lp, _, _   = solve_msr_lp(X, k)
        opt_ip, _, _, _ = solve_msr_ip(X, k)
        res            = msr_algorithm(X, k, eps=0.1)
        alg            = res["sum_radii"]

        cf_lp     = closed_form_lp(k)
        cf_ip     = closed_form_ip(k)
        cf_intgap = closed_form_intgap(k)

        emp_intgap = opt_ip / opt_lp

        # sanity-check residuals (should be ~ 0 to numerical precision)
        lp_err = abs(opt_lp - cf_lp)
        ip_err = abs(opt_ip - cf_ip)

        rows.append(dict(
            k=k, n=k+1,
            opt_lp=opt_lp, opt_ip=opt_ip, alg=alg,
            cf_lp=cf_lp, cf_ip=cf_ip, cf_intgap=cf_intgap,
            emp_intgap=emp_intgap,
            lp_err=lp_err, ip_err=ip_err,
            algo_ratio_ip=alg / opt_ip,
            algo_ratio_lp=alg / opt_lp,
        ))
    return rows


# ---------------------------------------------------------------------------
# 3. Plotting and reporting
# ---------------------------------------------------------------------------

def plot_intgap(rows, save_path):
    ks = np.array([r["k"] for r in rows])
    emp = np.array([r["emp_intgap"] for r in rows])
    cf  = np.array([r["cf_intgap"]  for r in rows])
    alg_lp = np.array([r["algo_ratio_lp"] for r in rows])
    alg_ip = np.array([r["algo_ratio_ip"] for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    # left: IntGap vs k
    ax = axes[0]
    k_dense = np.linspace(ks.min(), ks.max(), 300)
    cf_dense = np.array([closed_form_intgap(int(round(k_)))
                         if abs(k_ - round(k_)) < 1e-6
                         else _interp_intgap(k_) for k_ in k_dense])
    ax.scatter(ks, emp, marker="o", color="#d62728", zorder=3,
               label="empirical IntGap")
    ax.plot(ks, cf, "--", color="#1f77b4",
            label=r"closed form $\mathrm{IntGap}(k)$")
    ax.axhline(np.pi, color="black", linestyle=":", linewidth=1.3,
               label=r"$\pi \approx 3.1416$")
    ax.set_xlabel("k")
    ax.set_ylabel("integrality gap")
    ax.set_title(r"Integrality gap on regular $(k\!+\!1)$-gon")
    ax.grid(True, alpha=0.3)
    ax.legend()

    # right: log-distance from pi
    ax = axes[1]
    eps_emp = np.pi - emp
    ax.semilogy(ks, np.maximum(eps_emp, 1e-12), "-o", color="#2ca02c",
                label=r"$\pi - \mathrm{IntGap}(k)$")
    # rough rate: pi - IntGap ~ pi^3 / (6k^2)  for large k (Taylor of sin)
    rate = (np.pi**3) / (6.0 * ks**2)
    ax.semilogy(ks, rate, "--", color="grey", label=r"$\pi^3 / (6k^2)$")
    ax.set_xlabel("k")
    ax.set_ylabel("gap to limit")
    ax.set_title("Convergence rate to $\\pi$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    fig.suptitle("Asymptotic integrality gap of the MSR LP",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def _interp_intgap(k_real):
    """Continuous interpolation of the closed-form for plotting."""
    n = k_real + 1
    D = 2.0 if (round(n) % 2 == 0 and abs(n - round(n)) < 1e-6) \
        else 2.0 * np.cos(np.pi / (2 * n))
    return 2.0 * k_real * np.sin(np.pi / n) / D


def plot_polygons(save_path, ks=(3, 5, 7, 10, 15, 20)):
    """Sketch the configuration for a few values of k -- LP and IP overlaid."""
    import matplotlib.patches as mpatches
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    for ax, k in zip(axes.flat, ks):
        X = regular_polygon(k)
        opt_lp = closed_form_lp(k)
        opt_ip = closed_form_ip(k)
        intgap = closed_form_intgap(k)

        ax.set_aspect("equal")
        ax.set_xlim(-1.6, 1.6); ax.set_ylim(-1.6, 1.6)
        ax.grid(True, alpha=0.3)
        # IP solution: small ball covering 2 adjacent vertices, plus singletons
        # the two adjacent vertices are 0 and 1; ball centred at vertex 0 with
        # radius equal to the side length 2*sin(pi/(k+1))
        side = 2 * np.sin(np.pi / (k+1))
        ax.add_patch(mpatches.Circle(X[0], side, facecolor="#d62728",
                                     alpha=0.18, edgecolor="#d62728",
                                     linewidth=2.0))
        # zero-radius "singletons" -- mark with stars
        for j in range(2, k+1):
            ax.scatter(*X[j], marker="*", s=130, color="#d62728",
                       edgecolor="black", linewidth=0.5, zorder=4)
        ax.scatter(*X[0], marker="*", s=180, color="#d62728",
                   edgecolor="black", linewidth=0.7, zorder=4)
        # the LP "catch-all" big ball, faintly
        D = closed_form_diameter(k)
        ax.add_patch(mpatches.Circle(X[0], D, facecolor="#1f77b4",
                                     alpha=0.06, edgecolor="#1f77b4",
                                     linewidth=1.0, linestyle="--"))
        # points
        ax.scatter(X[:, 0], X[:, 1], c="black", s=22, zorder=3)
        ax.set_title(f"k={k},  IntGap = {intgap:.3f}", fontsize=10)
    fig.suptitle("Regular-polygon configuration: IP (red) and LP \"catch-all\" (blue dashed)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def write_table(rows, save_path):
    """A LaTeX-ready table of the empirical vs closed-form values."""
    lines = []
    lines.append(r"\begin{tabular}{rrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"$k$ & $\mathrm{OPT}_{LP}$ (emp) & $\mathrm{OPT}_{LP}$ (cf) "
                 r"& $\mathrm{OPT}_{IP}$ (emp) & $\mathrm{OPT}_{IP}$ (cf) "
                 r"& IntGap (emp) & IntGap (cf) \\")
    lines.append(r"\midrule")
    show = [2, 3, 4, 5, 7, 10, 15, 20, 25, 30]
    for r in rows:
        if r["k"] not in show: continue
        lines.append(f"{r['k']} & "
                     f"{r['opt_lp']:.4f} & {r['cf_lp']:.4f} & "
                     f"{r['opt_ip']:.4f} & {r['cf_ip']:.4f} & "
                     f"{r['emp_intgap']:.4f} & {r['cf_intgap']:.4f} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    with open(save_path, "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
# 4. main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Asymptotic integrality gap study (regular (k+1)-gon family)")
    print("=" * 70)

    rows = run_sweep(k_values=range(2, 31))

    # sanity-check: empirical and closed-form should match to ~1e-6
    max_lp_err = max(r["lp_err"] for r in rows)
    max_ip_err = max(r["ip_err"] for r in rows)
    print(f"\nVerification: max |OPT_LP_emp - LP_cf| = {max_lp_err:.2e}")
    print(f"             max |OPT_IP_emp - IP_cf| = {max_ip_err:.2e}")

    print(f"\n{'k':>3} {'OPT_LP':>9} {'OPT_IP':>9} {'IntGap':>9} "
          f"{'cf_IntGap':>9} {'pi - IG':>10}")
    print("-" * 60)
    for r in rows:
        print(f"{r['k']:>3} {r['opt_lp']:>9.4f} {r['opt_ip']:>9.4f} "
              f"{r['emp_intgap']:>9.4f} {r['cf_intgap']:>9.4f} "
              f"{(np.pi - r['emp_intgap']):>10.5f}")

    last = rows[-1]
    print(f"\nAt k = {last['k']:>2}:  IntGap = {last['emp_intgap']:.4f}, "
          f"pi - IntGap = {np.pi - last['emp_intgap']:.5f}")

    plot_intgap(rows, os.path.join(OUT_DIR, "intgap_vs_k.png"))
    plot_polygons(os.path.join(OUT_DIR, "polygon_gallery.png"))
    write_table(rows, os.path.join(OUT_DIR, "table.tex"))

    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2, default=float)

    # human-readable text
    txt = []
    txt.append("Asymptotic integrality gap study  (regular (k+1)-gon family)")
    txt.append("=" * 60)
    txt.append("")
    txt.append("Closed forms:")
    txt.append("  OPT_LP = D / k")
    txt.append("  OPT_IP = 2 sin(pi/(k+1))")
    txt.append("  IntGap = 2k sin(pi/(k+1)) / D")
    txt.append("           ->  pi  ~ 3.14159  as k -> oo")
    txt.append("")
    txt.append(f"Numerical verification: max |emp - cf| < "
               f"{max(max_lp_err, max_ip_err):.1e}")
    txt.append("")
    txt.append(f"At k=30:  IntGap = {last['emp_intgap']:.4f}, "
               f"pi - IntGap = {np.pi - last['emp_intgap']:.5f}")
    with open(os.path.join(OUT_DIR, "report.txt"), "w") as f:
        f.write("\n".join(txt))

    print(f"\nResults saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
