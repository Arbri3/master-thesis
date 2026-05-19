"""
2D plots for the dimension study.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt


def plot_simplex_sweep(rows, save_path):
    ks  = np.array([r["k"]          for r in rows])
    emp = np.array([r["emp_intgap"] for r in rows])
    cf  = np.array([r["cf_intgap"]  for r in rows])

    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    ax.scatter(ks, emp, marker="o", s=70, color="#d62728", zorder=3,
               label=r"empirical $\mathrm{IntGap}$")
    ax.plot(ks, cf, "--", color="#1f77b4", linewidth=2,
            label=r"closed form $\mathrm{IntGap}=k$")
    ax.axhline(np.pi, color="grey", linestyle=":", linewidth=1.3,
               label=r"$\pi$ ($\mathbb{R}^2$ asymptote)")
    ax.set_xlabel(r"$k$  (and ambient dimension $d=k$)", fontsize=11)
    ax.set_ylabel(r"integrality gap", fontsize=11)
    ax.set_title("Integrality gap of MSR on the regular simplex\n"
                 r"in $\mathbb{R}^k$ ($n = k+1$ vertices, budget $k$)",
                 fontsize=12)
    ax.set_xticks(ks); ax.grid(True, alpha=0.3); ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_polygon_sweep(rows, save_path):
    ks  = np.array([r["k"]          for r in rows])
    emp = np.array([r["emp_intgap"] for r in rows])
    cf  = np.array([r["cf_intgap"]  for r in rows])

    fig, ax = plt.subplots(figsize=(8.0, 5.5))
    ax.scatter(ks, emp, marker="o", s=60, color="#d62728", zorder=3,
               label=r"empirical $\mathrm{IntGap}$")
    ax.plot(ks, cf, "--", color="#1f77b4", linewidth=2,
            label=r"closed form")
    ax.axhline(np.pi, color="black", linestyle=":", linewidth=1.3,
               label=r"$\pi \approx 3.14$")
    ax.set_xlabel(r"$k$", fontsize=11)
    ax.set_ylabel(r"integrality gap", fontsize=11)
    ax.set_title("Integrality gap of MSR on the regular $(k\!+\!1)$-gon "
                 r"in $\mathbb{R}^2$", fontsize=12)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_grid_heatmap(rows, save_path):
    """Heatmap of IntGap over the (d, k) grid."""
    ds = sorted({r["d"] for r in rows})
    ks = sorted({r["k"] for r in rows})
    grid = np.full((len(ds), len(ks)), np.nan)
    for r in rows:
        i = ds.index(r["d"]); j = ks.index(r["k"])
        grid[i, j] = r["emp_intgap"]

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(grid, origin="lower", cmap="viridis",
                   extent=[ks[0]-0.5, ks[-1]+0.5,
                           ds[0]-0.5, ds[-1]+0.5],
                   aspect="auto")
    fig.colorbar(im, ax=ax, label=r"integrality gap")
    ax.set_xlabel(r"cluster budget $k$", fontsize=11)
    ax.set_ylabel(r"ambient dimension $d$", fontsize=11)
    ax.set_xticks(ks); ax.set_yticks(ds)
    ax.set_title("Integrality gap of MSR over the $(d, k)$ grid\n"
                 "(polygon for $d=2$, simplex for $d \\geq k$, "
                 "near-equidistant otherwise)", fontsize=11)
    # annotate cell values
    for i, d in enumerate(ds):
        for j, k in enumerate(ks):
            v = grid[i, j]
            if not np.isnan(v):
                ax.text(k, d, f"{v:.2f}", ha="center", va="center",
                        color="white" if v < 5 else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_grid_lines(rows, save_path):
    """For each d, plot IntGap as a function of k -- one line per d."""
    ds = sorted({r["d"] for r in rows})
    ks = sorted({r["k"] for r in rows})

    fig, ax = plt.subplots(figsize=(9, 6))
    for d in ds:
        sub = [r for r in rows if r["d"] == d]
        sub.sort(key=lambda r: r["k"])
        xs = [r["k"] for r in sub]
        ys = [r["emp_intgap"] for r in sub]
        ax.plot(xs, ys, "-o", label=f"$d={d}$")
    ax.plot(ks, ks, "--", color="black", linewidth=1.0,
            label=r"$\mathrm{IntGap} = k$")
    ax.axhline(np.pi, color="grey", linestyle=":", linewidth=1.0,
               label=r"$\pi$ (planar limit)")
    ax.set_xlabel(r"cluster budget $k$", fontsize=11)
    ax.set_ylabel(r"integrality gap", fontsize=11)
    ax.set_title("IntGap vs $k$, one line per ambient dimension $d$",
                 fontsize=12)
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9, ncol=2)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_alg_vs_lp_ip(rows, save_path):
    """Show algorithm cost vs OPT_LP and OPT_IP across simplex sweep."""
    ks  = np.array([r["k"]          for r in rows])
    lp  = np.array([r["opt_lp"]     for r in rows])
    ip  = np.array([r["opt_ip"]     for r in rows])
    alg = np.array([r["alg"]        for r in rows])

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    ax = axes[0]
    ax.plot(ks, lp,  "-^", label=r"OPT$_{LP}$",  color="#1f77b4")
    ax.plot(ks, ip,  "-s", label=r"OPT$_{IP}$",  color="#d62728")
    ax.plot(ks, alg, "-o", label=r"ALG",         color="#2ca02c")
    ax.set_xlabel("k")
    ax.set_ylabel("cost")
    ax.set_title("Cost on the regular simplex")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=10)

    ax = axes[1]
    ax.plot(ks, alg/ip, "-o", label=r"ALG / OPT$_{IP}$",  color="#d62728")
    ax.plot(ks, alg/lp, "-s", label=r"ALG / OPT$_{LP}$",  color="#1f77b4")
    ax.plot(ks, ip /lp, "-^", label=r"OPT$_{IP}$ / OPT$_{LP}$ = IntGap",
            color="#2ca02c")
    ax.axhline(3.0, color="black", linestyle=":", linewidth=1.0,
               label=r"$3$")
    ax.set_xlabel("k"); ax.set_ylabel("ratio")
    ax.set_title("Ratios on the regular simplex")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
