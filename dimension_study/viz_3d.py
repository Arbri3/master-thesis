"""
3D and high-dim visualisations for the integrality-gap study.

Tools
-----
* `plot_tetrahedron_lp_ip`  -- the regular tetrahedron (k=3, d=3) with
  the LP fractional and IP integer solutions side-by-side, drawn as
  translucent spheres in matplotlib's mplot3d.
* `plot_simplex_3d`         -- the regular simplex for any k, projected
  to 3D via PCA, with IP balls drawn as 2D circles in the projection.
* `pca_project_2d`          -- PCA helper for higher-dim configurations.
"""
from __future__ import annotations
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D                      # noqa: F401
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lp_solver import solve_msr_lp
from ip_solver import solve_msr_ip
from msr_algorithm import build_pair_set

from .geometry import regular_simplex, closed_form_simplex


# ---------------------------------------------------------------------------
# Sphere mesh helper
# ---------------------------------------------------------------------------

def _sphere_xyz(centre, radius, resolution=24):
    u = np.linspace(0, 2 * np.pi, resolution)
    v = np.linspace(0, np.pi, resolution // 2)
    x = radius * np.outer(np.cos(u), np.sin(v)) + centre[0]
    y = radius * np.outer(np.sin(u), np.sin(v)) + centre[1]
    z = radius * np.outer(np.ones_like(u), np.cos(v)) + centre[2]
    return x, y, z


def _draw_simplex_skeleton(ax, P, color="grey", alpha=0.25, lw=0.6):
    n = len(P)
    for i in range(n):
        for j in range(i + 1, n):
            ax.plot([P[i, 0], P[j, 0]],
                    [P[i, 1], P[j, 1]],
                    [P[i, 2], P[j, 2]],
                    color=color, alpha=alpha, linewidth=lw)


# ---------------------------------------------------------------------------
# Main 3D figure: regular tetrahedron (k=3, d=3) with LP and IP solutions
# ---------------------------------------------------------------------------

def plot_tetrahedron_lp_ip(save_path: str):
    """
    A two-panel 3D figure:

      left  : LP fractional solution -- one translucent sphere per
              non-zero pair, opacity proportional to x*_{i,r}.
      right : IP integer solution -- one solid ball per chosen pair.

    The configuration is the regular tetrahedron in R^3 (k=3, n=4).
    """
    k = 3
    X = regular_simplex(k, d=3)              # (4, 3)
    pairs = build_pair_set(X)
    opt_lp, x_lp, _   = solve_msr_lp(X, k, pairs=pairs)
    opt_ip, ip_chosen, _, ip_clusters = solve_msr_ip(X, k, pairs=pairs)
    cf = closed_form_simplex(k)

    fig = plt.figure(figsize=(13, 5.5))
    fig.suptitle(f"Regular tetrahedron in $\\mathbb{{R}}^3$  "
                 f"(n=4 vertices, k=3 budget)\n"
                 f"OPT$_{{LP}}$ = {opt_lp:.3f},  "
                 f"OPT$_{{IP}}$ = {opt_ip:.3f},  "
                 f"IntGap = {opt_ip/opt_lp:.3f} = k = 3",
                 fontsize=11)

    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    def _setup(ax, title):
        ax.set_xlim(-1.4, 1.4); ax.set_ylim(-1.4, 1.4); ax.set_zlim(-1.4, 1.4)
        ax.set_title(title, fontsize=10)
        ax.set_box_aspect((1, 1, 1))

    # ---- LP panel
    ax = fig.add_subplot(1, 2, 1, projection="3d")
    _setup(ax, f"LP fractional solution\nOPT$_{{LP}}$ = {opt_lp:.3f}")

    # draw spheres for every pair with x* > 0.05 (opacity scales with x*)
    for t, p in enumerate(pairs):
        if x_lp[t] < 0.05:
            continue
        xs, ys, zs = _sphere_xyz(X[p.i], max(p.r, 0.04))
        ax.plot_surface(xs, ys, zs,
                        color=cols[0], alpha=min(0.30, 0.05 + 0.25 * x_lp[t]),
                        linewidth=0)
    _draw_simplex_skeleton(ax, X)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c="black", s=40, zorder=10)
    for j in range(len(X)):
        ax.text(X[j, 0]*1.18, X[j, 1]*1.18, X[j, 2]*1.18,
                str(j), fontsize=10, zorder=20)

    # ---- IP panel
    ax = fig.add_subplot(1, 2, 2, projection="3d")
    _setup(ax, f"Integer optimum\nOPT$_{{IP}}$ = {opt_ip:.3f}")
    member_color = ["black"] * len(X)
    for c_idx, cl in enumerate(ip_clusters):
        col = cols[c_idx % len(cols)]
        for j in cl["members"]:
            member_color[j] = col
        if cl["radius"] > 1e-6:
            xs, ys, zs = _sphere_xyz(X[cl["center_idx"]], cl["radius"])
            ax.plot_surface(xs, ys, zs, color=col, alpha=0.20, linewidth=0)
    _draw_simplex_skeleton(ax, X)
    ax.scatter(X[:, 0], X[:, 1], X[:, 2], c=member_color, s=42,
               edgecolor="black", linewidth=0.4, zorder=10)
    for c_idx, cl in enumerate(ip_clusters):
        col = cols[c_idx % len(cols)]
        ax.scatter(*X[cl["center_idx"]], marker="*", s=200, c=col,
                   edgecolor="black", linewidth=0.5, zorder=11)
    for j in range(len(X)):
        ax.text(X[j, 0]*1.18, X[j, 1]*1.18, X[j, 2]*1.18,
                str(j), fontsize=10, zorder=20)

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# PCA-projection: see the simplex in 2D for any d
# ---------------------------------------------------------------------------

def pca_project_2d(P: np.ndarray) -> np.ndarray:
    """Project to its top-2 PCA components."""
    P0 = P - P.mean(axis=0)
    _, _, vh = np.linalg.svd(P0, full_matrices=False)
    return P0 @ vh[:2].T


def plot_simplex_pca_grid(ks=(3, 4, 5, 6, 8, 12), save_path=""):
    """
    For each k, project the regular simplex onto its top-2 PCA axes
    and overlay the IP / LP solutions in the projection.
    """
    cols = ["#d62728", "#1f77b4"]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))

    for ax, k in zip(axes.flat, ks):
        X = regular_simplex(k)              # in R^k
        P2 = pca_project_2d(X)              # (n, 2)
        n = len(X)

        pairs = build_pair_set(X)
        opt_lp, x_lp, _   = solve_msr_lp(X, k, pairs=pairs)
        opt_ip, _, _, ip_clusters = solve_msr_ip(X, k, pairs=pairs)

        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.set_xlim(P2[:, 0].min() - 0.4, P2[:, 0].max() + 0.4)
        ax.set_ylim(P2[:, 1].min() - 0.4, P2[:, 1].max() + 0.4)

        # IP balls -- in the projection these are not exact circles, but
        # we draw circles at the projected centre with the projected
        # radius (a slight under-approximation, fine for visualisation).
        for c_idx, cl in enumerate(ip_clusters):
            col = cols[0]
            r_proj = cl["radius"]
            circ = mpatches.Circle(P2[cl["center_idx"]], max(r_proj, 0.05),
                                   facecolor=col, alpha=0.18,
                                   edgecolor=col, linewidth=1.6)
            ax.add_patch(circ)
            ax.scatter(*P2[cl["center_idx"]], marker="*", s=80, c=col,
                       edgecolor="black", linewidth=0.4)

        # all-points scatter
        ax.scatter(P2[:, 0], P2[:, 1], c="black", s=24, zorder=3)
        for j in range(n):
            ax.annotate(str(j), P2[j], xytext=(4, 4),
                        textcoords="offset points", fontsize=7, alpha=0.7)
        ax.set_title(f"k = {k}  (in $\\mathbb{{R}}^{{{k}}}$)\n"
                     f"OPT$_{{LP}}$ = {opt_lp:.3f}, "
                     f"OPT$_{{IP}}$ = {opt_ip:.3f}, "
                     f"IntGap = {opt_ip/opt_lp:.2f}", fontsize=9)

    fig.suptitle("Regular simplex in $\\mathbb{R}^k$, PCA-projected to 2D"
                 "  -- IP balls in red", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(save_path, dpi=140)
    plt.close(fig)
