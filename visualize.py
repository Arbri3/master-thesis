"""
Visualisations for the MSR primal-dual algorithm in R^2.

Produces:
  * a "before / ground-truth / MSR / optimal" 4-panel comparison plot,
  * a multi-panel plot showing the algorithm progressing through iterations,
  * a 'dual variables over time' line plot.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Optional

from msr_algorithm import Snapshot


# A small palette that stays readable on white background
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd",
          "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

def _setup_axes(ax, X, title, pad=1.5):
    ax.set_aspect("equal")
    ax.set_xlim(X[:, 0].min() - pad, X[:, 0].max() + pad)
    ax.set_ylim(X[:, 1].min() - pad, X[:, 1].max() + pad)
    ax.set_title(title, fontsize=10)
    ax.grid(True, alpha=0.25)


def _draw_balls(ax, balls, alpha=0.18, lw=2.0):
    """`balls`: list of (center_xy, radius, color)."""
    # draw biggest first so smaller ones land on top
    for cxy, r, col in sorted(balls, key=lambda b: -b[1]):
        r_draw = max(r, 0.10)
        circ = mpatches.Circle(cxy, r_draw, facecolor=col, alpha=alpha,
                               edgecolor=col, linewidth=lw, zorder=1)
        ax.add_patch(circ)


def plot_input(X, ax, title="Input"):
    _setup_axes(ax, X, title)
    ax.scatter(X[:, 0], X[:, 1], c="black", s=22, zorder=3)


def plot_truth(X, truth, ax, title="Ground truth"):
    _setup_axes(ax, X, title)
    if truth is None:
        ax.scatter(X[:, 0], X[:, 1], c="black", s=22, zorder=3)
        return
    cols = [COLORS[t % len(COLORS)] for t in truth]
    ax.scatter(X[:, 0], X[:, 1], c=cols, s=24,
               edgecolor="black", linewidth=0.4, zorder=3)


def plot_clustering(X, clusters, ax, title="Clustering"):
    _setup_axes(ax, X, title)
    member_color = ["black"] * len(X)
    balls = []
    for c_idx, cl in enumerate(clusters):
        col = COLORS[c_idx % len(COLORS)]
        for j in cl["members"]:
            member_color[j] = col
        balls.append((cl["center_xy"], cl["radius"], col))
    _draw_balls(ax, balls)
    for c_idx, cl in enumerate(clusters):
        col = COLORS[c_idx % len(COLORS)]
        ax.scatter(*cl["center_xy"], marker="*", s=180,
                   c=col, edgecolor="black", linewidth=0.7, zorder=4)
    ax.scatter(X[:, 0], X[:, 1], c=member_color, s=24,
               edgecolor="black", linewidth=0.4, zorder=3)


def plot_reference(X, ref_centres, ref_assign, ax, title):
    _setup_axes(ax, X, title)
    if ref_centres is None:
        ax.text(0.5, 0.5, "no reference available",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=11, color="grey")
        return
    member_color = ["black"] * len(X)
    balls = []
    for c_idx, ci in enumerate(ref_centres):
        if ci is None or ci < 0:
            continue
        col = COLORS[c_idx % len(COLORS)]
        members = np.where(ref_assign == c_idx)[0]
        if len(members) == 0:
            continue
        r = float(np.linalg.norm(X[members] - X[ci], axis=1).max())
        for j in members:
            member_color[j] = col
        balls.append((X[ci], r, col))
    _draw_balls(ax, balls)
    for c_idx, ci in enumerate(ref_centres):
        if ci is None or ci < 0:
            continue
        col = COLORS[c_idx % len(COLORS)]
        ax.scatter(*X[ci], marker="*", s=180, c=col,
                   edgecolor="black", linewidth=0.7, zorder=4)
    ax.scatter(X[:, 0], X[:, 1], c=member_color, s=24,
               edgecolor="black", linewidth=0.4, zorder=3)


def plot_snapshot(X, snap: Snapshot, ax):
    _setup_axes(ax, X,
                f"iter {snap.iteration}  "
                f"|tight|={len(snap.tight_pairs)}  "
                f"comp={len(snap.components)}  "
                f"λ={snap.lam:.2f}")

    for c_idx, comp in enumerate(snap.components):
        col = COLORS[c_idx % len(COLORS)]
        for p in comp:
            xy = X[p.i]
            circ = mpatches.Circle(xy, p.r, facecolor=col, alpha=0.10,
                                   edgecolor="none", zorder=1)
            ax.add_patch(circ)

    for p in snap.tight_pairs:
        xy = X[p.i]
        if p.r > 1e-9:
            circ = mpatches.Circle(xy, p.r, facecolor="none",
                                   edgecolor="black", linestyle="--",
                                   linewidth=0.7, alpha=0.55, zorder=2)
            ax.add_patch(circ)

    a = snap.alpha
    a_max = max(a.max(), 1e-9)
    sizes = 14 + 80 * (a / a_max)
    ax.scatter(X[:, 0], X[:, 1], s=sizes, c="black", zorder=3)


# ---------------------------------------------------------------------------
# Top-level figures
# ---------------------------------------------------------------------------

def figure_comparison(X, truth, clusters, sum_radii,
                      ref_sum, ref_centres, ref_assign, ref_label,
                      save_path):
    """Four panels: input, ground truth, MSR result, reference."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    plot_input(X, axes[0, 0], title=f"Input  (n={len(X)})")
    plot_truth(X, truth, axes[0, 1], title="Ground-truth labels")
    plot_clustering(X, clusters, axes[1, 0],
                    title=f"(3+ε)-MSR  Σr = {sum_radii:.3f}")

    if ref_label == "exact":
        ratio = sum_radii / ref_sum if ref_sum > 0 else float("inf")
        title = (f"Exact OPT  Σr = {ref_sum:.3f}\n"
                 f"realised approx ratio = {ratio:.2f}× (theory ≤ 3+ε)")
    else:
        title = (f"Upper bound on OPT  Σr = {ref_sum:.3f}\n"
                 f"(heuristic — not exact)")
    plot_reference(X, ref_centres, ref_assign, axes[1, 1], title=title)

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def figure_iterations(X, snapshots: List[Snapshot], save_path,
                      max_panels: int = 9):
    n = len(snapshots)
    if n == 0:
        return
    if n <= max_panels:
        sel = list(range(n))
    else:
        sel = sorted(set(
            [0, n - 1] +
            list(np.linspace(1, n - 2, max_panels - 2, dtype=int))
        ))
    rows = int(np.ceil(len(sel) / 3))
    cols = min(3, len(sel))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.0 * rows),
                             squeeze=False)
    for ax, idx in zip(axes.flat, sel):
        plot_snapshot(X, snapshots[idx], ax)
    for ax in axes.flat[len(sel):]:
        ax.axis("off")
    fig.suptitle("Algorithm progression: dashed = almost-tight balls, "
                 "shaded = connected components, dot size ∝ α_j",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def figure_dual_evolution(snapshots: List[Snapshot], save_path):
    """Line plot: λ over iterations, plus average / max α_j."""
    if len(snapshots) <= 1:
        return
    iters   = [s.iteration for s in snapshots]
    lam     = [s.lam for s in snapshots]
    alpha_max = [float(s.alpha.max())  for s in snapshots]
    alpha_avg = [float(s.alpha.mean()) for s in snapshots]
    n_comp  = [len(s.components) for s in snapshots]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(iters, lam, "-o", label="λ", color="#d62728")
    axes[0].plot(iters, alpha_max, "-s", label="max α_j", color="#1f77b4")
    axes[0].plot(iters, alpha_avg, "-^", label="mean α_j", color="#2ca02c")
    axes[0].set_xlabel("iteration")
    axes[0].set_ylabel("dual value")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()
    axes[0].set_title("Dual variables grow uniformly")

    axes[1].plot(iters, n_comp, "-o", color="black")
    axes[1].set_xlabel("iteration")
    axes[1].set_ylabel("# connected components of tight pairs")
    axes[1].grid(True, alpha=0.3)
    axes[1].set_title("Components shrink to ≤ k")

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
