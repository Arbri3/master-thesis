"""
integrality_gap.py
==================

An empirical study of the integrality gap of the MSR LP relaxation.

Definitions used throughout
---------------------------
  OPT_LP    : optimum of (P)                                (lower bound)
  OPT_IP    : optimum of the integer program                (true OPT)
  ALG       : the (3+epsilon)-MSR algorithm's output        (upper bound on OPT_IP)
  DUAL_alg  : the algorithm's own dual value, sum alpha - k*lambda

The chain of inequalities
        DUAL_alg  <=  OPT_LP  <=  OPT_IP  <=  ALG  <=  (3+eps) OPT_IP
gives us four ratios worth tracking:
        IntGap     = OPT_IP / OPT_LP        (integrality gap of the LP)
        DualSlack  = OPT_LP / DUAL_alg      (how good is the algorithm's dual?)
        Approx     = ALG / OPT_IP           (realised approximation ratio)
        VsLP       = ALG / OPT_LP           (algorithm cost vs LP lower bound;
                                             theory says this is <= 3+eps)

The (3+epsilon) algorithm proves IntGap <= 3+epsilon.  Empirically we
expect IntGap to be much smaller than the worst-case bound -- just how
much smaller is the question this script is built to answer.

What this file does
-------------------
1. compute_one(X, k)   -- runs LP, dual, IP, ALG and packs everything.
2. random_study(...)   -- runs many random small instances; saves a CSV
                          and a 4-panel histogram of the ratios.
3. adversarial_search  -- random-restart local search over point
                          coordinates, trying to MAXIMISE IntGap.
4. main()              -- runs everything, saves figures, prints a
                          short report.
"""
from __future__ import annotations
import os, csv, json, time
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Callable
import numpy as np
import matplotlib.pyplot as plt

from msr_algorithm import msr_algorithm, build_pair_set
from lp_solver import solve_msr_lp, solve_msr_dual
from ip_solver import solve_msr_ip


OUT_DIR = os.path.join(os.path.dirname(__file__), "gap_results")
os.makedirs(OUT_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# 1. compute everything for one instance
# ---------------------------------------------------------------------------

@dataclass
class GapResult:
    n: int
    k: int
    opt_lp:    float
    opt_ip:    float
    alg:       float
    dual_alg:  float
    int_gap:   float       # OPT_IP / OPT_LP
    dual_slack: float      # OPT_LP / DUAL_alg  (>= 1)
    approx:    float       # ALG / OPT_IP
    vs_lp:     float       # ALG / OPT_LP


def compute_one(X: np.ndarray, k: int, eps: float = 0.1) -> GapResult:
    pairs = build_pair_set(X)
    opt_lp, x_lp, _   = solve_msr_lp(X, k, pairs=pairs)
    opt_ip, _, _, _   = solve_msr_ip(X, k, pairs=pairs)
    res               = msr_algorithm(X, k, eps=eps)
    alg               = res["sum_radii"]
    dual_alg          = float(res["alpha"].sum() - k * res["lam"])

    # be defensive about round-off
    int_gap    = opt_ip / max(opt_lp, 1e-12)
    dual_slack = opt_lp / max(dual_alg, 1e-12)
    approx     = alg    / max(opt_ip, 1e-12)
    vs_lp      = alg    / max(opt_lp, 1e-12)

    return GapResult(len(X), k, opt_lp, opt_ip, alg, dual_alg,
                     int_gap, dual_slack, approx, vs_lp)


def compute_one_full(X: np.ndarray, k: int, eps: float = 0.1):
    """Like compute_one, but also returns full solutions for visualisation."""
    pairs = build_pair_set(X)
    opt_lp, x_lp, _      = solve_msr_lp(X, k, pairs=pairs)
    opt_ip, ip_chosen, x_ip, ip_clusters = solve_msr_ip(X, k, pairs=pairs)
    res                  = msr_algorithm(X, k, eps=eps)
    return dict(
        X=X, k=k,
        pairs=pairs,
        opt_lp=opt_lp,    x_lp=x_lp,
        opt_ip=opt_ip,    ip_chosen=ip_chosen, x_ip=x_ip, ip_clusters=ip_clusters,
        alg=res["sum_radii"], alg_clusters=res["clusters"],
        alpha=res["alpha"], lam=res["lam"],
        int_gap=opt_ip / max(opt_lp, 1e-12),
        approx=res["sum_radii"] / max(opt_ip, 1e-12),
    )


# ---------------------------------------------------------------------------
# 2. random study
# ---------------------------------------------------------------------------

def gen_random_instance(n: int, k: int, seed: int = 0,
                        kind: str = "regular_polygon") -> np.ndarray:
    """
    Generators chosen to stress the LP relaxation.

    The "easy" generators (uniform, blobs, ring, grid) are gone --
    they almost always give IntGap ~ 1. The ones below are designed
    around symmetries or set-cover-like overlap, which is where strict
    integrality gaps come from.
    """
    rng = np.random.default_rng(seed)

    if kind == "regular_polygon":
        # n equally-spaced points on a circle. Fractional symmetric
        # solutions are natural; the IP must commit to one orientation.
        R = 1.0
        th = np.linspace(0, 2*np.pi, n, endpoint=False) + rng.uniform(0, 0.1)
        return np.column_stack([R*np.cos(th), R*np.sin(th)]) \
               + 0.02 * rng.normal(size=(n, 2))

    if kind == "two_polygons":
        # two regular polygons of different radii sharing a centre.
        # Tightens the constraint between covering inner vs outer points.
        n1, n2 = n // 2, n - n // 2
        th1 = np.linspace(0, 2*np.pi, n1, endpoint=False)
        th2 = np.linspace(0, 2*np.pi, n2, endpoint=False) + np.pi / n2
        inner = 0.6 * np.column_stack([np.cos(th1), np.sin(th1)])
        outer = 1.4 * np.column_stack([np.cos(th2), np.sin(th2)])
        return np.vstack([inner, outer]) \
               + 0.02 * rng.normal(size=(n, 2))

    if kind == "set_cover_gadget":
        # Points laid out so that several different balls cover almost
        # the same subset. The LP can split mass; the IP cannot.
        # Three "rays" of points emanating from a central cluster.
        rays = 3
        per = n // rays
        out = []
        for r_idx in range(rays):
            ang = 2*np.pi*r_idx/rays + rng.uniform(0, 0.05)
            for t in range(per):
                rad = 0.5 + t*0.7
                out.append([rad*np.cos(ang), rad*np.sin(ang)])
        # fill the rest randomly near the centre
        for _ in range(n - rays*per):
            out.append(rng.normal(scale=0.3, size=2))
        return np.array(out) + 0.03 * rng.normal(size=(n, 2))

    if kind == "near_collinear":
        # Points along a slightly bent line -- forces hard 1D-like cluster
        # decisions, which the LP can fractionally smear over.
        xs = np.linspace(0, n - 1, n)
        ys = 0.05 * np.sin(0.7 * xs) + 0.04 * rng.normal(size=n)
        return np.column_stack([xs, ys])

    if kind == "k_plus_one_clumps":
        # k+1 tight clumps of points -- forces the algorithm to merge
        # at least two of them. A natural setting where MSR is "hard".
        n_clumps = k + 1
        per = max(1, n // n_clumps)
        centres = rng.uniform(0, 5, (n_clumps, 2))
        # ensure the clumps are not too close
        for _ in range(50):
            ok = True
            for i in range(n_clumps):
                for j in range(i+1, n_clumps):
                    if np.linalg.norm(centres[i]-centres[j]) < 1.5:
                        centres[j] = rng.uniform(0, 5, 2)
                        ok = False
            if ok: break
        out = []
        for c in centres:
            out.append(c + rng.normal(scale=0.2, size=(per, 2)))
        # fill remainder
        for _ in range(n - n_clumps*per):
            c = centres[rng.integers(n_clumps)]
            out.append(c + rng.normal(scale=0.2, size=2))
        return np.vstack(out) if all(o.ndim == 2 for o in out) \
               else np.array([np.atleast_2d(o)[0] for o in out])

    if kind == "fano_like":
        # Inspired by set-cover hard instances: 7 points in a
        # configuration where every "natural" ball covers 3 of them
        # and any 3 balls cover them all -- but the IP must pick which
        # exact 3 balls to commit to.
        # We embed it in R^2 via slight distortion.
        base = np.array([
            [0.0, 0.0], [2.0, 0.0], [4.0, 0.0],
            [1.0, 1.7], [3.0, 1.7],
            [2.0, 0.6], [2.0, 1.1],
        ])
        if n > 7:
            extra = rng.uniform([0,0],[4,2], (n-7, 2))
            base = np.vstack([base, extra])
        return base[:n] + 0.05*rng.normal(size=(n, 2))

    raise ValueError(kind)


def random_study(n_instances: int = 60,
                 sizes: List[int] = (8, 10, 12),
                 kinds: List[str] = ("regular_polygon", "two_polygons",
                                     "set_cover_gadget", "near_collinear",
                                     "k_plus_one_clumps", "fano_like"),
                 ks: List[int] = (2, 3),
                 verbose: bool = True) -> List[Dict]:
    """
    Run a smaller set of HARDER instances; return a list of records.

    `n_instances` is now the number of *seeds per (size, kind, k) cell*
    -- so the total number of records is roughly
        n_instances * |sizes| * |kinds| * |ks|.
    """
    records: List[Dict] = []
    seed = 1000
    t0 = time.time()
    for inst in range(n_instances):
        for n in sizes:
            for kind in kinds:
                for k in ks:
                    if k >= n:                # nothing to cluster
                        continue
                    seed += 1
                    X = gen_random_instance(n, k, seed=seed, kind=kind)
                    try:
                        gr = compute_one(X, k)
                    except Exception as e:
                        if verbose:
                            print(f"  skipped seed={seed} kind={kind}: {e}")
                        continue
                    rec = asdict(gr)
                    rec.update(dict(seed=seed, kind=kind))
                    records.append(rec)
        if verbose:
            print(f"  inst {inst+1}/{n_instances}  total {len(records)}  "
                  f"elapsed {time.time()-t0:.1f}s")
    return records


# ---------------------------------------------------------------------------
# 3. adversarial search for high-IntGap instances
# ---------------------------------------------------------------------------

def adversarial_search(n: int = 8, k: int = 3,
                       n_restarts: int = 8,
                       n_steps: int = 250,
                       perturb: float = 0.4,
                       seeds: List[np.ndarray] | None = None,
                       verbose: bool = True) -> Dict:
    """
    Random-restart local search over point coordinates, trying to
    MAXIMISE IntGap = OPT_IP / OPT_LP.

    Optionally takes a list of `seeds` (each a (n, 2) array) that are
    used as starting points before falling back to random ones. This
    lets us re-launch around any previously discovered hard instance,
    and also seed from each of the structured hard-instance kinds.

    A small *simulated-annealing* twist is included: with probability
    decreasing in `step`, an uphill-only move is replaced by an
    accept-with-small-decrease move, to escape narrow local maxima.
    """
    rng = np.random.default_rng(0)
    out_records = []

    seed_list: List[np.ndarray] = []
    if seeds is not None:
        seed_list.extend([s.copy() for s in seeds])
    while len(seed_list) < n_restarts:
        seed_list.append(rng.uniform(0, 5, (n, 2)))

    best_X, best_gap = None, 1.0

    for restart in range(n_restarts):
        X = seed_list[restart].copy()
        if X.shape[0] != n:
            X = X[:n] if X.shape[0] >= n else \
                np.vstack([X, rng.uniform(0, 5, (n - X.shape[0], 2))])
        try:
            cur = compute_one(X, k).int_gap
        except Exception:
            cur = 1.0

        accepts = 0
        for step in range(n_steps):
            j = rng.integers(n)
            d = rng.integers(2)
            old = X[j, d]
            sigma = perturb * (1.0 - 0.6 * step / n_steps)
            X[j, d] = old + rng.normal(scale=sigma)
            try:
                new_gap = compute_one(X, k).int_gap
            except Exception:
                new_gap = 1.0
            # primary: accept improvement
            if new_gap > cur + 1e-9:
                cur = new_gap
                accepts += 1
            else:
                # SA-light: rare downhill accept early on
                p_down = 0.04 * (1.0 - step / n_steps)
                if rng.random() < p_down and new_gap >= cur - 0.05:
                    cur = new_gap
                else:
                    X[j, d] = old        # reject

        if cur > best_gap:
            best_gap = cur
            best_X = X.copy()

        if verbose:
            print(f"  restart {restart+1}/{n_restarts}: "
                  f"end IntGap = {cur:.4f}  ({accepts} improving moves)")

        out_records.append(dict(restart=restart, end_gap=cur,
                                X=X.tolist()))

    return dict(best_X=best_X, best_gap=best_gap, restarts=out_records)


# ---------------------------------------------------------------------------
# 4. plotting
# ---------------------------------------------------------------------------

def plot_histograms(records: List[Dict], save_path: str):
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    metrics = [("int_gap",   r"Integrality gap  OPT$_{IP}$ / OPT$_{LP}$"),
               ("approx",    r"Realised approx  ALG / OPT$_{IP}$"),
               ("vs_lp",     r"ALG / OPT$_{LP}$  (theory $\leq 3+\varepsilon$)"),
               ("dual_slack", r"Algo dual gap  OPT$_{LP}$ / DUAL$_{alg}$")]
    for ax, (key, label) in zip(axes.flat, metrics):
        vals = [r[key] for r in records]
        ax.hist(vals, bins=30, color="#1f77b4", edgecolor="white")
        ax.axvline(1.0, color="grey", linestyle="--", linewidth=1)
        ax.axvline(np.median(vals), color="#d62728",
                   linestyle="-", linewidth=1.5,
                   label=f"median {np.median(vals):.3f}")
        ax.axvline(np.max(vals), color="#2ca02c",
                   linestyle="-", linewidth=1.5,
                   label=f"max {np.max(vals):.3f}")
        if key == "vs_lp":
            ax.axvline(3.1, color="black", linestyle=":", linewidth=1.5,
                       label=r"$3+\varepsilon$")
        ax.set_xlabel(label)
        ax.set_ylabel("# instances")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Empirical study of the MSR LP "
                 f"({len(records)} instances)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_scatter(records: List[Dict], save_path: str):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    lp = np.array([r["opt_lp"] for r in records])
    ip = np.array([r["opt_ip"] for r in records])
    alg = np.array([r["alg"] for r in records])

    ax = axes[0]
    ax.scatter(lp, ip, alpha=0.6, s=22)
    lim = max(lp.max(), ip.max()) * 1.05
    ax.plot([0, lim], [0, lim], "--", color="grey", label="$y=x$")
    ax.set_xlabel(r"OPT$_{LP}$")
    ax.set_ylabel(r"OPT$_{IP}$")
    ax.set_title("LP relaxation vs integer optimum")
    ax.grid(True, alpha=0.3); ax.legend()

    ax = axes[1]
    ax.scatter(ip, alg, alpha=0.6, s=22, color="#d62728")
    lim = max(ip.max(), alg.max()) * 1.05
    ax.plot([0, lim], [0, lim], "--", color="grey", label="$y=x$")
    ax.plot([0, lim], [0, 3.1*lim], ":", color="black",
            label=r"$y = (3+\varepsilon)\,x$")
    ax.set_xlabel(r"OPT$_{IP}$")
    ax.set_ylabel(r"ALG")
    ax.set_title("Integer optimum vs algorithm output")
    ax.grid(True, alpha=0.3); ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_instance_detail(full: Dict, save_path: str,
                         title_suffix: str = ""):
    """
    Three-panel visualisation of one instance:

      panel 1  --  LP solution (every pair (i,r) with x*_{i,r} > 0.05
                   shown as a faded blue disk; opacity scales with x*)
      panel 2  --  IP solution (cluster balls + colour-coded members)
      panel 3  --  Algorithm output (cluster balls + colour-coded members)

    We also annotate every chosen ball with its centre index and radius.
    """
    import matplotlib.patches as mpatches
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd",
            "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
    X = full["X"]; k = full["k"]
    n = len(X)

    pad = 1.0
    xlim = (X[:,0].min()-pad, X[:,0].max()+pad)
    ylim = (X[:,1].min()-pad, X[:,1].max()+pad)

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2))
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)

    # ---- panel 1: LP fractional support
    ax = axes[0]
    pairs = full["pairs"]; x_lp = full["x_lp"]
    sup = [(t, x_lp[t]) for t in range(len(pairs)) if x_lp[t] > 0.02]
    sup.sort(key=lambda t: -t[1])
    for t, xv in sup:
        p = pairs[t]
        xy = X[p.i]
        circ = mpatches.Circle(xy, max(p.r, 0.05),
                               facecolor="#1f77b4",
                               alpha=min(0.18, 0.05 + 0.20*xv),
                               edgecolor="#1f77b4",
                               linewidth=0.4 + 1.2*xv,
                               linestyle="--")
        ax.add_patch(circ)
    ax.scatter(X[:,0], X[:,1], c="black", s=22, zorder=3)
    for j in range(n):
        ax.annotate(str(j), X[j], xytext=(4, 4),
                    textcoords="offset points", fontsize=7, alpha=0.7)
    ax.set_title(rf"LP fractional sol  OPT$_{{LP}}$={full['opt_lp']:.3f}"
                 + "\n"
                 + rf"({len(sup)} pairs in support)", fontsize=10)

    # ---- panel 2: IP solution (true OPT)
    ax = axes[1]
    member_color = ["black"] * n
    for c_idx, cl in enumerate(full["ip_clusters"]):
        col = cols[c_idx % len(cols)]
        for j in cl["members"]: member_color[j] = col
        circ = mpatches.Circle(X[cl["center_idx"]], max(cl["radius"], 0.05),
                               facecolor=col, alpha=0.16,
                               edgecolor=col, linewidth=2.0)
        ax.add_patch(circ)
        ax.scatter(*X[cl["center_idx"]], marker="*", s=180, c=col,
                   edgecolor="black", linewidth=0.7, zorder=4)
        ax.annotate(rf"$i={cl['center_idx']}$"
                    "\n"
                    rf"$r={cl['radius']:.2f}$",
                    X[cl["center_idx"]],
                    xytext=(7, 7), textcoords="offset points",
                    fontsize=8, color=col,
                    bbox=dict(boxstyle="round,pad=0.15",
                              fc="white", ec=col, alpha=0.85))
    ax.scatter(X[:,0], X[:,1], c=member_color, s=24,
               edgecolor="black", linewidth=0.4, zorder=3)
    for j in range(n):
        ax.annotate(str(j), X[j], xytext=(4, 4),
                    textcoords="offset points", fontsize=7, alpha=0.7)
    ax.set_title(rf"Integer optimum  OPT$_{{IP}}$={full['opt_ip']:.3f}"
                 + "\n" +
                 rf"IntGap = {full['int_gap']:.3f}"
                 + f"  ({len(full['ip_clusters'])} clusters)",
                 fontsize=10)

    # ---- panel 3: algorithm
    ax = axes[2]
    member_color = ["black"] * n
    for c_idx, cl in enumerate(full["alg_clusters"]):
        col = cols[c_idx % len(cols)]
        for j in cl["members"]: member_color[j] = col
        circ = mpatches.Circle(cl["center_xy"], max(cl["radius"], 0.05),
                               facecolor=col, alpha=0.16,
                               edgecolor=col, linewidth=2.0)
        ax.add_patch(circ)
        ax.scatter(*cl["center_xy"], marker="*", s=180, c=col,
                   edgecolor="black", linewidth=0.7, zorder=4)
        ax.annotate(rf"$r={cl['radius']:.2f}$",
                    cl["center_xy"],
                    xytext=(7, 7), textcoords="offset points",
                    fontsize=8, color=col,
                    bbox=dict(boxstyle="round,pad=0.15",
                              fc="white", ec=col, alpha=0.85))
    ax.scatter(X[:,0], X[:,1], c=member_color, s=24,
               edgecolor="black", linewidth=0.4, zorder=3)
    for j in range(n):
        ax.annotate(str(j), X[j], xytext=(4, 4),
                    textcoords="offset points", fontsize=7, alpha=0.7)
    ax.set_title(rf"Algorithm  ALG={full['alg']:.3f}"
                 + "\n" +
                 rf"ratio = {full['approx']:.3f}"
                 + f"  ({len(full['alg_clusters'])} clusters)",
                 fontsize=10)

    fig.suptitle(f"Detailed view  --  n={n}, k={k}{title_suffix}",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_gallery(instances: List[Dict], save_path: str):
    """A grid: one row per instance, three columns (LP / IP / ALG)."""
    import matplotlib.patches as mpatches
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd",
            "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
    rows = len(instances)
    fig, axes = plt.subplots(rows, 3, figsize=(13.5, 4.0*rows),
                             squeeze=False)

    for ridx, full in enumerate(instances):
        X = full["X"]; n = len(X); k = full["k"]
        pad = 0.8
        xlim = (X[:,0].min()-pad, X[:,0].max()+pad)
        ylim = (X[:,1].min()-pad, X[:,1].max()+pad)
        for cidx in range(3):
            ax = axes[ridx, cidx]
            ax.set_aspect("equal")
            ax.set_xlim(*xlim); ax.set_ylim(*ylim)
            ax.grid(True, alpha=0.3)
            ax.tick_params(labelsize=7)

        # LP panel
        ax = axes[ridx, 0]
        for t, xv in [(t, full["x_lp"][t]) for t in range(len(full["pairs"]))
                       if full["x_lp"][t] > 0.02]:
            p = full["pairs"][t]
            circ = mpatches.Circle(X[p.i], max(p.r, 0.05),
                                   facecolor="#1f77b4",
                                   alpha=min(0.18, 0.04+0.20*xv),
                                   edgecolor="#1f77b4",
                                   linewidth=0.3 + 1.0*xv,
                                   linestyle="--")
            ax.add_patch(circ)
        ax.scatter(X[:,0], X[:,1], c="black", s=18, zorder=3)
        ax.set_title(rf"LP  OPT={full['opt_lp']:.3f}", fontsize=9)
        if cidx == 0:
            ax.set_ylabel(f"{full['kind']}\nn={n}, k={k}\n"
                          rf"IntGap={full['int_gap']:.3f}",
                          fontsize=8)

        # IP panel
        ax = axes[ridx, 1]
        member_color = ["black"] * n
        for c_idx, cl in enumerate(full["ip_clusters"]):
            col = cols[c_idx % len(cols)]
            for j in cl["members"]: member_color[j] = col
            circ = mpatches.Circle(X[cl["center_idx"]], max(cl["radius"], 0.05),
                                   facecolor=col, alpha=0.16,
                                   edgecolor=col, linewidth=1.8)
            ax.add_patch(circ)
            ax.scatter(*X[cl["center_idx"]], marker="*", s=110, c=col,
                       edgecolor="black", linewidth=0.6, zorder=4)
        ax.scatter(X[:,0], X[:,1], c=member_color, s=22,
                   edgecolor="black", linewidth=0.3, zorder=3)
        ax.set_title(rf"IP  OPT={full['opt_ip']:.3f}", fontsize=9)

        # ALG panel
        ax = axes[ridx, 2]
        member_color = ["black"] * n
        for c_idx, cl in enumerate(full["alg_clusters"]):
            col = cols[c_idx % len(cols)]
            for j in cl["members"]: member_color[j] = col
            circ = mpatches.Circle(cl["center_xy"], max(cl["radius"], 0.05),
                                   facecolor=col, alpha=0.16,
                                   edgecolor=col, linewidth=1.8)
            ax.add_patch(circ)
            ax.scatter(*cl["center_xy"], marker="*", s=110, c=col,
                       edgecolor="black", linewidth=0.6, zorder=4)
        ax.scatter(X[:,0], X[:,1], c=member_color, s=22,
                   edgecolor="black", linewidth=0.3, zorder=3)
        ax.set_title(rf"ALG = {full['alg']:.3f}  "
                     rf"(ratio {full['approx']:.3f})", fontsize=9)

    fig.suptitle(f"Gallery: {rows} hard instances "
                 r"(LP fractional / IP optimum / Algorithm)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def write_solution_text(full: Dict, path: str):
    """Write a plain-text dump of LP fractional support + IP + ALG clusters."""
    X = full["X"]; n = len(X); k = full["k"]
    out = []
    out.append(f"Detailed solution dump  -- n = {n}, k = {k}")
    out.append("=" * 60)
    out.append(f"OPT_LP = {full['opt_lp']:.4f}")
    out.append(f"OPT_IP = {full['opt_ip']:.4f}")
    out.append(f"ALG    = {full['alg']:.4f}")
    out.append(f"IntGap = {full['int_gap']:.4f}")
    out.append("")

    out.append("Points")
    out.append("-" * 30)
    for j in range(n):
        out.append(f"  {j:>3d}: ({X[j,0]:+.3f}, {X[j,1]:+.3f})")
    out.append("")

    out.append("LP fractional support  (only x*_{i,r} >= 0.02)")
    out.append("-" * 50)
    sup = sorted([(t, full["x_lp"][t]) for t in range(len(full["pairs"]))
                  if full["x_lp"][t] > 0.02], key=lambda t: -t[1])
    for t, xv in sup:
        p = full["pairs"][t]
        out.append(f"  pair (i={p.i:>2}, r={p.r:.4f})  "
                   f"x* = {xv:.4f}  covers {sorted(p.covered)}")
    out.append("")

    out.append("IP solution clusters  (true OPT)")
    out.append("-" * 50)
    for c_idx, cl in enumerate(full["ip_clusters"]):
        ci = cl["center_idx"]
        out.append(f"  cluster {c_idx}: centre = point {ci} "
                   f"({X[ci,0]:+.3f}, {X[ci,1]:+.3f}),  "
                   f"r = {cl['radius']:.4f},  "
                   f"members = {sorted(cl['members'])}")
    out.append("")

    out.append("Algorithm output clusters")
    out.append("-" * 50)
    for c_idx, cl in enumerate(full["alg_clusters"]):
        out.append(f"  cluster {c_idx}: centre at ({cl['center_xy'][0]:+.3f}, "
                   f"{cl['center_xy'][1]:+.3f}),  "
                   f"r = {cl['radius']:.4f},  "
                   f"members = {sorted(cl['members'])}")

    with open(path, "w") as f:
        f.write("\n".join(out))


def plot_adversarial(adv_X: np.ndarray, adv_gap: float, k: int,
                     save_path: str):
    """Show the adversarial instance, its LP solution, and its IP solution."""
    full = compute_one_full(adv_X, k)
    plot_instance_detail(full, save_path,
                         title_suffix=f"  (adversarial, IntGap={adv_gap:.3f})")




# ---------------------------------------------------------------------------
# 5. main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("Empirical study of the MSR LP integrality gap")
    print("(Stress-test edition: fewer instances, harder configurations.)")
    print("=" * 70)

    # ---- Phase 1: focused study on hard configurations.
    # Now using MILP for IP, so n can be much larger.
    print("\n[1/4] Focused study on stress-test instance families...")
    HARD_KINDS = ("regular_polygon", "two_polygons", "set_cover_gadget",
                  "near_collinear", "k_plus_one_clumps", "fano_like")
    records = random_study(n_instances=4,        # 4 seeds per cell
                           sizes=(15, 20, 25),    # MUCH bigger now
                           kinds=HARD_KINDS,
                           ks=(3, 4, 5))
    print(f"      collected {len(records)} valid instances")

    # save raw records
    with open(os.path.join(OUT_DIR, "random_study.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        for r in records:
            w.writerow(r)

    # summary
    def summary(records, key):
        v = np.array([r[key] for r in records])
        return v.min(), np.median(v), v.mean(), v.max()

    print()
    print(f"  {'metric':<14} {'min':>8} {'median':>8} {'mean':>8} {'max':>8}")
    for key in ["int_gap", "approx", "vs_lp", "dual_slack"]:
        mn, md, mn_, mx = summary(records, key)
        print(f"  {key:<14} {mn:>8.3f} {md:>8.3f} {mn_:>8.3f} {mx:>8.3f}")

    # per-kind breakdown so we can see which families are hard
    print(f"\n  per-kind max IntGap and Approx:")
    print(f"  {'kind':<22} {'#':>3} {'med IG':>7} {'max IG':>7} "
          f"{'med App':>7} {'max App':>7}")
    for kind in HARD_KINDS:
        sub = [r for r in records if r["kind"] == kind]
        if not sub: continue
        igs = [r["int_gap"] for r in sub]
        aps = [r["approx"]  for r in sub]
        print(f"  {kind:<22} {len(sub):>3} "
              f"{np.median(igs):>7.3f} {max(igs):>7.3f} "
              f"{np.median(aps):>7.3f} {max(aps):>7.3f}")

    plot_histograms(records, os.path.join(OUT_DIR, "histograms.png"))
    plot_scatter(records,    os.path.join(OUT_DIR, "scatter.png"))

    # also save the top 3 hardest instances (highest IntGap) for inspection
    top = sorted(records, key=lambda r: -r["int_gap"])[:3]
    with open(os.path.join(OUT_DIR, "top_hardest.txt"), "w") as f:
        f.write("Top hardest instances by IntGap\n")
        for r in top:
            f.write(f"  kind={r['kind']:<20} n={r['n']} k={r['k']} "
                    f"seed={r['seed']}  IntGap={r['int_gap']:.4f}  "
                    f"Approx={r['approx']:.4f}\n")

    # ---- Phase 2: gallery of representative hard instances
    print("\n[2/4] Building gallery of detailed solutions...")
    # pick the top-IntGap instance from each kind (with n in {15, 20})
    gallery_records = []
    for kind in HARD_KINDS:
        sub = [r for r in records if r["kind"] == kind and r["n"] in (15, 20)]
        if not sub: continue
        best = max(sub, key=lambda r: r["int_gap"])
        gallery_records.append(best)

    gallery_full = []
    for rec in gallery_records:
        X = gen_random_instance(rec["n"], rec["k"], seed=rec["seed"],
                                kind=rec["kind"])
        full = compute_one_full(X, rec["k"])
        full["kind"] = rec["kind"]
        gallery_full.append(full)
        # also write a per-instance detailed solution dump
        write_solution_text(full, os.path.join(
            OUT_DIR,
            f"solution_{rec['kind']}_n{rec['n']}_k{rec['k']}.txt"))
        plot_instance_detail(full, os.path.join(
            OUT_DIR,
            f"solution_{rec['kind']}_n{rec['n']}_k{rec['k']}.png"),
            title_suffix=f"  ({rec['kind']})")
        print(f"      {rec['kind']:<22} n={rec['n']} k={rec['k']}  "
              f"IntGap={rec['int_gap']:.3f}  "
              f"saved solution_{rec['kind']}_n{rec['n']}_k{rec['k']}.png")

    plot_gallery(gallery_full, os.path.join(OUT_DIR, "gallery.png"))

    # ---- Phase 3: adversarial search at n=15
    print("\n[3/4] Adversarial search at larger n...")
    seeds = []
    # top hardest random instances at n in {15, 20} as seeds
    top_big = sorted([r for r in records if r["n"] in (15, 20)],
                     key=lambda r: -r["int_gap"])[:6]
    for r in top_big:
        seeds.append(gen_random_instance(r["n"], r["k"], seed=r["seed"],
                                         kind=r["kind"]))
    # previously saved best, if any (resize if needed)
    prev_path = os.path.join(OUT_DIR, "adversarial_X.npy")
    if os.path.exists(prev_path):
        prev = np.load(prev_path)
        seeds.append(prev)

    target_n = 15
    target_k = 4
    adv = adversarial_search(n=target_n, k=target_k,
                             n_restarts=min(len(seeds), 6),
                             n_steps=120, perturb=0.4,
                             seeds=[s[:target_n] if len(s) >= target_n
                                    else s for s in seeds[:6]])
    print(f"      best IntGap found: {adv['best_gap']:.4f}  "
          f"(n={target_n}, k={target_k})")

    np.save(os.path.join(OUT_DIR, "adversarial_X.npy"), adv["best_X"])
    plot_adversarial(adv["best_X"], adv["best_gap"], k=target_k,
                     save_path=os.path.join(OUT_DIR, "adversarial.png"))
    # full solution dump for the adversarial best
    adv_full = compute_one_full(adv["best_X"], target_k)
    adv_full["kind"] = "adversarial"
    write_solution_text(adv_full,
                        os.path.join(OUT_DIR, "solution_adversarial.txt"))

    # ---- Phase 4: report
    print("\n[4/4] Writing report...")
    summary_dict = {
        "n_instances": len(records),
        "metric_summary": {
            key: dict(zip(("min","median","mean","max"),
                          [round(v, 4) for v in summary(records, key)]))
            for key in ["int_gap", "approx", "vs_lp", "dual_slack"]
        },
        "adversarial_best_gap": adv["best_gap"],
    }
    with open(os.path.join(OUT_DIR, "summary.json"), "w") as f:
        json.dump(summary_dict, f, indent=2)

    # human-readable text report
    txt = []
    txt.append("Empirical study of the MSR LP integrality gap")
    txt.append("=" * 50)
    txt.append("")
    txt.append(f"Random study: {len(records)} instances, "
               f"n in {{8,10,12}}, k in {{2,3}}, four instance types.")
    txt.append("")
    txt.append("Ratios (smaller is better, except dual_slack which is "
               "1 if algo dual = LP):")
    txt.append(f"  {'metric':<14}{'min':>9}{'median':>9}{'mean':>9}{'max':>9}")
    for key in ["int_gap", "approx", "vs_lp", "dual_slack"]:
        mn, md, mn_, mx = summary(records, key)
        txt.append(f"  {key:<14}{mn:>9.3f}{md:>9.3f}{mn_:>9.3f}{mx:>9.3f}")
    txt.append("")
    txt.append(f"Adversarial search: best IntGap = {adv['best_gap']:.4f}")
    txt.append(f"  (theoretical worst case from algorithm: 3+eps = 3.1)")
    txt.append("")
    txt.append("Take-aways:")
    txt.append(" * If max int_gap << 3+eps, the LP is empirically much")
    txt.append("   tighter than the algorithm's worst-case bound.")
    txt.append(" * If max approx > median int_gap, the rounding (not")
    txt.append("   the LP) is the bottleneck on hard instances.")
    txt.append(" * dual_slack = 1 means the algorithm's primal-dual phase")
    txt.append("   actually finds an LP-optimal dual on these inputs.")
    with open(os.path.join(OUT_DIR, "report.txt"), "w") as f:
        f.write("\n".join(txt))

    print("\n" + "\n".join(txt))
    print(f"\nResults saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
