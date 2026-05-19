"""
adversarial_vs_lp_merger.py
===========================

Stress-test the LP-merger algorithm with the adversarial search we
used in the integrality-gap study. The question:

  Can we find instances where ALG_lp_merger / OPT_IP > 1.05?

If yes, we have a new family of hard inputs that breaks LP-merger.
If no (within reasonable search), LP-merger is empirically optimal
on the class of geometric MSR instances we considered.

We use random-restart local search seeded from:
  - random uniform instances
  - the k_plus_one_clumps generator (which broke the basic algorithm)
  - the previously-found IntGap-maximising adversarial instance

The search maximises  ALG_lp_merger / OPT_IP.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msr_algorithm import msr_algorithm
from lp_solver import solve_msr_lp
from ip_solver import solve_msr_ip
from lp_guided.algorithm_lp_guided import msr_algorithm_lp_guided
from large_scale_study.instances import GENERATORS


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def evaluate(X, k):
    """Return (ratio_lp_merger_over_OPT_IP, OPT_LP, OPT_IP, ALG_lp_merger)."""
    opt_lp, _, _ = solve_msr_lp(X, k)
    opt_ip, _, _, _ = solve_msr_ip(X, k)
    lp_merger = msr_algorithm_lp_guided(X, k, eps=1.0, top_n=40,
                                        include_mergers=True)
    ratio = lp_merger["sum_radii"] / max(opt_ip, 1e-12)
    return ratio, opt_lp, opt_ip, lp_merger["sum_radii"]


def adversarial_search_against_lp_merger(n: int = 10, k: int = 3,
                                         n_restarts: int = 6,
                                         n_steps: int = 80,
                                         perturb: float = 0.4,
                                         seeds: list[np.ndarray] | None = None,
                                         verbose: bool = True):
    """
    Maximise ALG_lp_merger / OPT_IP via random-restart local search.
    """
    rng = np.random.default_rng(7)
    out = []
    best_X, best_ratio = None, 1.0

    starts = []
    if seeds is not None:
        starts.extend([s.copy() for s in seeds])
    while len(starts) < n_restarts:
        starts.append(rng.uniform(0, 5, (n, 2)))

    for restart in range(n_restarts):
        X = starts[restart].copy()
        if len(X) != n:
            X = X[:n] if len(X) >= n else np.vstack([X, rng.uniform(0, 5,
                                                    (n - len(X), 2))])

        try:
            ratio, *_ = evaluate(X, k)
        except Exception:
            ratio = 1.0
        if verbose:
            print(f"  restart {restart+1}/{n_restarts}  start ratio={ratio:.3f}")

        accepts = 0
        for step in range(n_steps):
            j = rng.integers(n)
            d = rng.integers(2)
            old = X[j, d]
            sigma = perturb * (1.0 - 0.5 * step / n_steps)
            X[j, d] = old + rng.normal(scale=sigma)
            try:
                new_ratio, *_ = evaluate(X, k)
            except Exception:
                new_ratio = 1.0
            if new_ratio > ratio + 1e-6:
                ratio = new_ratio
                accepts += 1
            else:
                X[j, d] = old

        if ratio > best_ratio:
            best_ratio = ratio
            best_X = X.copy()

        if verbose:
            print(f"    end ratio={ratio:.3f}  ({accepts} improving moves)")

        out.append(dict(restart=restart, end_ratio=ratio,
                        X=X.tolist()))

    return dict(best_X=best_X, best_ratio=best_ratio, restarts=out)


def plot_adversarial_against_lp_merger(X, k, ratio, save_path):
    """Three-panel: LP, IP, LP-merger output on the adversarial instance."""
    from msr_algorithm import build_pair_set
    pairs = build_pair_set(X)
    opt_lp, x_lp, _   = solve_msr_lp(X, k, pairs=pairs)
    opt_ip, _, _, ip_clusters = solve_msr_ip(X, k, pairs=pairs)
    res_merger = msr_algorithm_lp_guided(X, k, eps=1.0, top_n=40,
                                         include_mergers=True)

    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    pad = 0.5
    xlim = (X[:, 0].min() - pad, X[:, 0].max() + pad)
    ylim = (X[:, 1].min() - pad, X[:, 1].max() + pad)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.grid(True, alpha=0.3)

    # LP
    ax = axes[0]
    for t in range(len(pairs)):
        if x_lp[t] > 0.05:
            p = pairs[t]
            circ = mpatches.Circle(X[p.i], max(p.r, 0.04),
                                   facecolor="#1f77b4",
                                   alpha=min(0.18, 0.05+0.2*x_lp[t]),
                                   edgecolor="#1f77b4",
                                   linewidth=0.4 + 1.2*x_lp[t],
                                   linestyle="--")
            ax.add_patch(circ)
    ax.scatter(X[:,0], X[:,1], c="black", s=22, zorder=3)
    ax.set_title(f"LP   OPT$_{{LP}}$={opt_lp:.3f}", fontsize=10)

    # IP
    ax = axes[1]
    member_color = ["black"] * len(X)
    for c_idx, cl in enumerate(ip_clusters):
        col = cols[c_idx % len(cols)]
        for j in cl["members"]: member_color[j] = col
        circ = mpatches.Circle(X[cl["center_idx"]], max(cl["radius"], 0.05),
                               facecolor=col, alpha=0.16,
                               edgecolor=col, linewidth=2.0)
        ax.add_patch(circ)
        ax.scatter(*X[cl["center_idx"]], marker="*", s=160, c=col,
                   edgecolor="black", linewidth=0.6, zorder=4)
    ax.scatter(X[:,0], X[:,1], c=member_color, s=24,
               edgecolor="black", linewidth=0.4, zorder=3)
    ax.set_title(f"IP   OPT$_{{IP}}$={opt_ip:.3f}", fontsize=10)

    # LP-merger
    ax = axes[2]
    member_color = ["black"] * len(X)
    for c_idx, cl in enumerate(res_merger["clusters"]):
        col = cols[c_idx % len(cols)]
        for j in cl["members"]: member_color[j] = col
        circ = mpatches.Circle(cl["center_xy"], max(cl["radius"], 0.05),
                               facecolor=col, alpha=0.16,
                               edgecolor=col, linewidth=2.0)
        ax.add_patch(circ)
        ax.scatter(*cl["center_xy"], marker="*", s=160, c=col,
                   edgecolor="black", linewidth=0.6, zorder=4)
    ax.scatter(X[:,0], X[:,1], c=member_color, s=24,
               edgecolor="black", linewidth=0.4, zorder=3)
    ax.set_title(f"LP-merger  ALG = {res_merger['sum_radii']:.3f}  "
                 f"ratio={ratio:.3f}",
                 fontsize=10)

    fig.suptitle(f"Adversarial search against LP-merger (n={len(X)}, k={k})  "
                 f"best ratio = {ratio:.4f}",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def main():
    print("=" * 78)
    print("Adversarial search against LP-merger")
    print("=" * 78)

    # build seed configurations
    rng = np.random.default_rng(7)
    seeds = []
    for s in range(3):
        seeds.append(GENERATORS["k_plus_one_clumps"](10, 3, seed=s))
    for s in range(3):
        seeds.append(rng.uniform(0, 5, (10, 2)))

    t0 = time.time()
    print("\n[1/2] Local search at n=10, k=3...")
    out_10 = adversarial_search_against_lp_merger(
        n=10, k=3, n_restarts=6, n_steps=60, perturb=0.4, seeds=seeds,
        verbose=True)
    print(f"  best ratio at n=10: {out_10['best_ratio']:.4f}")

    print("\n[2/2] Local search at n=12, k=3...")
    seeds_12 = [GENERATORS["k_plus_one_clumps"](12, 3, seed=s) for s in range(3)]
    seeds_12 += [rng.uniform(0, 5, (12, 2)) for _ in range(3)]
    out_12 = adversarial_search_against_lp_merger(
        n=12, k=3, n_restarts=6, n_steps=50, perturb=0.4, seeds=seeds_12,
        verbose=True)
    print(f"  best ratio at n=12: {out_12['best_ratio']:.4f}")

    elapsed = time.time() - t0
    print(f"\n  total time: {elapsed:.1f}s")

    # save best instances and figures
    if out_10["best_X"] is not None:
        np.save(os.path.join(RESULTS, "adv_lp_merger_n10.npy"), out_10["best_X"])
        plot_adversarial_against_lp_merger(
            out_10["best_X"], 3, out_10["best_ratio"],
            os.path.join(RESULTS, "adv_lp_merger_n10.png"))
    if out_12["best_X"] is not None:
        np.save(os.path.join(RESULTS, "adv_lp_merger_n12.npy"), out_12["best_X"])
        plot_adversarial_against_lp_merger(
            out_12["best_X"], 3, out_12["best_ratio"],
            os.path.join(RESULTS, "adv_lp_merger_n12.png"))

    summary = {
        "n=10,k=3": dict(best_ratio=out_10["best_ratio"]),
        "n=12,k=3": dict(best_ratio=out_12["best_ratio"]),
        "elapsed": elapsed,
    }
    with open(os.path.join(RESULTS, "adv_lp_merger_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print()
    print("=" * 78)
    print("SUMMARY")
    print("=" * 78)
    print(f"  n=10, k=3: best ALG_lp_merger / OPT_IP = {out_10['best_ratio']:.4f}")
    print(f"  n=12, k=3: best ALG_lp_merger / OPT_IP = {out_12['best_ratio']:.4f}")
    print()
    if max(out_10["best_ratio"], out_12["best_ratio"]) < 1.05:
        print("  Empirical claim: LP-merger appears to be within 5% of OPT_IP")
        print("  on every adversarially-perturbed instance found.")
    else:
        print(f"  Adversarial search found an instance where LP-merger")
        print(f"  overshoots OPT_IP by "
              f"{(max(out_10['best_ratio'], out_12['best_ratio'])-1)*100:.1f}%.")
    print()
    print(f"  Results saved to {RESULTS}")


if __name__ == "__main__":
    main()
