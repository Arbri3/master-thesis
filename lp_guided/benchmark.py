"""
Benchmark for the LP-guided algorithm across all instance families.
Compares: basic, full_radius (top-N by radius), full_LP_merger
(LP-weight ranking + merger candidates from LP clusters).
"""
from __future__ import annotations
import os, sys, json, csv, time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from msr_algorithm import msr_algorithm
from lp_solver import solve_msr_lp
from ip_solver import solve_msr_ip

from large_scale_study.algorithm_full import msr_algorithm_full
from large_scale_study.instances import GENERATORS
from lp_guided.algorithm_lp_guided import msr_algorithm_lp_guided


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def benchmark_one(X, k, kind, seed, full_top_n=30):
    n = len(X)
    t0 = time.time(); opt_lp, _, _ = solve_msr_lp(X, k); t_lp = time.time()-t0
    t0 = time.time(); opt_ip, _, _, _ = solve_msr_ip(X, k); t_ip = time.time()-t0
    t0 = time.time(); basic = msr_algorithm(X, k, eps=0.1); t_b = time.time()-t0
    t0 = time.time()
    rad_full = msr_algorithm_full(X, k, eps=1.0, top_n=full_top_n)
    t_r = time.time()-t0
    t0 = time.time()
    lp_guide = msr_algorithm_lp_guided(X, k, eps=1.0, top_n=full_top_n,
                                       include_mergers=True)
    t_g = time.time()-t0

    return {
        "kind": kind, "n": n, "k": k, "seed": seed,
        "opt_lp": opt_lp, "opt_ip": opt_ip,
        "alg_basic":      basic["sum_radii"],
        "alg_full_rad":   rad_full["sum_radii"],
        "alg_lp_guide":   lp_guide["sum_radii"],
        "t_lp": t_lp, "t_ip": t_ip,
        "t_basic": t_b, "t_full_rad": t_r, "t_lp_guide": t_g,
        "intgap":         opt_ip / max(opt_lp, 1e-12),
        "ratio_basic":    basic["sum_radii"] / max(opt_ip, 1e-12),
        "ratio_full_rad": rad_full["sum_radii"] / max(opt_ip, 1e-12),
        "ratio_lp_guide": lp_guide["sum_radii"] / max(opt_ip, 1e-12),
        "improvement_lp_over_basic":
            (basic["sum_radii"] - lp_guide["sum_radii"])
            / max(basic["sum_radii"], 1e-12),
        "improvement_lp_over_rad":
            (rad_full["sum_radii"] - lp_guide["sum_radii"])
            / max(rad_full["sum_radii"], 1e-12),
        "guess_size_lp": len(lp_guide["best_guess"]),
        "guess_size_rad": len(rad_full["best_guess"]),
    }


def main():
    print("=" * 78)
    print("LP-guided algorithm benchmark")
    print("=" * 78)

    sizes = [30, 50, 80]
    kinds = ["uniform", "gaussian_blobs", "k_plus_one_clumps", "regular_polygon"]

    rows = []
    grand_t0 = time.time()
    for n in sizes:
        if n <= 30:    k = 4
        elif n <= 50:  k = 5
        elif n <= 80:  k = 6
        else:          k = 8

        if n <= 30:    top_n = 50
        elif n <= 50:  top_n = 30
        elif n <= 80:  top_n = 25
        else:          top_n = 20

        for kind in kinds:
            seed = 100 * n + 10 * k + hash(kind) % 100
            X = GENERATORS[kind](n, k, seed=seed)
            print(f"\n  [{kind:<20}] n={n:>3}  k={k:>2}  ", end="", flush=True)
            t0 = time.time()
            rec = benchmark_one(X, k, kind, seed, full_top_n=top_n)
            rec["top_n"] = top_n
            rows.append(rec)
            print(f"basic={rec['alg_basic']:.3f}  "
                  f"rad={rec['alg_full_rad']:.3f}  "
                  f"LP_merg={rec['alg_lp_guide']:.3f}  "
                  f"OPT_IP={rec['opt_ip']:.3f}  "
                  f"ratio_LP={rec['ratio_lp_guide']:.3f}  "
                  f"({time.time()-t0:.1f}s)")

    elapsed = time.time() - grand_t0
    print(f"\n  total time: {elapsed:.1f}s, {len(rows)} instances")

    # --- save
    with open(os.path.join(RESULTS, "benchmark.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)
    with open(os.path.join(RESULTS, "benchmark.json"), "w") as f:
        json.dump(rows, f, indent=2, default=float)

    # --- summary
    print()
    print(f"  Median ratio_basic    = {np.median([r['ratio_basic']    for r in rows]):.4f}")
    print(f"  Median ratio_full_rad = {np.median([r['ratio_full_rad'] for r in rows]):.4f}")
    print(f"  Median ratio_lp_guide = {np.median([r['ratio_lp_guide'] for r in rows]):.4f}")
    print(f"  Max    ratio_basic    = {np.max([r['ratio_basic']    for r in rows]):.4f}")
    print(f"  Max    ratio_full_rad = {np.max([r['ratio_full_rad'] for r in rows]):.4f}")
    print(f"  Max    ratio_lp_guide = {np.max([r['ratio_lp_guide'] for r in rows]):.4f}")
    n_lp_beats = sum(1 for r in rows if r['alg_lp_guide'] < r['alg_basic'] - 1e-6)
    print(f"  LP-guided beats basic: {n_lp_beats}/{len(rows)}")

    plot_comparison(rows, os.path.join(RESULTS, "comparison.png"))
    plot_runtime(rows, os.path.join(RESULTS, "runtime.png"))
    plot_per_family(rows, os.path.join(RESULTS, "per_family.png"))
    write_tex_table(rows, os.path.join(RESULTS, "table.tex"))


def plot_comparison(rows, save_path):
    """Ratio to OPT_IP for the three algorithm variants, per (n, kind)."""
    kinds = sorted({r["kind"] for r in rows})
    ns = sorted({r["n"] for r in rows})
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    fig, ax = plt.subplots(figsize=(11, 5.5))

    x_pos = np.arange(len(ns))
    width = 0.18

    for i, kind in enumerate(kinds):
        ratios_basic    = []
        ratios_full_rad = []
        ratios_lp       = []
        for n in ns:
            sub = [r for r in rows if r["n"] == n and r["kind"] == kind]
            ratios_basic.append   (np.mean([r["ratio_basic"]    for r in sub]))
            ratios_full_rad.append(np.mean([r["ratio_full_rad"] for r in sub]))
            ratios_lp.append      (np.mean([r["ratio_lp_guide"] for r in sub]))

        offs = (i - 1.5) * width * 1.5
        ax.bar(x_pos + offs - width*0.45, ratios_basic, width*0.35,
               color=cols[i], alpha=0.4, label=f"{kind}" if i==0 else None)
        ax.bar(x_pos + offs,             ratios_full_rad, width*0.35,
               color=cols[i], alpha=0.7)
        ax.bar(x_pos + offs + width*0.45, ratios_lp, width*0.35,
               color=cols[i])
    ax.axhline(1.0, color="black", linestyle="--", linewidth=1,
               label="OPT_IP (target)")
    ax.set_xticks(x_pos); ax.set_xticklabels([f"n={n}" for n in ns])
    ax.set_ylabel(r"mean ALG / OPT$_{IP}$")
    ax.set_title("Three algorithm variants  "
                 "(transparent = basic, mid = full_radius, solid = LP-merger)")
    ax.grid(True, axis="y", alpha=0.3)
    # legend by colour
    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=cols[i], label=kinds[i])
                    for i in range(len(kinds))]
    legend_elems += [plt.Line2D([0],[0], color="black", linestyle="--",
                                label="OPT_IP")]
    ax.legend(handles=legend_elems, fontsize=9, loc="upper right")
    fig.tight_layout(); fig.savefig(save_path, dpi=140); plt.close(fig)


def plot_runtime(rows, save_path):
    fig, ax = plt.subplots(figsize=(9, 5))
    ns = sorted({r["n"] for r in rows})
    for solver, key in [("LP", "t_lp"), ("IP (MILP)", "t_ip"),
                         ("basic", "t_basic"),
                         ("full_radius", "t_full_rad"),
                         ("LP-merger", "t_lp_guide")]:
        ts = [np.median([r[key] for r in rows if r["n"] == n]) for n in ns]
        ax.plot(ns, ts, "-o", label=solver, linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("n"); ax.set_ylabel("median runtime (s)")
    ax.set_title("Runtime scaling")
    ax.grid(True, which="both", alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(save_path, dpi=140); plt.close(fig)


def plot_per_family(rows, save_path):
    """Bar chart of approximation ratio per family / per algorithm."""
    kinds = sorted({r["kind"] for r in rows})
    fig, axes = plt.subplots(1, len(kinds), figsize=(15, 4), sharey=True)
    ns = sorted({r["n"] for r in rows})

    for ax, kind in zip(axes, kinds):
        rb, rr, rg = [], [], []
        for n in ns:
            sub = [r for r in rows if r["kind"] == kind and r["n"] == n]
            rb.append(np.mean([r["ratio_basic"]    for r in sub]))
            rr.append(np.mean([r["ratio_full_rad"] for r in sub]))
            rg.append(np.mean([r["ratio_lp_guide"] for r in sub]))
        x = np.arange(len(ns))
        ax.bar(x - 0.27, rb, 0.25, label="basic", color="#1f77b4", alpha=0.7)
        ax.bar(x,        rr, 0.25, label="full_radius", color="#ff7f0e", alpha=0.85)
        ax.bar(x + 0.27, rg, 0.25, label="LP-merger", color="#d62728")
        ax.axhline(1.0, color="black", linestyle="--", linewidth=0.7)
        ax.set_xticks(x); ax.set_xticklabels([f"n={n}" for n in ns],
                                              fontsize=8, rotation=20)
        ax.set_title(kind.replace("_", " "), fontsize=10)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel(r"ALG / OPT$_{IP}$")
    axes[-1].legend(fontsize=9, loc="upper right")
    fig.suptitle("Approximation ratio by family, three algorithm variants",
                 fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(save_path, dpi=140); plt.close(fig)


def write_tex_table(rows, save_path):
    lines = []
    lines.append(r"\begin{tabular}{llrrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"kind & $n$ & $k$ & OPT$_{LP}$ & OPT$_{IP}$ & basic & "
                 r"full$_r$ & LP-merg & b/IP & LP/IP \\")
    lines.append(r"\midrule")
    for r in rows:
        kind_tex = r["kind"].replace("_", r"\_")
        lines.append(
            f"\\texttt{{{kind_tex}}} & {r['n']} & {r['k']} & "
            f"{r['opt_lp']:.3f} & {r['opt_ip']:.3f} & "
            f"{r['alg_basic']:.3f} & {r['alg_full_rad']:.3f} & "
            f"\\textbf{{{r['alg_lp_guide']:.3f}}} & "
            f"{r['ratio_basic']:.3f} & "
            f"\\textbf{{{r['ratio_lp_guide']:.3f}}} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    with open(save_path, "w") as f: f.write("\n".join(lines))


if __name__ == "__main__":
    main()
