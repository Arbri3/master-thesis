"""
Large-scale benchmark: ALG_basic, ALG_full, OPT_LP, OPT_IP on
n in {50, 100, 150, 200} across four instance families.

Outputs:
  results/benchmark_table.csv  -- per-instance metrics
  results/benchmark_table.tex  -- LaTeX-ready table
  results/scaling_plot.png     -- runtime / cost as functions of n
  results/ratio_plot.png       -- ratios as functions of n
  results/summary.json         -- machine-readable summary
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


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


# ---------------------------------------------------------------------------
# Per-instance benchmark
# ---------------------------------------------------------------------------

def benchmark_one(X, k, kind, seed,
                  full_eps=1.0, full_top_n=80,
                  ip_time_limit=120.0,
                  do_full=True, do_basic=True):
    """Return a dict of metrics for one instance."""
    n = len(X)

    # LP
    t0 = time.time()
    opt_lp, _, _ = solve_msr_lp(X, k)
    t_lp = time.time() - t0

    # IP
    t0 = time.time()
    try:
        opt_ip, _, _, _ = solve_msr_ip(X, k, time_limit=ip_time_limit)
        t_ip = time.time() - t0
        ip_ok = True
    except Exception as e:
        opt_ip, t_ip, ip_ok = float("nan"), time.time()-t0, False

    # Algorithm: basic
    if do_basic:
        t0 = time.time()
        basic = msr_algorithm(X, k, eps=0.1)
        t_basic = time.time() - t0
        alg_basic = basic["sum_radii"]
    else:
        t_basic, alg_basic = float("nan"), float("nan")

    # Algorithm: full with Lemma 1 preprocessing
    if do_full:
        t0 = time.time()
        # for small n we enumerate ALL pairs; for larger n we cap at top_n
        enumerate_all = (n <= 30)
        full = msr_algorithm_full(X, k, eps=full_eps,
                                  top_n=full_top_n,
                                  enumerate_all=enumerate_all)
        t_full = time.time() - t0
        alg_full = full["sum_radii"]
        guess_size = len(full["best_guess"])
        n_guesses = full["n_guesses"]
    else:
        t_full, alg_full, guess_size, n_guesses = (
            float("nan"), float("nan"), 0, 0)

    rec = {
        "kind":     kind, "n": n, "k": k, "seed": seed,
        "opt_lp":   opt_lp, "opt_ip": opt_ip,
        "alg_basic": alg_basic, "alg_full":  alg_full,
        "guess_size": guess_size, "n_guesses":  n_guesses,
        "t_lp":     t_lp, "t_ip": t_ip,
        "t_basic":  t_basic, "t_full": t_full,
        "ip_ok":    ip_ok,
        "intgap":   opt_ip / max(opt_lp, 1e-12) if ip_ok else float("nan"),
        "ratio_basic": alg_basic / max(opt_ip, 1e-12) if ip_ok and do_basic
                       else float("nan"),
        "ratio_full":  alg_full / max(opt_ip, 1e-12) if ip_ok and do_full
                       else float("nan"),
        "improvement": (alg_basic - alg_full) / max(alg_basic, 1e-12)
                        if do_basic and do_full else float("nan"),
    }
    return rec


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

def main():
    print("=" * 78)
    print("Large-scale benchmark: full (3+eps) algorithm vs basic / LP / IP")
    print("=" * 78)

    sizes = [30, 50, 80, 120]
    kinds = ["uniform", "gaussian_blobs", "k_plus_one_clumps", "regular_polygon"]
    rows = []

    grand_t0 = time.time()
    for n in sizes:
        # k scales with n
        if n <= 30:    k_list = [4]
        elif n <= 50:  k_list = [5]
        elif n <= 80:  k_list = [6]
        else:          k_list = [8]

        # cap top_n; full alg cost = top_n * (basic primal-dual on ~n points)
        # for n=30 we use enumerate_all instead so top_n is irrelevant.
        if n <= 30:    full_top_n = 60       # ignored (enumerate_all)
        elif n <= 50:  full_top_n = 200
        elif n <= 80:  full_top_n = 80
        else:          full_top_n = 40

        for k in k_list:
            for kind in kinds:
                # only one seed per (n, k, kind) to keep total time bounded
                seed = 100 * n + 10 * k + hash(kind) % 100
                X = GENERATORS[kind](n, k, seed=seed)

                print(f"\n  [{kind:<20}] n={n:>3}  k={k:>2}  ", end="", flush=True)
                t0 = time.time()
                rec = benchmark_one(X, k, kind, seed,
                                    full_eps=1.0, full_top_n=full_top_n)
                rec["full_top_n"] = full_top_n
                rows.append(rec)
                print(f"OPT_LP={rec['opt_lp']:.3f}  OPT_IP={rec['opt_ip']:.3f}  "
                      f"basic={rec['alg_basic']:.3f}  full={rec['alg_full']:.3f}  "
                      f"IntGap={rec['intgap']:.3f}  "
                      f"impr={rec['improvement']*100:+.1f}%  "
                      f"({time.time()-t0:.1f}s)")

    elapsed = time.time() - grand_t0

    # --- save CSV
    with open(os.path.join(RESULTS, "benchmark_table.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # --- save JSON
    with open(os.path.join(RESULTS, "summary.json"), "w") as f:
        json.dump(rows, f, indent=2, default=float)

    # --- LaTeX table
    write_tex_table(rows, os.path.join(RESULTS, "benchmark_table.tex"))

    # --- plots
    plot_scaling(rows, os.path.join(RESULTS, "scaling_plot.png"))
    plot_ratios (rows, os.path.join(RESULTS, "ratio_plot.png"))
    plot_improvement(rows, os.path.join(RESULTS, "improvement_plot.png"))

    print("\n" + "=" * 78)
    print(f"All benchmarks done in {elapsed:.1f}s.")
    print(f"  Total instances: {len(rows)}")
    print(f"  Median IntGap: {np.median([r['intgap'] for r in rows]):.3f}")
    print(f"  Max    IntGap: {np.max([r['intgap'] for r in rows]):.3f}")
    print(f"  Median ratio_basic: {np.median([r['ratio_basic'] for r in rows]):.3f}")
    print(f"  Median ratio_full:  {np.median([r['ratio_full'] for r in rows]):.3f}")
    print(f"  Instances where full < basic: "
          f"{sum(1 for r in rows if r['alg_full'] < r['alg_basic'] - 1e-9)}/{len(rows)}")
    print(f"\nResults saved to {RESULTS}")


# ---------------------------------------------------------------------------
# Plotting and table writers
# ---------------------------------------------------------------------------

def write_tex_table(rows, path):
    lines = []
    lines.append(r"\begin{tabular}{llrrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"kind & $n$ & $k$ & OPT$_{LP}$ & OPT$_{IP}$ & "
                 r"ALG$_b$ & ALG$_f$ & IntGap & ALG$_b$/IP & ALG$_f$/IP \\")
    lines.append(r"\midrule")
    for r in rows:
        kind_tex = r["kind"].replace("_", r"\_")
        lines.append(
            f"\\texttt{{{kind_tex}}} & {r['n']} & {r['k']} & "
            f"{r['opt_lp']:.3f} & {r['opt_ip']:.3f} & "
            f"{r['alg_basic']:.3f} & {r['alg_full']:.3f} & "
            f"{r['intgap']:.3f} & {r['ratio_basic']:.3f} & "
            f"{r['ratio_full']:.3f} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def plot_scaling(rows, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    ns = sorted({r["n"] for r in rows})
    kinds = sorted({r["kind"] for r in rows})
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]

    # Left: runtime
    ax = axes[0]
    for solver, key in [("LP", "t_lp"), ("IP (MILP)", "t_ip"),
                         ("ALG basic", "t_basic"), ("ALG full", "t_full")]:
        ts = []
        for n in ns:
            sub = [r for r in rows if r["n"] == n]
            ts.append(np.median([r[key] for r in sub]))
        ax.plot(ns, ts, "-o", label=solver, linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("median runtime (s)")
    ax.set_title("Runtime scaling")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()

    # Right: cost vs n
    ax = axes[1]
    ns_arr = np.array(ns)
    for kind, col in zip(kinds, cols):
        sub_by_n = []
        for n in ns:
            s = [r for r in rows if r["n"] == n and r["kind"] == kind]
            if s:
                sub_by_n.append(np.median([r["intgap"] for r in s]))
            else:
                sub_by_n.append(np.nan)
        ax.plot(ns_arr, sub_by_n, "-o", label=kind, color=col)
    ax.set_xlabel("n")
    ax.set_ylabel("median IntGap")
    ax.set_title("Integrality gap vs n by family")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_ratios(rows, save_path):
    fig, ax = plt.subplots(figsize=(9, 5.5))

    kinds = sorted({r["kind"] for r in rows})
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    ns = sorted({r["n"] for r in rows})
    width = 0.35

    for i, kind in enumerate(kinds):
        sub = [r for r in rows if r["kind"] == kind]
        sub.sort(key=lambda r: (r["n"], r["k"]))
        ratios_basic = [r["ratio_basic"] for r in sub]
        ratios_full  = [r["ratio_full"]  for r in sub]
        # one bar per (n, k) pair
        # simpler: just scatter
        xs = [r["n"] + np.random.uniform(-3, 3) for r in sub]
        ax.scatter(xs, ratios_basic, marker="o", s=50,
                   color=cols[i], edgecolor="white", alpha=0.65,
                   label=f"{kind} basic" if i == 0 else None)
        ax.scatter(xs, ratios_full, marker="^", s=50,
                   color=cols[i], edgecolor="black", alpha=0.95,
                   label=f"{kind} full" if i == 0 else None)
    ax.axhline(1.0, color="grey", linestyle="--", linewidth=1.0,
               label="OPT_IP")
    ax.axhline(3.1, color="black", linestyle=":", linewidth=1.0,
               label=r"$3+\varepsilon$")
    ax.set_xlabel("n")
    ax.set_ylabel(r"ALG / OPT$_{IP}$")
    ax.set_title(r"Approximation ratio per instance "
                 r"(circles=basic, triangles=full)")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


def plot_improvement(rows, save_path):
    """Show where Lemma 1 actually helps."""
    fig, ax = plt.subplots(figsize=(9, 5))
    kinds = sorted({r["kind"] for r in rows})
    ns_all = sorted({r["n"] for r in rows})
    width = 0.18
    cols = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]
    x = np.arange(len(ns_all))
    for i, kind in enumerate(kinds):
        # average improvement (%) per n
        means = []
        for n in ns_all:
            sub = [r for r in rows if r["n"] == n and r["kind"] == kind]
            means.append(100 * np.mean([r["improvement"] for r in sub])
                         if sub else 0.0)
        ax.bar(x + (i - 1.5) * width, means, width=width,
               color=cols[i], label=kind, edgecolor="white")
    ax.set_xticks(x); ax.set_xticklabels([str(n) for n in ns_all])
    ax.set_xlabel("n")
    ax.set_ylabel("(ALG_basic - ALG_full) / ALG_basic   (%)")
    ax.set_title("Empirical improvement from Lemma 1 preprocessing")
    ax.axhline(0, color="black", linewidth=0.5)
    ax.grid(True, axis="y", alpha=0.3); ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    main()
