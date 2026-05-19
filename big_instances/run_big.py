"""
run_big.py -- big-instance benchmark for MSR.

Two regimes:

  Tractable LP/MILP (n in {100, 200, 300})
      Run LP exactly, MILP with time limit, and the heuristic. Get
      a usable IntGap upper bound and a realised approximation
      ratio for the heuristic against OPT_IP.

  Heuristic-only (n in {500, 1000})
      Memory and time make the full LP/MILP impractical. We compare
      two heuristics (k-means and greedy-facility), report wall time,
      and discuss the scaling.

The basic primal-dual is omitted everywhere: in pure Python it
already takes minutes at n=200 and would take hours at n=500. The
heuristic is the practical algorithmic baseline.
"""
from __future__ import annotations
import os, sys, json, csv, time
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from lp_solver import solve_msr_lp
from ip_solver import solve_msr_ip
from msr_algorithm import build_pair_set

from big_instances.fast_heuristic import kmeans_msr, greedy_facility, lp_guided_msr


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


# ---------------------------------------------------------------------------
# Instance generators
# ---------------------------------------------------------------------------

def gen_uniform(n, k, seed=0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 20, (n, 2))


def gen_gaussian_blobs(n, k, seed=0):
    rng = np.random.default_rng(seed)
    n_blobs = max(3, k)
    centres = rng.uniform(0, 30, (n_blobs, 2))
    sizes = rng.integers(low=max(1, n // (2*n_blobs)),
                         high=max(2, 2*n // n_blobs), size=n_blobs)
    sizes = (sizes * n / sizes.sum()).astype(int)
    sizes[-1] += n - sizes.sum()
    out = []
    for c, s in zip(centres, sizes):
        scale = rng.uniform(0.3, 1.5)
        if s > 0:
            out.append(c + rng.normal(scale=scale, size=(s, 2)))
    return np.vstack(out)[:n]


def gen_k_plus_one_clumps(n, k, seed=0):
    rng = np.random.default_rng(seed)
    n_clumps = k + 1
    th = np.linspace(0, 2*np.pi, n_clumps, endpoint=False)
    centres = 10.0 * np.column_stack([np.cos(th), np.sin(th)])
    per = n // n_clumps
    out = []
    for c in centres:
        out.append(c + rng.normal(scale=0.15, size=(per, 2)))
    extras = n - n_clumps * per
    for _ in range(extras):
        c = centres[rng.integers(n_clumps)]
        out.append(c + rng.normal(scale=0.15, size=(1, 2)))
    return np.vstack(out)[:n]


GENERATORS = {
    "uniform":           gen_uniform,
    "gaussian_blobs":    gen_gaussian_blobs,
    "k_plus_one_clumps": gen_k_plus_one_clumps,
}


# ---------------------------------------------------------------------------
# Per-instance benchmark
# ---------------------------------------------------------------------------

def benchmark_one(X, k, kind, seed,
                  do_lp: bool = True,
                  do_ip: bool = True,
                  ip_time_limit: float = 30.0):
    n = len(X)
    rec = {"kind": kind, "n": n, "k": k, "seed": seed}
    pairs = None

    if do_lp or do_ip:
        try:
            t = time.time(); pairs = build_pair_set(X)
            t_pairs = time.time() - t
            rec["t_pairs"] = t_pairs
            rec["abs_pairs"] = len(pairs)
        except MemoryError:
            do_lp = False; do_ip = False
            rec["lp_status"] = "memory error in build_pair_set"

    if do_lp and pairs is not None:
        try:
            t = time.time(); opt_lp, x_lp, _ = solve_msr_lp(X, k, pairs=pairs)
            t_lp = time.time() - t
        except Exception as e:
            opt_lp, x_lp, t_lp = float("nan"), None, float("nan")
            rec["lp_error"] = str(e)
    else:
        opt_lp, x_lp, t_lp = float("nan"), None, float("nan")
    rec["opt_lp"] = opt_lp; rec["t_lp"] = t_lp

    if do_ip and pairs is not None:
        try:
            t = time.time()
            opt_ip, _, _, _ = solve_msr_ip(X, k, pairs=pairs,
                                           time_limit=ip_time_limit)
            t_ip = time.time() - t; ip_ok = True
        except Exception as e:
            opt_ip, t_ip, ip_ok = float("nan"), float("nan"), False
            rec["ip_error"] = str(e)
    else:
        opt_ip, t_ip, ip_ok = float("nan"), float("nan"), False
    rec["opt_ip"] = opt_ip; rec["t_ip"] = t_ip; rec["ip_ok"] = ip_ok

    # heuristics
    t = time.time()
    cost_km, _ = kmeans_msr(X, k,
                            n_restarts=max(3, 200 // max(1, n // 100)),
                            n_iters=30)
    t_km = time.time() - t
    rec["heur_kmeans"] = cost_km; rec["t_kmeans"] = t_km

    # greedy facility is O(n^3 k) -- cap at small n
    if n <= 150:
        t = time.time()
        cost_gf, _ = greedy_facility(X, k)
        t_gf = time.time() - t
    else:
        cost_gf, t_gf = float("nan"), float("nan")
    rec["heur_greedy"] = cost_gf; rec["t_greedy"] = t_gf

    # LP-guided heuristic -- reuse the already-solved LP where available.
    if do_lp and pairs is not None and not np.isnan(opt_lp) and n <= 300:
        try:
            t = time.time()
            cost_lpg, _ = lp_guided_msr(
                X, k,
                eps=1.0,
                top_n=40,
                primal_dual_cutoff=60,
                max_pool_size=1500,
                pairs_B=pairs,
                x_lp=x_lp,
                opt_lp=opt_lp,
            )
            t_lpg = time.time() - t
        except Exception as e:
            cost_lpg, t_lpg = float("nan"), float("nan")
            rec["lpg_error"] = str(e)
    else:
        cost_lpg, t_lpg = float("nan"), float("nan")
    rec["heur_lp_guided"] = cost_lpg; rec["t_lp_guided"] = t_lpg

    # ratios
    if (do_lp or do_ip) and not np.isnan(rec["opt_lp"]):
        rec["intgap_ub"] = rec["opt_ip"] / max(rec["opt_lp"], 1e-12)
        rec["km_over_lp"] = cost_km / max(rec["opt_lp"], 1e-12)
        rec["km_over_ip"] = cost_km / max(rec["opt_ip"], 1e-12)
        rec["lpg_over_lp"] = cost_lpg / max(rec["opt_lp"], 1e-12)
        rec["lpg_over_ip"] = cost_lpg / max(rec["opt_ip"], 1e-12)
    else:
        rec["intgap_ub"] = float("nan")
        rec["km_over_lp"] = float("nan")
        rec["km_over_ip"] = float("nan")
        rec["lpg_over_lp"] = float("nan")
        rec["lpg_over_ip"] = float("nan")
    return rec


def main():
    print("=" * 78)
    print("Big-instance MSR benchmark")
    print("=" * 78)

    # Configs: (n, k, do_lp, do_ip, ip_time_limit).
    # MILP gets slow/unbounded at n>=200, so we keep it only at n=100.
    # LP is still affordable to n=300.
    configs = [
        (100,  5,   True, True,   20),
        (200, 10,   True, False,   0),
        (300, 15,   True, False,   0),
        (500, 25,   False, False,  0),
        (1000, 50,  False, False,  0),
    ]
    kinds = ["k_plus_one_clumps", "gaussian_blobs", "uniform"]

    rows = []
    grand_t0 = time.time()

    for n, k, do_lp, do_ip, ip_tl in configs:
        for kind in kinds:
            seed = 17 * n + 3 * k + (hash(kind) & 0xff)
            print(f"\n[{kind:<20}] n={n:>4}, k={k:>2}  "
                  f"({'LP/IP' if do_lp or do_ip else 'heuristic-only'})  ",
                  end="", flush=True)
            t0 = time.time()
            try:
                X = GENERATORS[kind](n, k, seed=seed)
            except Exception as e:
                print(f"  generator failed: {e}")
                continue
            try:
                rec = benchmark_one(X, k, kind, seed,
                                    do_lp=do_lp,
                                    do_ip=do_ip,
                                    ip_time_limit=ip_tl)
            except Exception as e:
                print(f"  benchmark failed: {e}")
                continue
            rec["wall"] = time.time() - t0
            rows.append(rec)

            if (do_lp or do_ip) and not np.isnan(rec["opt_lp"]):
                print(f"\n   LP   = {rec['opt_lp']:.3f}  ({rec['t_lp']:.1f}s)")
                print(f"   MILP = {rec['opt_ip']:.3f}  ({rec['t_ip']:.1f}s)"
                      f"  IntGap*={rec['intgap_ub']:.3f}")
                print(f"   kmeans = {rec['heur_kmeans']:.3f}  ({rec['t_kmeans']:.1f}s)"
                      f"  km/LP={rec['km_over_lp']:.3f}  "
                      f"km/IP={rec['km_over_ip']:.3f}")
                if not np.isnan(rec.get('heur_lp_guided', float('nan'))):
                    print(f"   LP-guided = {rec['heur_lp_guided']:.3f}  ({rec['t_lp_guided']:.1f}s)"
                          f"  lpg/LP={rec['lpg_over_lp']:.3f}  "
                          f"lpg/IP={rec['lpg_over_ip']:.3f}")
            else:
                print(f"\n   kmeans = {rec['heur_kmeans']:.3f}  "
                      f"({rec['t_kmeans']:.1f}s)")

    elapsed = time.time() - grand_t0
    print(f"\nTotal wallclock: {elapsed:.1f}s, {len(rows)} instances")

    # save
    with open(os.path.join(RESULTS, "benchmark.csv"), "w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows: w.writerow(r)
    with open(os.path.join(RESULTS, "benchmark.json"), "w") as f:
        json.dump(rows, f, indent=2, default=float)

    # plots & table
    plot_overview(rows, os.path.join(RESULTS, "overview.png"))
    plot_runtime(rows, os.path.join(RESULTS, "runtime.png"))
    plot_ratios(rows, os.path.join(RESULTS, "ratios.png"))
    write_tex_table(rows, os.path.join(RESULTS, "table.tex"))


# ---------------------------------------------------------------------------
# Plotting & tables
# ---------------------------------------------------------------------------

def plot_overview(rows, save_path):
    kinds = sorted({r["kind"] for r in rows})
    fig, axes = plt.subplots(1, len(kinds), figsize=(15, 4.5), sharey=False)
    cols = {"opt_lp": "#1f77b4", "opt_ip": "#d62728",
            "heur_kmeans": "#2ca02c"}
    for ax, kind in zip(axes, kinds):
        sub = sorted([r for r in rows if r["kind"] == kind],
                     key=lambda r: r["n"])
        xs = [r["n"] for r in sub]
        for key, label, m in [("opt_lp", r"OPT$_{LP}$", "^"),
                               ("opt_ip", r"MILP best", "s"),
                               ("heur_kmeans", "k-means", "o")]:
            ys = [r.get(key, float("nan")) for r in sub]
            ax.plot(xs, ys, "-"+m, color=cols[key], label=label, linewidth=2)
        ax.set_xlabel("n")
        ax.set_title(kind.replace("_", " "), fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("sum of radii")
    fig.suptitle("MSR cost across LP, MILP and k-means heuristic", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(save_path, dpi=140); plt.close(fig)


def plot_runtime(rows, save_path):
    fig, ax = plt.subplots(figsize=(8.5, 5))
    ns = sorted({r["n"] for r in rows})
    for solver, key, m in [("LP",       "t_lp",     "^"),
                             ("MILP",     "t_ip",     "s"),
                             ("k-means",  "t_kmeans", "o"),
                             ("greedy",   "t_greedy", "x")]:
        ts = []
        for n in ns:
            vals = [r.get(key, float("nan")) for r in rows if r["n"] == n]
            vals = [v for v in vals if isinstance(v, (int, float))
                    and not (isinstance(v, float) and np.isnan(v))]
            ts.append(np.median(vals) if vals else float("nan"))
        ax.plot(ns, ts, "-"+m, label=solver, linewidth=2)
    ax.set_yscale("log")
    ax.set_xlabel("n")
    ax.set_ylabel("median wallclock (s, log)")
    ax.set_title("Runtime scaling")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(save_path, dpi=140); plt.close(fig)


def plot_ratios(rows, save_path):
    fig, ax = plt.subplots(figsize=(9, 5))
    kinds = sorted({r["kind"] for r in rows})
    cols = ["#1f77b4", "#d62728", "#2ca02c"]
    for i, kind in enumerate(kinds):
        sub = sorted([r for r in rows if r["kind"] == kind],
                     key=lambda r: r["n"])
        xs = [r["n"] for r in sub]
        ys = [r.get("km_over_lp", float("nan")) for r in sub]
        ax.plot(xs, ys, "-o", color=cols[i],
                label=f"{kind} (heur/LP)")
        ys = [r.get("km_over_ip", float("nan")) for r in sub]
        ax.plot(xs, ys, "--s", color=cols[i], alpha=0.6,
                label=f"{kind} (heur/MILP)")
    ax.axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    ax.set_xlabel("n")
    ax.set_ylabel("ratio")
    ax.set_title("k-means heuristic ratio to LP and to MILP-best")
    ax.grid(True, alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(save_path, dpi=140); plt.close(fig)


def write_tex_table(rows, path):
    lines = []
    lines.append(r"\begin{tabular}{llrrrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"kind & $n$ & $k$ & OPT$_{LP}$ & MILP & k-means & "
                 r"LP-guided & IntGap$^*$ & km/LP & lpg/LP \\")
    lines.append(r"\midrule")
    for r in rows:
        kind_tex = r["kind"].replace("_", r"\_")
        def fmt(x, p=3):
            if isinstance(x, float) and np.isnan(x): return "---"
            return f"{x:.{p}f}"
        lp = fmt(r.get("opt_lp", float("nan")))
        ip = fmt(r.get("opt_ip", float("nan")))
        km = fmt(r["heur_kmeans"])
        lpg = fmt(r.get("heur_lp_guided", float("nan")))
        ig = fmt(r.get("intgap_ub", float("nan")))
        km_lp = fmt(r.get("km_over_lp", float("nan")))
        lpg_lp = fmt(r.get("lpg_over_lp", float("nan")))
        lines.append(f"\\texttt{{{kind_tex}}} & {r['n']} & {r['k']} & "
                     f"{lp} & {ip} & {km} & {lpg} & {ig} & {km_lp} & "
                     f"{lpg_lp} \\\\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    with open(path, "w") as f: f.write("\n".join(lines))


if __name__ == "__main__":
    main()
