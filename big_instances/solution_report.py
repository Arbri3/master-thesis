"""
Generate detailed solution output for the big-instance benchmark PDF.

The summary benchmark stores objective values only.  This script
reconstructs each instance from the saved seed and writes:

  * solution_details.json -- machine-readable solver supports/clusters,
  * solution_details.tex  -- compact TeX appendix for table_document.pdf.

For LP/MILP solutions we list the nonzero support of the x variables;
all omitted variables have value zero up to the tolerance below.
"""
from __future__ import annotations

import csv
import json
import math
import os
from typing import Any, Dict, Iterable, List

import numpy as np

from lp_solver import solve_msr_lp
from ip_solver import solve_msr_ip
from msr_algorithm import build_pair_set, Pair
from big_instances.fast_heuristic import kmeans_msr
from big_instances.run_big import GENERATORS, RESULTS
from lp_guided.algorithm_lp_guided import msr_algorithm_lp_guided


SUPPORT_TOL = 1e-7


def _is_number(x: Any) -> bool:
    try:
        y = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(y)


def _fmt(x: float, digits: int = 4) -> str:
    return f"{float(x):.{digits}f}"


def _tex_escape(s: Any) -> str:
    out = str(s)
    repl = {
        "\\": r"\textbackslash{}",
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
        "#": r"\#",
        "{": r"\{",
        "}": r"\}",
    }
    for a, b in repl.items():
        out = out.replace(a, b)
    return out


def _short_indices(indices: Iterable[int], max_items: int = 12) -> str:
    vals = sorted(int(i) for i in indices)
    if len(vals) <= max_items:
        return ", ".join(str(v) for v in vals)
    head = ", ".join(str(v) for v in vals[:max_items])
    return f"{head}, ... ({len(vals)} total)"


def _pair_support_rows(
    pairs: List[Pair],
    x: np.ndarray,
    tol: float = SUPPORT_TOL,
) -> List[Dict[str, Any]]:
    rows = []
    for t, val in enumerate(x):
        if float(val) <= tol:
            continue
        p = pairs[t]
        rows.append({
            "var": int(t),
            "x": float(val),
            "center": int(p.i),
            "radius": float(p.r),
            "covered_count": len(p.covered),
            "covered": sorted(int(j) for j in p.covered),
        })
    rows.sort(key=lambda r: (-r["x"], -r["radius"], r["center"], r["var"]))
    return rows


def _cluster_rows(clusters: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows = []
    for idx, c in enumerate(clusters):
        members = sorted(int(j) for j in c.get("members", []))
        rows.append({
            "var": int(idx),
            "x": 1.0,
            "center": int(c["center_idx"]),
            "radius": float(c["radius"]),
            "covered_count": len(members),
            "covered": members,
        })
    rows.sort(key=lambda r: (-r["radius"], r["center"], r["var"]))
    return rows


def _load_benchmark_rows() -> List[Dict[str, Any]]:
    csv_path = os.path.join(RESULTS, "benchmark.csv")
    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    out = []
    for r in rows:
        rec = dict(r)
        rec["n"] = int(rec["n"])
        rec["k"] = int(rec["k"])
        rec["seed"] = int(rec["seed"])
        out.append(rec)
    return out


def build_solution_details() -> List[Dict[str, Any]]:
    details: List[Dict[str, Any]] = []
    for row in _load_benchmark_rows():
        kind = row["kind"]
        n = int(row["n"])
        k = int(row["k"])
        seed = int(row["seed"])
        X = GENERATORS[kind](n, k, seed=seed)

        rec: Dict[str, Any] = {
            "kind": kind,
            "n": n,
            "k": k,
            "seed": seed,
            "solutions": {},
        }

        pairs = None
        opt_lp = None
        x_lp = None
        if _is_number(row.get("opt_lp")):
            pairs = build_pair_set(X)
            opt_lp, x_lp, _ = solve_msr_lp(X, k, pairs=pairs)
            rec["solutions"]["lp"] = {
                "objective": float(opt_lp),
                "support_tol": SUPPORT_TOL,
                "omitted_variables": "all x <= support_tol",
                "support": _pair_support_rows(pairs, x_lp),
            }

        if _is_number(row.get("opt_ip")) and pairs is not None:
            opt_ip, _, x_ip, _ = solve_msr_ip(X, k, pairs=pairs, time_limit=20.0)
            rec["solutions"]["milp"] = {
                "objective": float(opt_ip),
                "support_tol": SUPPORT_TOL,
                "omitted_variables": "all x <= support_tol",
                "support": _pair_support_rows(pairs, x_ip),
            }

        cost_km, clusters_km = kmeans_msr(
            X, k,
            n_restarts=max(3, 200 // max(1, n // 100)),
            n_iters=30,
        )
        rec["solutions"]["kmeans"] = {
            "objective": float(cost_km),
            "support": _cluster_rows(clusters_km),
        }

        if pairs is not None and x_lp is not None and n <= 300:
            res = msr_algorithm_lp_guided(
                X, k,
                eps=1.0,
                top_n=40,
                completion="auto",
                primal_dual_cutoff=60,
                max_pool_size=1500,
                pairs_B=pairs,
                x_lp=x_lp,
                opt_lp=float(opt_lp),
            )
            rec["solutions"]["lp_guided"] = {
                "objective": float(res["sum_radii"]),
                "candidate_pool_size": int(res.get("candidate_pool_size", 0)),
                "subproblem_cache_size": int(res.get("subproblem_cache_size", 0)),
                "support": _cluster_rows(res["clusters"]),
            }

        details.append(rec)
    return details


def write_json(details: List[Dict[str, Any]], path: str) -> None:
    with open(path, "w") as f:
        json.dump(details, f, indent=2)


def _write_solution_table(lines: List[str], title: str, sol: Dict[str, Any]) -> None:
    support = sol.get("support", [])
    lines.append(r"\paragraph{" + _tex_escape(title) + r"}")
    lines.append(
        r"Objective: $" + _fmt(sol.get("objective", float("nan"))) + r"$."
    )
    if "support_tol" in sol:
        lines.append(
            r"Listed variables are the nonzero support "
            r"($x > " + _fmt(sol["support_tol"], 7) + r"$); omitted variables are zero."
        )
    if "candidate_pool_size" in sol:
        lines.append(
            r" Candidate pool size: " + str(sol["candidate_pool_size"]) +
            r"; residual-cache entries: " + str(sol["subproblem_cache_size"]) + r"."
        )
    lines.append(r"\begin{longtable}{@{}rrrrrp{0.30\textwidth}@{}}")
    lines.append(r"\toprule")
    lines.append(r"var & $x$ & center & radius & $|B|$ & covered/members \\")
    lines.append(r"\midrule")
    lines.append(r"\endfirsthead")
    lines.append(r"\toprule")
    lines.append(r"var & $x$ & center & radius & $|B|$ & covered/members \\")
    lines.append(r"\midrule")
    lines.append(r"\endhead")
    for item in support:
        lines.append(
            f"{item['var']} & {_fmt(item['x'])} & {item['center']} & "
            f"{_fmt(item['radius'])} & {item['covered_count']} & "
            f"{_tex_escape(_short_indices(item['covered']))} \\\\"
        )
    if not support:
        lines.append(r"\multicolumn{6}{c}{No solution recorded.} \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{longtable}")


def write_tex(details: List[Dict[str, Any]], path: str) -> None:
    lines: List[str] = []
    lines.append(r"\section*{Solution Details}")
    lines.append(
        r"For LP and MILP, the tables list the nonzero support of the "
        r"candidate-ball vector $x$. For k-means and LP-guided, each listed "
        r"row is one selected output ball with $x=1$."
    )

    labels = [
        ("lp", "Normal LP"),
        ("milp", "Integer/MILP"),
        ("lp_guided", "LP-guided"),
        ("kmeans", "k-means"),
    ]
    for rec in details:
        title = (
            f"{rec['kind'].replace('_', ' ')}: "
            f"n={rec['n']}, k={rec['k']}, seed={rec['seed']}"
        )
        lines.append(r"\subsection*{" + _tex_escape(title) + r"}")
        for key, label in labels:
            sol = rec["solutions"].get(key)
            if sol is not None:
                _write_solution_table(lines, label, sol)
        lines.append(r"\clearpage")

    with open(path, "w") as f:
        f.write("\n".join(lines))


def main() -> None:
    details = build_solution_details()
    json_path = os.path.join(RESULTS, "solution_details.json")
    tex_path = os.path.join(RESULTS, "solution_details.tex")
    write_json(details, json_path)
    write_tex(details, tex_path)
    print(f"wrote {json_path}")
    print(f"wrote {tex_path}")


if __name__ == "__main__":
    main()
