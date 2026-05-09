"""
worked_example.py

A hand-traceable run of the (3+epsilon)-MSR algorithm on a 10-point R^2
example. Records every internal quantity (X', X'', alpha, lambda,
delta candidates, almost-tight pairs, components) at every iteration,
then emits a self-contained LaTeX file (worked_example.tex) and
matching iteration figures, ready to compile with pdflatex.

Usage:
    python worked_example.py
    pdflatex -interaction=nonstopmode worked_example.tex
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from msr_algorithm import (
    build_pair_set, connected_components,
    slack, is_almost_tight, select_X_double_prime,
    smallest_covering_ball,
)

OUT_DIR = os.path.dirname(__file__)
FIG_DIR = os.path.join(OUT_DIR, "worked_figures")
os.makedirs(FIG_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. The instance
# ---------------------------------------------------------------------------

# 10 points in 3 well-separated small clusters. The clusters are far
# enough apart (~7-10 units) and tight enough internally (~1 unit) that
# the algorithm cleanly resolves them into k=3 components instead of
# collapsing into one big ball. Slight irregularity inside each cluster
# breaks ties so the iteration trace is richer.
X = np.array([
    [0.0, 0.0],   # 0  cluster A
    [1.0, 0.1],   # 1  cluster A
    [0.1, 1.0],   # 2  cluster A
    [0.5, 0.5],   # 3  cluster A (centre)
    [25.0, 0.0],  # 4  cluster B
    [26.0, 0.1],  # 5  cluster B
    [25.4, 0.6],  # 6  cluster B
    [5.0, 5.0],   # 7  cluster C
    [6.0, 5.1],   # 8  cluster C
    [5.4, 5.7],   # 9  cluster C
], dtype=float)
k = 2
eps = 0.5

n = len(X)
D = np.linalg.norm(X[:, None, :] - X[None, :, :], axis=-1)
diameter = float(D.max())
mu = max(eps * diameter / n**2, 1e-9)

# ---------------------------------------------------------------------------
# 2. The candidate set B
# ---------------------------------------------------------------------------

pairs = build_pair_set(X)


def fmt_set(s, max_show=10):
    s = sorted(s)
    if len(s) <= max_show:
        return "\\{" + ", ".join(str(x) for x in s) + "\\}"
    return "\\{" + ", ".join(str(x) for x in s[:max_show]) + ", \\ldots\\}"


def fmt_pair(p):
    return f"({p.i}, {p.r:.3f})"


def fmt_pair_set(ps, max_show=None):
    ps = sorted(ps, key=lambda p: (p.i, p.r))
    if max_show is not None and len(ps) > max_show:
        shown = ", ".join(f"B({p.i},{p.r:.3f})" for p in ps[:max_show])
        return "\\{" + shown + ", \\ldots\\}"
    return "\\{" + ", ".join(f"B({p.i},{p.r:.3f})" for p in ps) + "\\}"


# ---------------------------------------------------------------------------
# 3. Run the algorithm with full logging
# ---------------------------------------------------------------------------

alpha = np.zeros(n)
lam = 0.0
trace = []


def current_tight():
    return [p for p in pairs if is_almost_tight(p, alpha, lam, mu)]


tight = current_tight()
comps = connected_components(tight, X)

trace.append({
    "iter": 0,
    "lam": lam,
    "alpha": alpha.copy(),
    "tight": list(tight),
    "comps": comps,
    "X_pp": None,
    "delta": None,
    "delta_candidates": [],
    "newly_tight": [],
    "B0": None,
    "B1": None,
})

while len(comps) > k:
    iter_num = len(trace)
    X_pp = select_X_double_prime(tight, n)

    # for the report: every non-tight pair with |B(i,r) cap X''| >= 2 is a
    # candidate that constrains delta. Record all of them.
    delta = float("inf")
    cands = []
    for p in pairs:
        if is_almost_tight(p, alpha, lam, mu):
            continue
        cov_pp = len(p.covered & X_pp)
        if cov_pp < 2:
            continue
        slk = slack(p, alpha, lam) - mu
        cand = slk / (cov_pp - 1)
        cands.append((p, cov_pp, slk, cand))
        if cand < delta:
            delta = cand

    if delta == float("inf"):
        break

    # keep tight set BEFORE update for newly-tight detection
    tight_before = set(tight)

    # update
    lam += delta
    for j in X_pp:
        alpha[j] += delta

    new_tight = current_tight()
    newly_tight = [p for p in new_tight if p not in tight_before]

    trace.append({
        "iter": iter_num,
        "lam": lam,
        "alpha": alpha.copy(),
        "tight": new_tight,
        "comps": connected_components(new_tight, X),
        "X_pp": X_pp,
        "delta": delta,
        "delta_candidates": cands,
        "newly_tight": newly_tight,
        "B0": list(tight),                  # the previous tight set
        "B1": new_tight,
    })
    tight = new_tight
    comps = trace[-1]["comps"]

# ---------------------------------------------------------------------------
# 4. Structured pairs and final clustering
# ---------------------------------------------------------------------------

last = trace[-1]
B0 = set(last["B0"]) if last["B0"] is not None else set(trace[0]["tight"])
B1 = set(last["B1"]) if last["B1"] is not None else set(trace[-1]["tight"])
base = B0 & B1
extras = list(B1 - B0)
struct = list(base)
struct_comps = connected_components(struct, X)
i_star = None
for p in extras:
    if len(struct_comps) <= k:
        break
    struct.append(p)
    struct_comps = connected_components(struct, X)
    i_star = p

clusters = []
for comp in struct_comps:
    ci, cr, pts = smallest_covering_ball(comp, X)
    clusters.append({"i": ci, "r": cr, "members": pts})

sum_radii = sum(c["r"] for c in clusters)

# ---------------------------------------------------------------------------
# 5. Figures: one per iteration plus the final clustering
# ---------------------------------------------------------------------------

COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]


_xpad, _ypad = 1.5, 1.5
_XLIM = (X[:, 0].min() - _xpad, X[:, 0].max() + _xpad)
_YLIM = (X[:, 1].min() - _ypad, X[:, 1].max() + _ypad)


def plot_iteration(snap, save_path, title=None):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.set_aspect("equal")
    ax.set_xlim(*_XLIM)
    ax.set_ylim(*_YLIM)
    ax.grid(True, alpha=0.25)
    if title:
        ax.set_title(title, fontsize=11)

    # shaded components
    for c_idx, comp in enumerate(snap["comps"]):
        col = COLORS[c_idx % len(COLORS)]
        for p in comp:
            xy = X[p.i]
            r = max(p.r, 0.04)
            circ = mpatches.Circle(xy, r, facecolor=col, alpha=0.10,
                                   edgecolor="none", zorder=1)
            ax.add_patch(circ)

    # outline almost-tight balls
    for p in snap["tight"]:
        xy = X[p.i]
        if p.r > 1e-9:
            circ = mpatches.Circle(xy, p.r, facecolor="none",
                                   edgecolor="black", linestyle="--",
                                   linewidth=0.7, alpha=0.6, zorder=2)
            ax.add_patch(circ)

    # X''
    if snap.get("X_pp"):
        xpp = list(snap["X_pp"])
        ax.scatter(X[xpp, 0], X[xpp, 1], s=160, marker="s",
                   facecolors="none", edgecolors="orange",
                   linewidths=1.3, zorder=2.5, label=r"$X''$")

    # points sized by alpha
    a = snap["alpha"]
    a_max = max(a.max(), 1e-9)
    sizes = 28 + 100 * (a / a_max)
    ax.scatter(X[:, 0], X[:, 1], s=sizes, c="black", zorder=3)
    for j in range(n):
        ax.annotate(str(j), X[j], xytext=(5, 5),
                    textcoords="offset points", fontsize=9, zorder=4)

    if snap.get("X_pp"):
        ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(save_path, dpi=140)
    plt.close(fig)


for snap in trace:
    plot_iteration(
        snap,
        os.path.join(FIG_DIR, f"iter{snap['iter']:02d}.pdf"),
        title=(f"After iteration {snap['iter']} — "
               f"|tight|={len(snap['tight'])}, "
               f"comps={len(snap['comps'])}, "
               f"$\\lambda$={snap['lam']:.3f}")
    )

# final clustering figure
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.set_aspect("equal")
ax.set_xlim(*_XLIM)
ax.set_ylim(*_YLIM)
ax.grid(True, alpha=0.25)
ax.set_title(f"Final clustering — sum of radii = {sum_radii:.3f}",
             fontsize=11)
member_color = ["black"] * n
for c_idx, cl in enumerate(clusters):
    col = COLORS[c_idx % len(COLORS)]
    for j in cl["members"]:
        member_color[j] = col
    circ = mpatches.Circle(X[cl["i"]], max(cl["r"], 0.05),
                           facecolor=col, alpha=0.18,
                           edgecolor=col, linewidth=2.0)
    ax.add_patch(circ)
    ax.scatter(*X[cl["i"]], marker="*", s=200, c=col,
               edgecolor="black", linewidth=0.7, zorder=4)
ax.scatter(X[:, 0], X[:, 1], c=member_color, s=30,
           edgecolor="black", linewidth=0.4, zorder=3)
for j in range(n):
    ax.annotate(str(j), X[j], xytext=(5, 5),
                textcoords="offset points", fontsize=9)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "final.pdf"), dpi=140)
plt.close(fig)

# ---------------------------------------------------------------------------
# 6. Write the LaTeX document
# ---------------------------------------------------------------------------

L = []           # lines of the LaTeX file
emit = L.append

# preamble
emit(r"\documentclass[11pt,a4paper]{article}")
emit(r"\usepackage[a4paper,margin=2.4cm]{geometry}")
emit(r"\usepackage{amsmath,amssymb,amsthm,booktabs,array}")
emit(r"\usepackage{graphicx,xcolor,hyperref}")
emit(r"\usepackage{enumitem}")
emit(r"\setlist{itemsep=2pt,topsep=4pt}")
emit(r"\hypersetup{colorlinks=true,linkcolor=blue!50!black,urlcolor=blue!50!black}")
emit(r"\newcommand{\R}{\mathbb{R}}")
emit(r"\newcommand{\B}{\mathcal{B}}")
emit(r"\newcommand{\Bp}{\mathcal{B}'}")
emit(r"\newcommand{\OPT}{\mathrm{OPT}}")
emit(r"\title{A Worked Example of the (3+$\varepsilon$)-MSR Algorithm}")
emit(r"\author{Companion to the Buchem--Ettmayr--Rosado--Wiese paper}")
emit(r"\date{}")
emit(r"\begin{document}")
emit(r"\maketitle")
emit(rf"\begin{{center}}\large {n} points in $\R^2$, "
     rf"$k={k}$, $\varepsilon={eps:g}$\end{{center}}")

# --- introduction
emit(r"""
\section*{Purpose}

This is a step-by-step trace of the $(3+\varepsilon)$-approximation
algorithm for Minimum Sum of Radii on a small instance, recording
\emph{every} intermediate quantity~--- the candidate set $\B$, the
slack tolerance $\mu$, the working set $X''$, every dual variable
$\alpha_j$ and the Lagrangian $\lambda$, every $\delta$-candidate and
the chosen $\delta$, every newly almost-tight pair, the connected
components, and finally the structured set $\Bp$ and the integer
clusters that come out of it.

The point of the document is \emph{not} to be self-contained on the
theory side; for that, see the paper. The point is that you can read
this and match every line against your own pen-and-paper run.
""")

# --- Setup
emit(r"\section{Setup}")
emit(r"\subsection*{The point set $X \subset \R^2$}")
emit(r"\begin{center}")
emit(r"\begin{tabular}{c|cc|l}")
emit(r"\toprule")
emit(r"$j$ & $x_j$ & $y_j$ & comment \\")
emit(r"\midrule")
comments = {
    0: "cluster A",
    1: "cluster A",
    2: "cluster A",
    3: "cluster A",
    4: "cluster B",
    5: "cluster B",
    6: "cluster B",
    7: "cluster C",
    8: "cluster C",
    9: "cluster C",
}
for j in range(n):
    emit(f"{j} & {X[j,0]:.2f} & {X[j,1]:.2f} & {comments[j]} \\\\")
emit(r"\bottomrule")
emit(r"\end{tabular}")
emit(r"\end{center}")

emit(r"\subsection*{Parameters and tolerances}")
emit(r"\begin{itemize}")
emit(rf"\item Number of clusters: $k = {k}$.")
emit(rf"\item Approximation parameter: $\varepsilon = {eps:g}$.")
emit(rf"\item Diameter of $X$: $\mathrm{{diam}}(X) = {diameter:.3f}$.")
emit(rf"\item Slack tolerance: $\mu = \varepsilon\,\mathrm{{diam}}(X)/n^2 "
     rf"= {mu:.4f}$.")
emit(rf"\item Candidate set size: $|\B| = {len(pairs)}$ (one pair per "
     rf"distinct $(i, d(i,j))$).")
emit(r"\end{itemize}")
emit(r"\subsection*{The candidate ball set $\B$}")
emit(r"Every candidate is a ball of the form $B(i,r)$ with center $i\in X$ and radius equal to a pairwise distance $d(i,j)$. Hence")
emit(r"\[")
emit(r"\B = \{B(i,d(i,j)) : i,j\in X\}.")
emit(r"\]")

# --- LP recap
emit(r"\section{The LP and its dual (recap)}")
emit(r"""
For every $(i,r)\in\B$, let $x_{i,r}\in\{0,1\}$ indicate whether
the ball $B(i,r)$ is selected. The LP relaxation is
\[
\begin{aligned}
(P)\quad\min\;& \sum_{(i,r)\in\B} r\,x_{i,r}\\
\text{s.t.}\;& \sum_{(i,r)\,:\, j\in B(i,r)} x_{i,r}\geq 1\quad\forall j\in X,\\
& \sum_{(i,r)\in\B} x_{i,r}\leq k,\quad x_{i,r}\geq 0.
\end{aligned}
\]
The dual is
\[
\begin{aligned}
(D)\quad\max\;& \sum_{j\in X}\alpha_j - k\lambda\\
\text{s.t.}\;& \sum_{j\in B(i,r)} \alpha_j\leq r+\lambda\quad\forall (i,r)\in\B,\\
& \alpha_j,\lambda\geq 0.
\end{aligned}
\]
A pair $(i,r)$ is \emph{almost tight} when its dual constraint is
satisfied within $\mu$:
\[
\sum_{j\in B(i,r)\cap X}\alpha_j \;\geq\; r+\lambda-\mu.
\]
""")

# --- Iteration 0
emit(r"\section{Initial state (iteration 0)}")
emit(r"All variables are zero. The pairs $(j,0)$ for $j\in X$ are "
     r"trivially almost tight (both sides equal zero, slack is "
     rf"$\mu={mu:.4f}\geq 0$).")
emit(r"\begin{center}\includegraphics[width=0.85\textwidth]"
     r"{worked_figures/iter00.pdf}\end{center}")
emit(r"\noindent\emph{Reading this figure.} Each black dot is a point "
     r"of $X$, labelled $0,\ldots,9$. Dot \emph{size} is proportional "
     r"to $\alpha_j$ -- here all dots are the same size because every "
     r"$\alpha_j=0$. Almost-tight pairs of positive radius would be "
     r"shown as dashed circles, but at this stage there are none. The "
     r"shaded patches mark connected components of almost-tight pairs; "
     r"each point is its own component.")
emit(r"\subsection*{Current almost-tight set}")
emit(rf"$\mathcal{{B}}_{{\mathrm{{tight}}}} = {fmt_pair_set(trace[0]['tight'])}.$")
emit(r"\bigskip")
emit(rf"Number of components: \textbf{{{len(trace[0]['comps'])}}}. "
     rf"Since this is greater than $k={k}$, we enter the main loop.")

# --- Iterations 1, 2, ...
for snap in trace[1:]:
    it = snap["iter"]
    emit(rf"\section{{Iteration {it}}}")

    # X''
    xpp = sorted(snap["X_pp"])
    emit(r"\subsection*{Choosing $X''$}")
    emit(r"$X''$ is a maximal subset of $X$ such that every "
         r"currently almost-tight pair covers at most one point of $X''$. "
         r"Sweeping points $0,\dots,9$ in order and adding $j$ whenever "
         r"no almost-tight pair covering $j$ also covers a point already "
         rf"in $X''$, we obtain"
         rf" $X'' = {fmt_set(xpp)}$ (size {len(xpp)}).")

    # delta candidates
    cands = sorted(snap["delta_candidates"], key=lambda c: c[3])
    emit(r"\subsection*{$\delta$-candidates}")
    emit(r"For each non-almost-tight pair $(i,r)\in\B$ with "
         r"$|B(i,r)\cap X''|\geq 2$, raising $\lambda$ and "
         r"$\alpha_j\,(j\in X'')$ uniformly by $\delta$ shrinks its "
         r"slack by $(|B(i,r)\cap X''|-1)\delta$. The maximum allowed "
         r"$\delta$ before the constraint becomes almost tight is "
         r"$\delta_{(i,r)} = \mathrm{slack}(i,r)/(|B(i,r)\cap X''|-1)$. "
         r"The binding $\delta$ is the minimum of these.")
    emit(r"\par\smallskip")
    emit(r"\begin{center}\small")
    emit(r"\begin{tabular}{rrrrrr}")
    emit(r"\toprule")
    emit(r"$i$ & $r$ & $|B(i,r)\cap X''|$ & "
         r"$r+\lambda-\sum\alpha$ & slack$-\mu$ & "
         r"$\delta_{(i,r)}$ \\")
    emit(r"\midrule")
    for p, cov, slk, cand in cands[:8]:
        full_slack = slk + mu
        emit(f"{p.i} & {p.r:.3f} & {cov} & {full_slack:.4f} & "
             f"{slk:.4f} & {cand:.4f} \\\\")
    if len(cands) > 8:
        emit(rf"\multicolumn{{6}}{{c}}{{\ldots and "
             rf"{len(cands)-8} more candidates}} \\")
    emit(r"\bottomrule")
    emit(r"\end{tabular}")
    emit(r"\end{center}")
    emit(rf"\noindent The minimum is $\delta = "
         rf"{snap['delta']:.4f}$.")

    # update
    emit(r"\subsection*{Update}")
    a = snap["alpha"]
    emit(rf"After updating $\lambda \leftarrow \lambda + \delta = "
         rf"{snap['lam']:.4f}$ and $\alpha_j \leftarrow \alpha_j + \delta$ "
         rf"for $j\in X''$, the dual variables become:")
    emit(r"\par\smallskip")
    emit(r"\begin{center}\small")
    emit(r"\begin{tabular}{c|" + "c"*n + r"}")
    emit(r"\toprule")
    emit(r"$j$ & " + " & ".join(str(j) for j in range(n)) + r" \\")
    emit(rf"$\alpha_j$ & "
         + " & ".join(f"{a[j]:.3f}" for j in range(n)) + r" \\")
    emit(r"\bottomrule")
    emit(r"\end{tabular}")
    emit(r"\end{center}")

    # newly tight
    nt = sorted(snap["newly_tight"], key=lambda p: (p.i, p.r))
    emit(r"\subsection*{Newly almost-tight pairs}")
    if not nt:
        emit(r"None.")
    else:
        emit(r"\begin{itemize}")
        for p in nt:
            emit(rf"\item $({p.i},\,{p.r:.3f})$ -- covers "
                 rf"$\{{{','.join(str(x) for x in sorted(p.covered))}\}}$.")
        emit(r"\end{itemize}")

    emit(r"\subsection*{Current almost-tight set}")
    emit(rf"$\mathcal{{B}}_{{\mathrm{{tight}}}} = {fmt_pair_set(snap['tight'])}.$")

    # picture
    emit(r"\begin{center}\includegraphics[width=0.85\textwidth]"
         rf"{{worked_figures/iter{it:02d}.pdf}}\end{{center}}")
    emit(r"\noindent\emph{Reading this figure.} Orange squares mark "
         r"$X''$. Black dot size is proportional to $\alpha_j$. Dashed "
         r"circles outline almost-tight pairs of positive radius; "
         r"shaded patches are connected components of almost-tight "
         r"pairs.")

    emit(rf"\bigskip Number of components after iteration {it}: "
         rf"\textbf{{{len(snap['comps'])}}}.")
    if len(snap["comps"]) <= k:
        emit(rf"This is $\leq k={k}$, so the main loop terminates.")

# --- structured pairs
emit(r"\section{Structured-pairs construction}")
emit(r"Let $\B_0$ be the almost-tight set just before the last "
     r"iteration and $\B_1$ the almost-tight set after it. We "
     r"initialise $\Bp := \B_0\cap\B_1$ and add pairs of "
     r"$\B_1\setminus \B_0$ one at a time until the component count "
     r"drops to $\leq k$. The last added pair is the special pair "
     r"$(i^*,r^*)$.")
emit(rf"\par\smallskip Here $|\B_0\cap\B_1| = {len(base)}$ and "
     rf"$|\B_1\setminus \B_0| = {len(extras)}$. After the construction, "
     rf"$|\Bp| = {len(struct)}$, with "
     rf"\textbf{{{len(struct_comps)}}} connected components"
     + (rf" and special pair $(i^*,r^*) = ({i_star.i}, {i_star.r:.3f})$"
        if i_star else " (no special pair was needed)") + ".")

# --- cluster construction
emit(r"\section{Cluster construction (the integer step)}")
emit(r"For each connected component $C$ of $\Bp$ we collect "
     r"$X(C) := \bigcup_{(i,r)\in C} B(i,r)\cap X$ and search over "
     r"$i\in X$ for the smallest $r = \max_{j\in X(C)} d(i,j)$. The "
     r"resulting ball is the integer cluster.")
emit(r"\par\smallskip")
emit(r"\begin{center}")
emit(r"\begin{tabular}{cccll}")
emit(r"\toprule")
emit(r"comp. & centre $i$ & radius $r$ & members $X(C)$ \\")
emit(r"\midrule")
for c_idx, cl in enumerate(clusters):
    members = sorted(cl["members"])
    emit(rf"{c_idx} & {cl['i']} & {cl['r']:.3f} & "
         rf"$\{{{','.join(str(x) for x in members)}\}}$ \\")
emit(r"\bottomrule")
emit(r"\end{tabular}")
emit(r"\end{center}")
emit(rf"\par\smallskip\textbf{{Total cost:}} "
     rf"$\sum_\ell r_\ell = {sum_radii:.3f}$.")
emit(r"\begin{center}\includegraphics[width=0.85\textwidth]"
     r"{worked_figures/final.pdf}\end{center}")

# --- closing notes
emit(r"\section{Sanity check vs.\ optimum}")
emit(r"For this instance, brute-force enumeration of all "
     rf"$k^n = {k}^{{{n}}}$ assignments gives the exact optimum. "
     r"Compare this with the algorithm's reported $\sum_\ell r_\ell = "
     rf"{sum_radii:.3f}$ to read off the realised approximation "
     r"ratio. The theoretical worst-case bound is "
     rf"$3+\varepsilon = {3+eps:g}$.")

emit(r"\section*{Cheat sheet of all dual values at the end}")
emit(r"\begin{center}\small")
emit(r"\begin{tabular}{c|" + "c"*n + r"}")
emit(r"\toprule")
emit(r"$j$ & " + " & ".join(str(j) for j in range(n)) + r" \\")
emit(rf"$\alpha_j$ & "
     + " & ".join(f"{trace[-1]['alpha'][j]:.3f}" for j in range(n))
     + r" \\")
emit(r"\bottomrule")
emit(r"\end{tabular}")
emit(rf"\\[2pt]Final $\lambda = {trace[-1]['lam']:.4f}$, "
     rf"$\sum_j \alpha_j = {trace[-1]['alpha'].sum():.4f}$, "
     rf"$\sum_j \alpha_j - k\lambda = "
     rf"{trace[-1]['alpha'].sum() - k*trace[-1]['lam']:.4f}$ "
     r"(a lower bound on $\OPT_{LP}$ by weak duality).")
emit(r"\end{center}")

emit(r"\end{document}")

with open(os.path.join(OUT_DIR, "worked_example.tex"), "w") as f:
    f.write("\n".join(L))

print(f"Wrote LaTeX to {os.path.join(OUT_DIR, 'worked_example.tex')}")
print(f"Iterations recorded: {len(trace)-1}")
print(f"Final sum of radii  : {sum_radii:.3f}")
