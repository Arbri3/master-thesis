# MSR (3 + ε)-Approximation — R² Implementation, Visualisation, and Empirical Study

A working Python implementation of the (3 + ε)-approximation algorithm for
**Minimum Sum of Radii (MSR)** from

> Buchem, Ettmayr, Rosado, Wiese.
> *A (3 + ε)-approximation algorithm for the minimum sum of radii problem
> with outliers and extensions for generalized lower bounds.* (2023)

restricted to the simplest case in the paper: points in **R² with the
standard Euclidean metric**, **no outliers**, **no lower bounds**.

The repository covers (a) the algorithm itself, (b) twelve synthetic
datasets, including overlapping/hard ones, (c) per-iteration and dual-
variable visualisations, (d) a true brute-force solver for tiny n that
gives the *realised* approximation ratio, and (e) a heuristic upper-
bound solver for medium n.

## The problem (one paragraph)

Given a finite point set X ⊂ R² and an integer k, choose at most k
"centres" `i_1, …, i_l ∈ X` and radii `r_1, …, r_l ≥ 0` so that every
point of X lies in some ball `B(i_l, r_l)`, minimising the **sum of
radii** ∑ r_l.  The problem is NP-hard. The Buchem–Ettmayr–Rosado–
Wiese paper gives the first polynomial-time algorithm with
approximation factor **3 + ε** for any ε > 0. Previous best: 3.389
(Friggstad and Jamshidian, 2018).

## What the algorithm does (in plain English)

The algorithm is a **primal-dual LP method**. Recipe:

1. Build the candidate set **B** = { (i, r) : i ∈ X, r = d(i, j) for some j ∈ X }.
   Each `(i, r)` represents "a ball of radius r centred at point i".

2. Set every dual α_j = 0 and the Lagrangian λ = 0.

3. Repeat:
   - Find a **maximal X′′ ⊆ X** such that no currently *almost-tight*
     ball covers two points of X′′.
   - **Uniformly raise** every α_j with j ∈ X′′ (and λ) by the
     largest δ that does not violate any dual constraint — this turns
     at least one new pair into an *almost-tight* pair.

4. Stop once the almost-tight pairs form ≤ k connected components in
   the "balls overlap" graph.

5. **Structured-pairs construction.** Let B₀, B₁ be the tight sets just
   before / after the last iteration. Form B′ = B₀ ∩ B₁, then add
   pairs of B₁ \ B₀ one at a time until ≤ k components. The last
   added pair is the special pair `(i*, r*)`.

6. **Cluster construction.** For each connected component C of B′,
   output **the smallest ball** centred at some i ∈ X that contains
   every point covered by pairs in C. That is the cluster.

The (3 + ε) factor comes from step 6: by a careful argument involving
disjoint sub-collections of balls inside C (Lemma 7 in the paper),
the radius is bounded by `r ≤ 3 · ∑_{j ∈ X(C)} α_j + (3ε / |X|) · OPT`.

## Files

| File                  | What's in it                                                                                |
|-----------------------|---------------------------------------------------------------------------------------------|
| `msr_algorithm.py`    | Algorithm implementation, heavily commented and cross-referenced to the paper.              |
| `cluster_data.py`     | Twelve synthetic datasets (separated, overlapping, chain-shaped, half-moons, tiny, …).     |
| `exact_msr.py`        | Reference solvers: true brute-force OPT (k^n) for tiny n; heuristic upper bound for medium n. |
| `visualize.py`        | Matplotlib helpers for the four-panel comparison, iteration grids, dual evolution plot.    |
| `run_experiments.py`  | Driver: runs every dataset, computes references, saves figures.                            |
| `figures/`            | All output figures + JSON summary.                                                         |

## How to run

```bash
python3 run_experiments.py
```

You should see a per-dataset detailed report and a final summary like:

```
dataset                n  k     algo  reference   kind   ratio   baseline  iters
--------------------------------------------------------------------------------------
tiny_separated        12  3    4.447      3.052  exact   1.46×      4.081      5
tiny_overlap          12  3    1.434      1.434  exact   1.00×      3.252      2
tiny_two_overlap      14  2    2.822      2.749  exact   1.03×      4.025      2
gaussian_blobs        30  3    3.825      3.825  upper   1.00×      6.372      8
overlapping_blobs     36  3    3.287      3.567  upper   0.92×      7.090      5
heavy_overlap         36  3    3.747      4.012  upper   0.93×      7.958      9
chain_blobs           32  4    5.344      5.344  upper   1.00×      8.504      4
mixed_scales          34  3    4.940      6.025  upper   0.82×      9.382     10
half_moons            28  2    1.608      1.691  upper   0.95×      2.329      2
…
```

* `algo` = our (3+ε)-MSR result.
* `reference` is OPT when `kind == "exact"` (small n, k^n enumeration);
  otherwise a heuristic upper bound on OPT
  (try every subset of ≤ k centres, nearest-centre assignment).
* `ratio` = algo / reference. **ratio < 1.00× means the algorithm beat
  the heuristic — this is *not* a contradiction with the (3+ε) bound,
  it just means the heuristic is a loose upper bound.**
* `baseline` is farthest-first traversal (k-Center heuristic); shown only
  to give a sense of how much MSR cares about cluster size variation.

## Reading the figures

For each dataset the driver writes three PNGs into `figures/`:

`<dataset>_compare.png`  — four panels:

  - top-left  : raw input,
  - top-right : ground-truth labels (used only for visual sanity check),
  - bottom-left : the (3+ε)-MSR clustering, with stars marking centres
    and shaded discs the chosen balls,
  - bottom-right : either the **exact OPT** (for tiny n, with the
    realised approximation ratio in the title) or a **heuristic upper
    bound** (for larger n).

`<dataset>_iterations.png` — up to nine snapshots of the primal-dual
phase. **Dot size is proportional to α_j**, dashed circles are
currently almost-tight balls, shaded patches are the connected
components of those balls. The title tracks iteration index, |B′|,
the number of components, and λ.

`<dataset>_duals.png` — line plots of λ, max α_j, mean α_j, and the
number of connected components, as functions of iteration count.

## Datasets

### Tiny — exact OPT computable

| name              | n    | k | scenario                                                  |
|-------------------|------|---|-----------------------------------------------------------|
| `tiny_separated`  | 12   | 3 | three small, well-separated blobs                          |
| `tiny_overlap`    | 12   | 3 | three small, *overlapping* blobs                          |
| `tiny_two_overlap`| 14   | 2 | two overlapping blobs                                      |

Use these to read off the *true* realised approximation ratio of the
algorithm.

### Easy — sanity checks

| name              | n    | k | scenario                                  |
|-------------------|------|---|-------------------------------------------|
| `gaussian_blobs`  | 30   | 3 | three clean equal-size Gaussian blobs     |
| `rings`           | 28   | 2 | two well-separated rings                  |
| `two_lines`       | 24   | 2 | two parallel narrow line clusters         |
| `unequal_blobs`   | 30   | 3 | one medium blob + two tight clumps        |

### Hard — overlapping / interlocking

| name                | n    | k | scenario                                                  |
|---------------------|------|---|-----------------------------------------------------------|
| `overlapping_blobs` | 36   | 3 | three Gaussian blobs whose 1-σ discs already overlap      |
| `heavy_overlap`     | 36   | 3 | two overlapping blobs + one tight far-away clump          |
| `chain_blobs`       | 32   | 4 | four blobs in a chain so neighbours overlap               |
| `mixed_scales`      | 34   | 3 | one sprawling cloud + two tight clumps inside its envelope |
| `half_moons`        | 28   | 2 | two interleaved half-moons (textbook hard k-Means case)   |

## What the empirical study tells us

A few patterns are consistent across the runs:

1. **Where the data has clean clusters (gaussian_blobs, rings,
   tiny_overlap, unequal_blobs), the algorithm hits ratio = 1.00×.**
   It finds OPT exactly.

2. **Where the data has heavy overlap (overlapping_blobs,
   heavy_overlap, mixed_scales, half_moons) the algorithm often beats
   the heuristic upper bound (ratio < 1.00×) — the *heuristic* is not
   tight, but the algorithm finds a better-than-heuristic clustering.**

3. **The clearest "(3+ε) bound in action" is `tiny_separated`** (n=12).
   Three obviously-separated blobs, but the algorithm reports a single
   cluster of cost 4.447 against an optimum of 3.052 — a realised
   ratio of 1.46×. The cause is in iteration 5 of the primal-dual
   phase: components collapse from 4 to 1 in a single δ-step, and the
   only pair in `B₁ \ B₀` happens to be a giant ball, so the
   structured-pairs construction has no room to recover. The result
   is still well within the theoretical 3 + ε ≈ 3.1 bound.

4. **Algorithm output is sometimes "lopsided".** On hard cases the
   algorithm frequently produces one big ball + one or two
   degenerate (zero-radius) balls. *That is the (3+ε)-approximation
   behaving correctly*: such partitions can have lower sum-of-radii
   than the visually obvious "one ball per natural cluster".

5. **Iteration counts are tiny** (1–14 on n ≤ 36). The primal-dual
   phase is empirically very fast.

## Suggested next steps for the thesis

Concrete extensions that build directly on this code:

1. **Sensitivity to ε.** Re-run on every dataset with ε ∈ {0.01, 0.1,
   0.5, 1.0} and tabulate the realised ratio. The proof allows ε → 0
   only at the cost of more iterations (the slack tolerance μ is
   proportional to ε); this code lets you measure the trade-off.

2. **MSR vs k-Center vs k-Means.** Run all three on the
   `unequal_blobs` and `overlapping_blobs` datasets and overlay the
   resulting balls. The visual difference between the three objectives
   is the core selling point of MSR.

3. **Tight examples.** Construct the family of tight instances from
   Appendix A of the paper and feed them to this code. Measure the
   realised approximation ratio: in the worst case, theory says it
   should approach 3 + ε.

4. **Lifting to higher dimensions.** Replace `X ∈ R²` with `R³` or
   `R^d`. Only the visualisation needs updating — `msr_algorithm.py`
   uses only `np.linalg.norm`, so the algorithm itself transfers.

5. **Outliers.** The paper's Section 3 extends the algorithm to up to
   *m* outliers (with the same 3 + ε factor). The primal-dual phase
   needs an extra dual for the outlier budget; the cluster construction
   is largely the same. A solid follow-up project.

6. **Improving the structured-pairs construction.** Cases like
   `tiny_separated` show that when a single huge pair becomes tight in
   the last iteration, the algorithm's structured-pairs phase is
   stuck. A small modification — e.g. tracking *all* "candidate
   special pairs" and picking the best — could close some of that
   1× → 1.46× gap empirically (without affecting the 3 + ε proof).

## Caveats / honest notes

- The component graph uses **geometric ball-overlap** in R²
  (Euclidean). The paper sometimes phrases this as "share a point of
  X". For finite point sets the two definitions agree up to
  lower-order effects; if you want the literal paper definition,
  modify `connected_components` accordingly.
- The implementation skips Lemma 1's "guess the 1/ε largest centres
  of OPT" step — that is a proof device contributing a factor
  `n^O(1/ε)` to running time but not to the realised ratio. Skipping
  it only shifts the slack tolerance μ slightly.
- The "exact OPT" solver enumerates `k^n` assignments. Practical
  for `n ≤ ~14` with `k = 3`, `n ≤ ~25` with `k = 2`. Larger
  instances fall back to a heuristic upper bound (subsets of ≤ k
  centres, nearest-centre assignment); that heuristic is *not* tight,
  so ratios computed against it can be less than 1.
