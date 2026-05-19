"""
Top-level driver for the dimension study.

Run with:
    python -m dimension_study.run_all

(or from inside the dimension_study folder:  python run_all.py)
"""
from __future__ import annotations
import os, sys, time
import numpy as np

# allow either invocation
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dimension_study.experiments import (
    sweep_simplex, sweep_polygon, sweep_grid, sweep_algorithm_simplex,
    save_json,
)
from dimension_study.viz_2d import (
    plot_simplex_sweep, plot_polygon_sweep, plot_grid_heatmap,
    plot_grid_lines, plot_alg_vs_lp_ip,
)
from dimension_study.viz_3d import (
    plot_tetrahedron_lp_ip, plot_simplex_pca_grid,
)


HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
os.makedirs(RESULTS, exist_ok=True)


def main():
    print("=" * 70)
    print("Dimension study: integrality gap of MSR across dimensions")
    print("=" * 70)

    t0 = time.time()

    # ---- 1. Pure simplex sweep
    print("\n[1/6] Regular simplex sweep (d = k, k = 2..20)...")
    rows_simplex = sweep_simplex(k_values=range(2, 21))
    save_json(rows_simplex, os.path.join(RESULTS, "simplex_sweep.json"))
    plot_simplex_sweep(rows_simplex,
                       os.path.join(RESULTS, "simplex_sweep.png"))
    print(f"      done. Last value: k={rows_simplex[-1]['k']}, "
          f"IntGap={rows_simplex[-1]['emp_intgap']:.4f}")

    # ---- 2. Pure polygon sweep
    print("\n[2/6] Regular polygon sweep (d = 2, k = 2..30)...")
    rows_polygon = sweep_polygon(k_values=range(2, 31))
    save_json(rows_polygon, os.path.join(RESULTS, "polygon_sweep.json"))
    plot_polygon_sweep(rows_polygon,
                       os.path.join(RESULTS, "polygon_sweep.png"))
    print(f"      done. Last value: k={rows_polygon[-1]['k']}, "
          f"IntGap={rows_polygon[-1]['emp_intgap']:.4f}, "
          f"pi - IntGap = {np.pi - rows_polygon[-1]['emp_intgap']:.4f}")

    # ---- 3. (d, k) grid
    print("\n[3/6] (d, k) grid sweep (d in 2..8, k in 2..10)...")
    rows_grid = sweep_grid(d_values=range(2, 9), k_values=range(2, 11))
    save_json(rows_grid, os.path.join(RESULTS, "grid_sweep.json"))
    plot_grid_heatmap(rows_grid, os.path.join(RESULTS, "grid_heatmap.png"))
    plot_grid_lines  (rows_grid, os.path.join(RESULTS, "grid_lines.png"))
    print(f"      done. {len(rows_grid)} cells.")

    # ---- 4. Algorithm vs LP/IP on the simplex
    print("\n[4/6] Algorithm vs LP/IP on the simplex (k = 2..15)...")
    rows_alg = sweep_algorithm_simplex(k_values=range(2, 16))
    save_json(rows_alg, os.path.join(RESULTS, "algorithm_simplex.json"))
    plot_alg_vs_lp_ip(rows_alg,
                      os.path.join(RESULTS, "algorithm_simplex.png"))
    last = rows_alg[-1]
    print(f"      done. At k={last['k']}: ALG={last['alg']:.3f}, "
          f"OPT_IP={last['opt_ip']:.3f}, "
          f"ALG/OPT_IP={last['alg_over_ip']:.3f}, "
          f"ALG/OPT_LP={last['alg_over_lp']:.3f}")

    # ---- 5. 3D figure: regular tetrahedron with LP and IP
    print("\n[5/6] 3D figure: regular tetrahedron in R^3...")
    plot_tetrahedron_lp_ip(os.path.join(RESULTS, "tetrahedron_3d.png"))
    print("      done.")

    # ---- 6. PCA grid: simplex in higher dim, projected to 2D
    print("\n[6/6] PCA-projected gallery for simplex in R^k (k=3..12)...")
    plot_simplex_pca_grid(ks=(3, 4, 5, 6, 8, 12),
                          save_path=os.path.join(RESULTS,
                                                  "simplex_pca_gallery.png"))
    print("      done.")

    # ---- final summary
    elapsed = time.time() - t0
    print()
    print("=" * 70)
    print(f"All experiments done in {elapsed:.1f}s.  Results in:")
    print(f"  {RESULTS}")
    print("=" * 70)


if __name__ == "__main__":
    main()
