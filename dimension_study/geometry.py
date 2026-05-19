"""
Geometry helpers: regular polygons, regular simplices, projections.
All ambient-dimension constructions live here.
"""
from __future__ import annotations
import numpy as np


# ---------------------------------------------------------------------------
# Regular polygon in R^2  (k+1 vertices on the unit circle)
# ---------------------------------------------------------------------------

def regular_polygon(k: int, embed_dim: int = 2) -> np.ndarray:
    """
    Return the k+1 vertices of the regular (k+1)-gon on the unit circle.

    `embed_dim`  ambient dimension of the returned point set (>= 2).
                 Padding coordinates are zero, so the configuration is
                 still confined to a 2D plane inside R^{embed_dim}.
    """
    n = k + 1
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    P = np.column_stack([np.cos(th), np.sin(th)])
    if embed_dim > 2:
        P = np.hstack([P, np.zeros((n, embed_dim - 2))])
    return P


# ---------------------------------------------------------------------------
# Regular simplex in R^d  (k+1 equidistant vertices, d >= k)
# ---------------------------------------------------------------------------

def regular_simplex(k: int, d: int | None = None) -> np.ndarray:
    """
    k+1 vertices of a regular simplex on the unit sphere in R^d.

    Construction: standard basis vectors e_1, ..., e_{k+1} in R^{k+1},
    centred and rescaled to the unit sphere.  If d > k+1 we pad with
    zeros; if d == k we drop the (constant) sum coordinate so the
    simplex sits cleanly in R^k.
    """
    if d is None:
        d = k                                # smallest ambient dimension
    if d < k:
        raise ValueError(f"need d >= k for a regular simplex (got d={d}, k={k})")

    n = k + 1
    e = np.eye(n)
    P = e - e.mean(axis=0, keepdims=True)
    P = P / np.linalg.norm(P, axis=1, keepdims=True)

    if d == k:
        # the simplex lives in the (n-1)-dim subspace orthogonal to (1,...,1)
        # find an orthonormal basis via QR of {e_1 - e_2, ..., e_{n-1} - e_n}
        diff = np.diff(np.eye(n), axis=0).T          # (n, n-1)
        Q, _ = np.linalg.qr(diff)                    # Q shape (n, n-1)
        basis = Q.T                                  # (n-1, n)
        P = P @ basis.T                              # (n, n-1) = (k+1, k)
    elif d > P.shape[1]:
        P = np.hstack([P, np.zeros((n, d - P.shape[1]))])
    elif d < P.shape[1]:
        P = P[:, :d]
    return P


# ---------------------------------------------------------------------------
# Closed-form formulas
# ---------------------------------------------------------------------------

def closed_form_polygon(k: int) -> dict:
    """LP/IP/IntGap closed forms for the regular (k+1)-gon in R^2."""
    n = k + 1
    D = 2.0 if n % 2 == 0 else 2.0 * np.cos(np.pi / (2 * n))
    lp = D / k
    ip = 2.0 * np.sin(np.pi / n)
    return {"D": D, "lp": lp, "ip": ip, "intgap": ip / lp}


def closed_form_simplex(k: int) -> dict:
    """LP/IP/IntGap closed forms for the regular simplex in R^k."""
    D = float(np.sqrt(2.0 * (k + 1) / k))
    lp = D / k
    ip = D
    return {"D": D, "lp": lp, "ip": ip, "intgap": float(k)}


# ---------------------------------------------------------------------------
# A "best near-equidistant" configuration in R^d when d < k
# ---------------------------------------------------------------------------

def near_equidistant(k: int, d: int, n_steps: int = 800,
                     lr: float = 0.05, seed: int = 0) -> np.ndarray:
    """
    Place k+1 points in R^d (d < k) so that pairwise distances are as
    uniform as possible. Used to interpolate between the polygon
    (d=2) and the simplex (d=k) regimes.
    """
    n = k + 1
    rng = np.random.default_rng(seed)
    P = regular_simplex(k, d=k)[:, :d]           # initial projection
    P = P + 0.001 * rng.normal(size=P.shape)

    for _ in range(n_steps):
        diffs = P[:, None, :] - P[None, :, :]
        D = np.linalg.norm(diffs, axis=-1)
        iu = np.triu_indices(n, k=1)
        d_pair = D[iu]
        mean_d = d_pair.mean()
        loss_grad = 2 * (d_pair - mean_d) / (n * (n - 1) / 2)

        grad = np.zeros_like(P)
        for idx, (i, j) in enumerate(zip(*iu)):
            if D[i, j] > 1e-9:
                u = (P[i] - P[j]) / D[i, j]
                grad[i] += loss_grad[idx] * u
                grad[j] -= loss_grad[idx] * u

        P = P - lr * grad
        # re-centre and re-scale to keep norm bounded
        P = P - P.mean(axis=0)
        m = np.linalg.norm(P, axis=1).max()
        if m > 1e-9:
            P = P / m
    return P
