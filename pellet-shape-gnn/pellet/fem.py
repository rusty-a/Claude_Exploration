"""P1 finite elements for steady, isothermal reaction-diffusion in a pellet
cross-section (an extrudate that is long compared with its diameter).

Dimensionless equation (lengths / R, concentration / c_b):

    -lap(c) + phi^2 r(c) = 0                      in the pellet
    -dc/dn = Bi (c - 1)                           on every surface (outer and holes)

Weak form, discretized:

    F(c) = A c + phi^2 M_L r(c) + Bi G (c - 1) = 0

A: stiffness, M_L: lumped (diagonal) mass, G: consistent surface mass on the
boundary edges. Newton's method with the exact Jacobian. The overall
effectiveness factor (rate / rate at bulk conditions) is

    eta = sum(M_L r(c)) / area
"""
import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from .kinetics import rate, rate_dc
from .mesh import boundary_edges


def assemble(p, t):
    x0, x1, x2 = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    d1, d2 = x1 - x0, x2 - x0
    det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
    area = 0.5 * det
    if np.any(area <= 0):
        raise ValueError("triangle with zero or negative area")
    # gradients of the 3 barycentric functions, (M, 3, 2)
    e = np.stack([x2 - x1, x0 - x2, x1 - x0], axis=1)           # edge opposite node i
    grad = np.stack([-e[..., 1], e[..., 0]], axis=-1) / det[:, None, None]
    Ke = area[:, None, None] * np.einsum("mik,mjk->mij", grad, grad)
    rows = np.repeat(t, 3, axis=1).ravel()
    cols = np.tile(t, (1, 3)).ravel()
    n = len(p)
    A = sp.csr_matrix((Ke.ravel(), (rows, cols)), shape=(n, n))
    ml = np.bincount(t.ravel(), weights=np.repeat(area / 3.0, 3), minlength=n)
    be = boundary_edges(t)
    L = np.linalg.norm(p[be[:, 0]] - p[be[:, 1]], axis=1)
    gr = np.concatenate([be[:, 0], be[:, 1], be[:, 0], be[:, 1]])
    gc = np.concatenate([be[:, 0], be[:, 1], be[:, 1], be[:, 0]])
    gv = np.concatenate([L / 3, L / 3, L / 6, L / 6])
    G = sp.csr_matrix((gv, (gr, gc)), shape=(n, n))
    return dict(A=A, ml=ml, G=G, area=float(area.sum()), n=n)


def solve(sys, phi, Bi, K, c0=None, tol=1e-10, max_iter=50, picard_switch=1e-2):
    """Picard iterations, then Newton with backtracking. Returns (c, info).

    Plain Newton from c = 1 diverges for K > 1: there dr/dc < 0 near the
    surface, and the Jacobian can be indefinite. Picard writes r(c) = g(c) c
    with g > 0, so every Picard matrix is symmetric positive definite.
    Newton starts when the Picard step is below `picard_switch`.
    """
    A, ml, G, n = sys["A"], sys["ml"], sys["G"], sys["n"]
    L = (A + Bi * G).tocsc()
    b = Bi * (G @ np.ones(n))
    c = np.ones(n) if c0 is None else np.array(c0, dtype=float)
    p2 = phi * phi
    t0 = time.perf_counter()
    if K == 0.0:                       # linear problem: one solve
        c = splu((L + sp.diags(p2 * ml)).tocsc()).solve(b)
        return c, dict(iterations=1, picard=0, converged=True, seconds=time.perf_counter() - t0)

    def residual(c):
        return L @ c - b + p2 * ml * rate(c, K)

    g = lambda c: (1.0 + K) ** 2 / (1.0 + K * c) ** 2
    newton, n_picard = False, 0
    for it in range(1, max_iter + 1):
        if not newton:
            c_new = splu((L + sp.diags(p2 * ml * g(c))).tocsc()).solve(b)
            dc = c_new - c
            c = c_new
            n_picard += 1
            if np.max(np.abs(dc)) < picard_switch:
                newton = True
            continue
        F = residual(c)
        J = (L + sp.diags(p2 * ml * rate_dc(c, K))).tocsc()
        dc = splu(J).solve(-F)
        f0, alpha = np.linalg.norm(F), 1.0
        while np.linalg.norm(residual(c + alpha * dc)) > (1 - 1e-4 * alpha) * f0 and alpha > 1e-3:
            alpha *= 0.5
        c = c + alpha * dc
        if np.max(np.abs(alpha * dc)) < tol:
            return c, dict(iterations=it, picard=n_picard, converged=True, seconds=time.perf_counter() - t0)
    return c, dict(iterations=max_iter, picard=n_picard, converged=False, seconds=time.perf_counter() - t0)


def effectiveness(sys, c, K):
    return float(np.sum(sys["ml"] * rate(c, K)) / sys["area"])


def l2_rel(sys, a, b):
    """Relative L2 norm of a - b, with the lumped mass as weight."""
    ml = sys["ml"]
    return float(np.sqrt(np.sum(ml * (a - b) ** 2) / np.sum(ml * b**2)))
