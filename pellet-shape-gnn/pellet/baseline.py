"""The textbook estimate of the effectiveness factor: zero cost.

1. Aris: any shape behaves like a slab of half-thickness L = area / perimeter.
2. Bischoff: for any kinetics, use the generalized Thiele modulus at the
   surface concentration c_s,
       Phi(c_s) = L phi r(c_s) / sqrt(2 int_0^c_s r dc)
   and the slab result eta_int = tanh(Phi) / Phi.
3. External film: c_s follows from the balance  surface flux = reaction,
       perimeter * Bi * (1 - c_s) = area * phi^2 * eta_int(c_s) * r(c_s).
The overall effectiveness factor is eta = eta_int(c_s) r(c_s) / r(1).

Approximations: the slab shape factor (exact only for a slab), and one mean
c_s on the whole surface. For K > 1 the slab formula is not exact even for a
slab, because tanh(Phi)/Phi assumes a rate that only increases with c.

`profile` turns the same model into a field: the first-order slab profile
with the effective modulus Phi / L, as a function of the wall distance d.
It is the physics prior of the hybrid surrogates (model.use_prior).
"""
import numpy as np
from scipy.optimize import brentq

from .kinetics import rate, rate_integral


def generalized_modulus(cs, L, phi, K):
    return L * phi * rate(cs, K) / np.sqrt(2.0 * rate_integral(cs, K))


def eta_internal(cs, L, phi, K):
    Phi = generalized_modulus(cs, L, phi, K)
    return np.tanh(Phi) / Phi


def surface_concentration(area, perimeter, phi, Bi, K):
    L = area / perimeter

    def balance(cs):
        return perimeter * Bi * (1.0 - cs) - area * phi**2 * eta_internal(cs, L, phi, K) * rate(cs, K)

    return brentq(balance, 1e-12, 1.0)   # balance(0+) > 0, balance(1) < 0


def eta_aris_bischoff(area, perimeter, phi, Bi, K):
    L = area / perimeter
    cs = surface_concentration(area, perimeter, phi, Bi, K)
    return float(eta_internal(cs, L, phi, K) * rate(cs, K))


def profile(area, perimeter, phi, Bi, K, d):
    """Slab profile c(d) at wall distance d; constant beyond the mid-plane d = L."""
    L = area / perimeter
    cs = surface_concentration(area, perimeter, phi, Bi, K)
    phi_e = generalized_modulus(cs, L, phi, K) / L
    x = np.maximum(L - np.asarray(d), 0.0)       # distance from the mid-plane
    return cs * np.cosh(phi_e * x) / np.cosh(phi_e * L)
