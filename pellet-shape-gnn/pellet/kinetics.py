"""Langmuir-Hinshelwood kinetics, normalized so that r(1) = 1.

    r(c) = (1 + K)^2 c / (1 + K c)^2

c is the concentration divided by the bulk concentration c_b, and K is the
adsorption constant times c_b. K = 0 gives first-order kinetics, r = c.
For K > 1 the rate has a maximum at c = 1/K (self-inhibition).
"""
import numpy as np


def rate(c, K):
    return (1.0 + K) ** 2 * c / (1.0 + K * c) ** 2


def rate_dc(c, K):
    """dr/dc."""
    return (1.0 + K) ** 2 * (1.0 - K * c) / (1.0 + K * c) ** 3


def rate_integral(c, K):
    """Integral of r from 0 to c (used by the Bischoff generalized modulus)."""
    c = np.asarray(c, dtype=float)
    kc = K * c
    # series for small K c: the closed form loses all digits by cancellation there
    series = c**2 / 2.0 - 2.0 * K * c**3 / 3.0 + 3.0 * K**2 * c**4 / 4.0 - 4.0 * K**3 * c**5 / 5.0
    u = 1.0 + kc
    with np.errstate(divide="ignore", invalid="ignore"):
        closed = (np.log(u) + 1.0 / u - 1.0) / K**2
    return (1.0 + K) ** 2 * np.where(kc < 1e-3, series, closed)
