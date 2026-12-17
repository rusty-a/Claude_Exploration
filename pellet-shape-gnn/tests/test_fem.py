"""Fast checks of the data pipeline (no torch needed). Run: pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from pellet import load_config  # noqa: E402
from pellet.baseline import eta_aris_bischoff  # noqa: E402
from pellet.fem import assemble, effectiveness, l2_rel, solve  # noqa: E402
from pellet.geometry import _disk, sample_shape  # noqa: E402
from pellet.kinetics import rate, rate_dc, rate_integral  # noqa: E402
from pellet.mesh import mesh_polygon, passes, quality  # noqa: E402
from verify_solver import exact_cylinder, exact_ring  # noqa: E402


@pytest.mark.parametrize("K", [0.0, 0.5, 2.0, 8.0])
def test_kinetics(K):
    assert rate(1.0, K) == pytest.approx(1.0)
    c = 0.37
    assert rate_dc(c, K) == pytest.approx((rate(c + 1e-6, K) - rate(c - 1e-6, K)) / 2e-6, rel=1e-6)
    assert rate_integral(c, K) == pytest.approx(quad(lambda x: rate(x, K), 0, c)[0], rel=1e-8)
    for c in (1e-9, 4e-4, 6e-4):   # both sides of the switch to the series
        assert rate_integral(c, K) == pytest.approx(quad(lambda x: rate(x, K), 0, c, epsabs=0)[0], rel=1e-7)


@pytest.mark.parametrize("phi,Bi", [(1.0, 5.0), (5.0, 200.0)])
def test_cylinder_and_ring_against_bessel(phi, Bi):
    for hole in (0.0, 0.3):
        poly = _disk(0, 0, 1.0, 256)
        if hole:
            poly = poly.difference(_disk(0, 0, hole, 256))
        m = mesh_polygon(poly, 0.04, 0.04, 1.0, 28.0)
        assert passes(quality(m, poly), load_config().mesh)
        S = assemble(m["p"], m["t"])
        c, info = solve(S, phi, Bi, 0.0)
        r = np.linalg.norm(m["p"], axis=1)
        ce, eta = exact_ring(r, hole, phi, Bi) if hole else exact_cylinder(r, phi, Bi)
        # h = 0.04 uniform: errors from results/verification.json are about 1e-3 to 3e-3
        assert l2_rel(S, c, ce) < 5e-3
        assert effectiveness(S, c, 0.0) == pytest.approx(eta, rel=5e-3)


def test_newton_converges_and_is_unique_for_lh():
    cfg = load_config()
    poly, _ = sample_shape("quadrilobe", np.random.default_rng(1), cfg.geometry)
    m = mesh_polygon(poly, cfg.mesh.h_wall, cfg.mesh.h_core, cfg.mesh.grading_length, cfg.mesh.min_angle_deg)
    S = assemble(m["p"], m["t"])
    c1, i1 = solve(S, 5.0, 20.0, 2.0)
    c0, i0 = solve(S, 5.0, 20.0, 2.0, c0=np.zeros(S["n"]))
    assert i1["converged"] and i0["converged"]
    assert np.max(np.abs(c1 - c0)) < 1e-8


def test_baseline_limits():
    # small phi: eta -> 1; first order, slab-like large phi: eta -> 1/Phi
    a, p = np.pi, 2 * np.pi
    assert eta_aris_bischoff(a, p, 0.01, 1e6, 0.0) == pytest.approx(1.0, abs=1e-4)
    phi = 400.0
    assert eta_aris_bischoff(a, p, phi, 1e9, 0.0) == pytest.approx(1.0 / (0.5 * phi), rel=1e-3)
