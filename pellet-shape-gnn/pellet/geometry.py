"""Cross-sections of catalyst extrudates, scaled to a circumscribed radius of 1.

Families
--------
cylinder            disk, with a central hole (ring) at `hole_probability`
trilobe, quadrilobe n lobes + a core disk, with a central hole at `hole_probability`
pentalobe           5 lobes (unseen in training)
trilobe_lobe_holes  trilobe with one hole in each lobe (unseen: new hole topology)

A lobed shape is the union of n lobe disks of radius rho, centred at distance
1 - rho from the axis, and a core disk of radius f (1 - rho). The core keeps
the shape connected; f sets the depth of the valleys between the lobes.
"""
import numpy as np
from shapely.geometry import Point
from shapely.ops import unary_union

N_LOBES = {"trilobe": 3, "quadrilobe": 4, "pentalobe": 5, "trilobe_lobe_holes": 3}


def _disk(x, y, r, qs):
    return Point(x, y).buffer(r, quad_segs=qs)


def lobed(n, rho, core_frac, rot, qs, central_hole=0.0, lobe_hole=0.0):
    a = rot + 2.0 * np.pi * np.arange(n) / n
    cx, cy = (1.0 - rho) * np.cos(a), (1.0 - rho) * np.sin(a)
    shape = unary_union([_disk(x, y, rho, qs) for x, y in zip(cx, cy)]
                        + [_disk(0.0, 0.0, core_frac * (1.0 - rho), qs)])
    if central_hole > 0:
        shape = shape.difference(_disk(0.0, 0.0, central_hole, qs))
    if lobe_hole > 0:
        shape = shape.difference(unary_union([_disk(x, y, lobe_hole, qs) for x, y in zip(cx, cy)]))
    return shape


def sample_shape(family, rng, g):
    """Return (shapely Polygon, dict of shape parameters)."""
    qs = int(g.circle_quad_segs)
    u = lambda lo_hi: float(rng.uniform(*lo_hi))
    if family == "cylinder":
        hole = u(g.ring_hole_radius) if rng.random() < g.hole_probability else 0.0
        poly = _disk(0.0, 0.0, 1.0, qs)
        if hole > 0:
            poly = poly.difference(_disk(0.0, 0.0, hole, qs))
        params = dict(n_lobes=1, lobe_radius=1.0, core_fraction=0.0, central_hole=hole, lobe_hole=0.0, rotation=0.0)
    else:
        n = N_LOBES[family]
        rho = u(g.lobe_radius["trilobe" if family == "trilobe_lobe_holes" else family])
        f = u(g.core_fraction)
        rot = float(rng.uniform(0.0, 2.0 * np.pi / n))
        core_r = f * (1.0 - rho)
        central, lobe_h = 0.0, 0.0
        if family == "trilobe_lobe_holes":
            lobe_h = min(u(g.lobe_hole_radius), rho - g.hole_wall_min)
        elif rng.random() < g.hole_probability:
            central = min(u(g.central_hole_radius), core_r - g.hole_wall_min)
        poly = lobed(n, rho, f, rot, qs, central, lobe_h)
        params = dict(n_lobes=n, lobe_radius=rho, core_fraction=f, central_hole=central, lobe_hole=lobe_h, rotation=rot)
    if poly.geom_type != "Polygon":
        raise ValueError(f"{family}: shape is not one connected polygon ({poly.geom_type})")
    params.update(family=family, area=poly.area, perimeter=poly.length, n_holes=len(poly.interiors))
    return poly, params
