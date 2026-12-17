"""Triangle meshes of a pellet cross-section (meshpy / Shewchuk's Triangle), and
the mesh quality check.

The surface is sampled at spacing h_wall. Inside, the target edge length grows
linearly with the wall distance d, from h_wall at d = 0 to h_core at
d = grading_length. No Steiner points are added on the surface, so the first
n_surface mesh nodes are the surface samples, in order.
"""
import numpy as np
from meshpy import triangle as tri
from shapely.geometry import Polygon

SQRT3_4 = np.sqrt(3.0) / 4.0


def _sample_rings(poly, h_wall):
    pts, facets, ring_id = [], [], []
    for k, ring in enumerate([poly.exterior] + list(poly.interiors)):
        n = max(int(np.ceil(ring.length / h_wall)), 16)
        s = np.linspace(0.0, ring.length, n, endpoint=False)
        P = np.array([ring.interpolate(si).coords[0] for si in s])
        base = len(pts)
        pts.extend(P.tolist())
        facets.extend([(base + i, base + (i + 1) % n) for i in range(n)])
        ring_id.extend([k] * n)   # 0 = outer surface, 1.. = hole surfaces
    return np.array(pts), facets, np.array(ring_id)


def mesh_polygon(poly, h_wall, h_core, grading_length, min_angle_deg):
    surf, facets, ring_id = _sample_rings(poly, h_wall)
    info = tri.MeshInfo()
    info.set_points(surf.tolist())
    info.set_facets(facets)
    if len(poly.interiors):
        info.set_holes([Polygon(r).representative_point().coords[0] for r in poly.interiors])

    def needs_refinement(vertices, area):
        c = np.mean(np.asarray(vertices), axis=0)
        d = np.sqrt(np.min(np.sum((surf - c) ** 2, axis=1)))
        h = h_wall + (h_core - h_wall) * min(d / grading_length, 1.0)
        return bool(area > SQRT3_4 * h * h)

    m = tri.build(info, refinement_func=needs_refinement, min_angle=min_angle_deg,
                  allow_boundary_steiner=False)
    p = np.array(m.points, dtype=float)
    t = np.array(m.elements, dtype=np.int64)
    if not np.allclose(p[: len(surf)], surf):
        raise RuntimeError("Triangle changed the surface points")
    # orient all triangles counter-clockwise
    d1, d2 = p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]
    cw = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0] < 0
    t[cw] = t[cw][:, [0, 2, 1]]
    return dict(p=p, t=t, n_surface=len(surf), ring_id=ring_id)


def boundary_edges(t):
    """Edges that belong to exactly one triangle."""
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    return u[cnt == 1]


def unique_edges(t):
    e = np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), axis=1)
    return np.unique(e, axis=0)


def quality(mesh, poly=None):
    """Element quality metrics of a triangle mesh."""
    p, t = mesh["p"], mesh["t"]
    x0, x1, x2 = p[t[:, 0]], p[t[:, 1]], p[t[:, 2]]
    a = np.linalg.norm(x1 - x2, axis=1)
    b = np.linalg.norm(x2 - x0, axis=1)
    c = np.linalg.norm(x0 - x1, axis=1)
    d1, d2 = x1 - x0, x2 - x0
    area = 0.5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
    ang = np.degrees(np.stack([
        np.arccos(np.clip((b**2 + c**2 - a**2) / (2 * b * c), -1, 1)),
        np.arccos(np.clip((a**2 + c**2 - b**2) / (2 * a * c), -1, 1)),
        np.arccos(np.clip((a**2 + b**2 - c**2) / (2 * a * b), -1, 1))], axis=1))
    circum = a * b * c / (4.0 * area)
    inr = 2.0 * area / (a + b + c)
    aspect = circum / (2.0 * inr)
    be = boundary_edges(t)
    q = dict(
        n_nodes=int(len(p)), n_elements=int(len(t)), n_surface_nodes=int(mesh["n_surface"]),
        n_boundary_edges=int(len(be)),
        min_angle_deg=float(ang.min()), max_angle_deg=float(ang.max()),
        frac_min_angle_below_25=float(np.mean(ang.min(axis=1) < 25.0)),
        max_aspect_ratio=float(aspect.max()), mean_aspect_ratio=float(aspect.mean()),
        min_edge=float(min(a.min(), b.min(), c.min())), max_edge=float(max(a.max(), b.max(), c.max())),
        min_area=float(area.min()), negative_or_zero_area=int(np.sum(area <= 0)),
        mesh_area=float(area.sum()),
        # every surface sample must be a boundary node, and nothing else
        boundary_nodes_ok=bool(np.array_equal(np.unique(be), np.arange(mesh["n_surface"]))),
    )
    if poly is not None:
        q["area_rel_error_vs_exact_shape"] = float(abs(q["mesh_area"] - poly.area) / poly.area)
    return q


def passes(q, mcfg):
    return (q["min_angle_deg"] >= mcfg.check_min_angle_deg
            and q["max_aspect_ratio"] <= mcfg.check_max_aspect_ratio
            and q["negative_or_zero_area"] == 0 and q["boundary_nodes_ok"])
