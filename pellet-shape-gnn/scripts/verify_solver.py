"""Verify the FEM solver before it makes any training data.

1. Cylinder and ring, first-order kinetics, Robin condition on every surface:
   compare with the exact Bessel-function solutions on a sequence of uniform
   meshes (grid convergence, observed order).
2. The production mesh (graded, conf/config.yaml: mesh) on the same cases:
   this is the error of the training data.
3. Langmuir-Hinshelwood kinetics on a trilobe: self-convergence of eta.
4. Uniqueness: solve from c = 1 and from c = 0 over a (K, phi) grid.

Writes results/verification.json and results/mesh_quality_verification.csv.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import iv, kv

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pellet import ROOT, load_config  # noqa: E402
from pellet.fem import assemble, effectiveness, l2_rel, solve  # noqa: E402
from pellet.geometry import _disk, lobed  # noqa: E402
from pellet.mesh import mesh_polygon, passes, quality  # noqa: E402


def exact_cylinder(r, phi, Bi):
    den = iv(0, phi) + (phi / Bi) * iv(1, phi)
    c = iv(0, phi * r) / den
    eta = 2.0 * iv(1, phi) / (phi * den)
    return c, eta


def exact_ring(r, a, phi, Bi):
    """c = A I0(phi r) + B K0(phi r), Robin at r = a (normal -r) and r = 1 (normal +r)."""
    M = np.array([
        [phi * iv(1, phi) + Bi * iv(0, phi), -phi * kv(1, phi) + Bi * kv(0, phi)],
        [phi * iv(1, phi * a) - Bi * iv(0, phi * a), -phi * kv(1, phi * a) - Bi * kv(0, phi * a)]])
    A, B = np.linalg.solve(M, [Bi, -Bi])
    c = A * iv(0, phi * r) + B * kv(0, phi * r)
    integral = (A * (iv(1, phi) - a * iv(1, phi * a)) + B * (a * kv(1, phi * a) - kv(1, phi))) / phi
    return c, 2.0 * integral / (1.0 - a * a)


def main():
    cfg = load_config(sys.argv[1:])
    v, mc = cfg.verification, cfg.mesh
    qs = int(cfg.geometry.circle_quad_segs)
    shapes = {
        "cylinder": _disk(0, 0, 1.0, qs),
        "ring": _disk(0, 0, 1.0, qs).difference(_disk(0, 0, v.ring_hole, qs)),
    }
    out = dict(analytic=[], production_mesh=[], lh_self_convergence=[], uniqueness=[])
    qrows = []

    def record_quality(name, h, m, poly):
        q = quality(m, poly)
        qrows.append(dict(case=name, h_wall=h, passes=passes(q, mc), **q))

    # 1 + 2: analytic cases
    for name, poly in shapes.items():
        meshes = [("uniform", h, mesh_polygon(poly, h, h, 1.0, mc.min_angle_deg)) for h in v.h_wall_list]
        meshes.append(("production", mc.h_wall, mesh_polygon(poly, mc.h_wall, mc.h_core, mc.grading_length, mc.min_angle_deg)))
        for kind, h, m in meshes:
            record_quality(f"{name}_{kind}", h, m, poly)
            S = assemble(m["p"], m["t"])
            r = np.linalg.norm(m["p"], axis=1)
            for phi in v.phi_list:
                for Bi in v.bi_list:
                    c, info = solve(S, phi, Bi, 0.0)
                    ce, eta_e = exact_cylinder(r, phi, Bi) if name == "cylinder" else exact_ring(r, v.ring_hole, phi, Bi)
                    row = dict(shape=name, mesh=kind, h_wall=h, n_nodes=S["n"], phi=phi, Bi=Bi,
                               field_l2_rel=l2_rel(S, c, ce), field_max_abs=float(np.abs(c - ce).max()),
                               eta=effectiveness(S, c, 0.0), eta_exact=float(eta_e))
                    row["eta_rel_err"] = abs(row["eta"] - row["eta_exact"]) / row["eta_exact"]
                    out["analytic" if kind == "uniform" else "production_mesh"].append(row)

    # observed order between the two finest uniform meshes
    orders = []
    for name in shapes:
        for phi in v.phi_list:
            for Bi in v.bi_list:
                rows = [x for x in out["analytic"] if x["shape"] == name and x["phi"] == phi and x["Bi"] == Bi]
                e = np.array([x["field_l2_rel"] for x in rows])
                h = np.array([x["h_wall"] for x in rows])
                orders.append(dict(shape=name, phi=phi, Bi=Bi,
                                   order_finest_pair=float(np.log(e[-2] / e[-1]) / np.log(h[-2] / h[-1]))))
    out["observed_order"] = orders

    # 3: LH kinetics on a trilobe, self-convergence (finest uniform mesh is the reference)
    tri_poly = lobed(3, 0.45, 0.9, 0.0, qs, central_hole=0.15)
    K = float(cfg.physics.k_range[1])
    res = {}
    for h in v.h_wall_list:
        m = mesh_polygon(tri_poly, h, h, 1.0, mc.min_angle_deg)
        record_quality("trilobe_uniform", h, m, tri_poly)
        S = assemble(m["p"], m["t"])
        for phi in v.phi_list:
            c, info = solve(S, phi, 200.0, K, tol=cfg.solver.newton_tol, max_iter=cfg.solver.newton_max_iter)
            res[(h, phi)] = (effectiveness(S, c, K), info["converged"])
    m = mesh_polygon(tri_poly, mc.h_wall, mc.h_core, mc.grading_length, mc.min_angle_deg)
    record_quality("trilobe_production", mc.h_wall, m, tri_poly)
    S = assemble(m["p"], m["t"])
    for phi in v.phi_list:
        ref = res[(v.h_wall_list[-1], phi)][0]
        for h in v.h_wall_list:
            eta, conv = res[(h, phi)]
            out["lh_self_convergence"].append(dict(mesh="uniform", h_wall=h, phi=phi, K=K, eta=eta,
                                                   converged=conv, eta_rel_diff_vs_finest=abs(eta - ref) / ref))
        c, info = solve(S, phi, 200.0, K)
        eta = effectiveness(S, c, K)
        out["lh_self_convergence"].append(dict(mesh="production", h_wall=mc.h_wall, n_nodes=S["n"], phi=phi, K=K,
                                               eta=eta, converged=info["converged"],
                                               eta_rel_diff_vs_finest=abs(eta - ref) / ref))

    # 4: uniqueness, cylinder and trilobe, production mesh, Bi at the top of the range
    for name, poly in [("cylinder", shapes["cylinder"]), ("trilobe", tri_poly)]:
        m = mesh_polygon(poly, mc.h_wall, mc.h_core, mc.grading_length, mc.min_angle_deg)
        S = assemble(m["p"], m["t"])
        for K in v.k_scan:
            for phi in v.phi_scan:
                Bi = float(cfg.physics.bi_range[1])
                c1, i1 = solve(S, phi, Bi, K, c0=np.ones(S["n"]), max_iter=200)
                c0, i0 = solve(S, phi, Bi, K, c0=np.zeros(S["n"]), max_iter=200)
                out["uniqueness"].append(dict(shape=name, K=K, phi=phi, Bi=Bi, converged=bool(i1["converged"] and i0["converged"]),
                                              max_diff=float(np.abs(c1 - c0).max()),
                                              eta_from_1=effectiveness(S, c1, K), eta_from_0=effectiveness(S, c0, K)))

    rdir = ROOT / "results"
    rdir.mkdir(exist_ok=True)
    (rdir / "verification.json").write_text(json.dumps(out, indent=1))
    with open(rdir / "mesh_quality_verification.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(qrows[0].keys()))
        w.writeheader()
        w.writerows(qrows)

    # short report
    print("analytic cases, finest uniform mesh and production mesh:")
    for x in out["analytic"] + out["production_mesh"]:
        if x["h_wall"] in (v.h_wall_list[-1],) or x["mesh"] == "production":
            print(f"  {x['shape']:8s} {x['mesh']:10s} h={x['h_wall']:.3f} N={x['n_nodes']:6d} phi={x['phi']:5.1f} Bi={x['Bi']:6.1f} "
                  f"field L2 {x['field_l2_rel']:.2e} eta err {x['eta_rel_err']:.2e}")
    print("observed order (field L2):", ", ".join(f"{o['order_finest_pair']:.2f}" for o in orders))
    print("LH self-convergence:")
    for x in out["lh_self_convergence"]:
        print(f"  {x['mesh']:10s} h={x['h_wall']:.3f} phi={x['phi']:5.1f} eta={x['eta']:.5f} diff {x['eta_rel_diff_vs_finest']:.2e} conv={x['converged']}")
    bad = [u for u in out["uniqueness"] if u["max_diff"] > cfg.solver.uniqueness_tol or not u["converged"]]
    print(f"uniqueness: {len(out['uniqueness']) - len(bad)}/{len(out['uniqueness'])} cases unique")
    for u in bad:
        print(f"  NOT unique / not converged: {u['shape']} K={u['K']} phi={u['phi']} diff={u['max_diff']:.3e} "
              f"eta {u['eta_from_1']:.4f} vs {u['eta_from_0']:.4f}")
    print("mesh quality: all pass =", all(r["passes"] for r in qrows))


if __name__ == "__main__":
    main()
