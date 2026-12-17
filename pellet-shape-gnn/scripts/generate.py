"""Make the data set: random pellet shapes and conditions, one FEM solve each.

Splits (sizes in conf/config.yaml: data):
  train, val, test  shapes from geometry.train_families
  unseen            shapes from geometry.unseen_families (never used in training)

Every mesh goes through the quality check (conf/config.yaml: mesh.check_*).
A mesh that fails is rejected and a new shape is drawn.

Writes data/<split>.pkl, results/mesh_quality_dataset.csv and
results/mesh_quality_summary.json.
"""
import csv
import json
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pellet import ROOT, load_config  # noqa: E402
from pellet.fem import assemble, effectiveness, solve  # noqa: E402
from pellet.geometry import sample_shape  # noqa: E402
from pellet.mesh import mesh_polygon, passes, quality  # noqa: E402

SPLITS = {"train": 0, "val": 1, "test": 2, "unseen": 3}


def wall_distance(p, n_surface, ring_id):
    """Distance from every node to the meshed surface (all rings)."""
    rings = []
    for k in np.unique(ring_id):
        s = p[:n_surface][ring_id == k]
        rings.append(LineString(np.vstack([s, s[:1]])))
    return shapely.distance(shapely.points(p), shapely.MultiLineString(rings))


def make_sample(args):
    cfg, split, idx, family = args
    rng = np.random.default_rng([cfg.seed, SPLITS[split], idx])
    ph = cfg.physics
    rejected = 0
    while True:
        poly, prm = sample_shape(family, rng, cfg.geometry)
        m = mesh_polygon(poly, cfg.mesh.h_wall, cfg.mesh.h_core, cfg.mesh.grading_length, cfg.mesh.min_angle_deg)
        q = quality(m, poly)
        if passes(q, cfg.mesh):
            break
        rejected += 1
    phi = float(np.exp(rng.uniform(*np.log(ph.phi_range))))
    Bi = float(np.exp(rng.uniform(*np.log(ph.bi_range))))
    K = float(rng.uniform(*ph.k_range))
    S = assemble(m["p"], m["t"])
    c, info = solve(S, phi, Bi, K, tol=cfg.solver.newton_tol, max_iter=cfg.solver.newton_max_iter)
    if not info["converged"]:
        raise RuntimeError(f"{split} {idx}: solver did not converge")
    # uniqueness: a second start value must give the same field
    c0, info0 = solve(S, phi, Bi, K, c0=np.zeros(S["n"]), tol=cfg.solver.newton_tol, max_iter=cfg.solver.newton_max_iter)
    unique = bool(info0["converged"] and np.max(np.abs(c - c0)) < cfg.solver.uniqueness_tol)
    t0 = time.perf_counter()
    S2 = assemble(m["p"], m["t"])
    c2, _ = solve(S2, phi, Bi, K, tol=cfg.solver.newton_tol, max_iter=cfg.solver.newton_max_iter)
    fem_seconds = time.perf_counter() - t0   # assembly + solve, timed in a second, clean call
    # surface length of the meshed polygon, ring by ring
    be_len = 0.0
    for k in np.unique(m["ring_id"]):
        s = m["p"][: m["n_surface"]][m["ring_id"] == k]
        be_len += float(np.sum(np.linalg.norm(np.roll(s, -1, axis=0) - s, axis=1)))
    return dict(
        split=split, idx=idx, family=family, shape=prm, phi=phi, Bi=Bi, K=K,
        p=m["p"].astype(np.float64), t=m["t"].astype(np.int32), n_surface=m["n_surface"], ring_id=m["ring_id"],
        wall_dist=wall_distance(m["p"], m["n_surface"], m["ring_id"]),
        c=c, ml=S["ml"], area=S["area"], perimeter=be_len, eta=effectiveness(S, c, K),
        newton_iterations=info["iterations"], unique=unique, fem_seconds=fem_seconds,
        mesh_quality=q, rejected_meshes=rejected)


def main():
    cfg = load_config(sys.argv[1:])
    d = cfg.data
    g = cfg.geometry
    jobs = {}
    w = np.array(g.family_weights, dtype=float)
    fam_rng = np.random.default_rng([cfg.seed, 99])
    for split, n in [("train", d.n_train), ("val", d.n_val), ("test", d.n_test)]:
        fams = fam_rng.choice(list(g.train_families), size=n, p=w / w.sum())
        jobs[split] = [(cfg, split, i, str(f)) for i, f in enumerate(fams)]
    jobs["unseen"] = [(cfg, "unseen", i, fam) for i, fam in
                      enumerate([f for f in g.unseen_families for _ in range(d.n_unseen_per_family)])]

    out_dir = ROOT / d.out_dir
    out_dir.mkdir(exist_ok=True)
    rows = []
    with Pool(2) as pool:
        for split, js in jobs.items():
            t0 = time.perf_counter()
            samples = pool.map(make_sample, js, chunksize=4)
            with open(out_dir / f"{split}.pkl", "wb") as f:
                pickle.dump(samples, f, protocol=5)
            for s in samples:
                rows.append(dict(split=split, idx=s["idx"], family=s["family"], rejected_meshes=s["rejected_meshes"], **s["mesh_quality"]))
            nn = [s["p"].shape[0] for s in samples]
            print(f"{split:6s} {len(samples):4d} samples, nodes {min(nn)}-{max(nn)} (mean {np.mean(nn):.0f}), "
                  f"unique {sum(s['unique'] for s in samples)}/{len(samples)}, "
                  f"eta {min(s['eta'] for s in samples):.3f}-{max(s['eta'] for s in samples):.3f}, "
                  f"{time.perf_counter() - t0:.0f} s")

    rdir = ROOT / "results"
    rdir.mkdir(exist_ok=True)
    with open(rdir / "mesh_quality_dataset.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    summary = dict(
        n_meshes=len(rows),
        n_rejected=int(sum(r["rejected_meshes"] for r in rows)),
        thresholds=dict(min_angle_deg=cfg.mesh.check_min_angle_deg, max_aspect_ratio=cfg.mesh.check_max_aspect_ratio),
        worst_min_angle_deg=min(r["min_angle_deg"] for r in rows),
        worst_max_angle_deg=max(r["max_angle_deg"] for r in rows),
        worst_aspect_ratio=max(r["max_aspect_ratio"] for r in rows),
        worst_area_rel_error_vs_exact_shape=max(r["area_rel_error_vs_exact_shape"] for r in rows),
        nodes_min=min(r["n_nodes"] for r in rows), nodes_max=max(r["n_nodes"] for r in rows),
        nodes_mean=float(np.mean([r["n_nodes"] for r in rows])),
        all_boundary_nodes_ok=all(r["boundary_nodes_ok"] for r in rows),
    )
    (rdir / "mesh_quality_summary.json").write_text(json.dumps(summary, indent=1))
    print("mesh quality:", json.dumps(summary))


if __name__ == "__main__":
    main()
