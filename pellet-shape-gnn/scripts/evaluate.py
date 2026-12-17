"""Evaluate the trained surrogates and the textbook baseline.

    python scripts/evaluate.py

Groups: test (in-range shape families, new shapes and conditions) and the
two unseen families. Metrics per sample:
  field_l2     relative L2 error of c (lumped-mass weight)
  eta_rel_err  |eta_pred - eta_FEM| / eta_FEM, eta_pred from the predicted field
The baseline (Aris + Bischoff + film) predicts eta only.

Speed: FEM assembly + solve against model forward pass, one sample at a
time, 1 thread. Both need the same mesh, so meshing is left out of both.

Writes results/summary.json, results/summary.md, results/per_sample.csv,
results/predictions.pkl (fields for the plots).
"""
import csv
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pellet import ROOT, load_config  # noqa: E402
from pellet.model import forward, predict  # noqa: E402  (imports compat first)

import numpy as np  # noqa: E402
import physicsnemo  # noqa: E402
import torch  # noqa: E402

from pellet.baseline import eta_aris_bischoff  # noqa: E402
from pellet.fem import assemble, solve  # noqa: E402
from pellet.graph import to_graph  # noqa: E402

MODELS = ["mgn", "mgn_seed1", "mgn_prior", "mgn_no_wall", "mlp", "mlp_prior"]
LABEL = {"mgn": "MeshGraphNet", "mgn_seed1": "MeshGraphNet, seed 1", "mgn_prior": "MeshGraphNet + textbook profile",
         "mgn_no_wall": "MeshGraphNet, no wall distance",
         "mlp": "pointwise MLP", "mlp_prior": "pointwise MLP + textbook profile",
         "baseline": "Aris-Bischoff formula", "switch": "switch: MeshGraphNet below phi*, formula above"}


def stats_block(x):
    x = np.asarray(x)
    return dict(mean=float(x.mean()), median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()))


def main():
    cfg = load_config(sys.argv[1:])
    torch.set_num_threads(1)
    data_dir = ROOT / cfg.data.out_dir
    sets = {k: pickle.load(open(data_dir / f"{k}.pkl", "rb")) for k in ("test", "unseen")}
    samples = sets["test"] + sets["unseen"]
    group = [("test" if s["split"] == "test" else "unseen") + ":" + s["family"] for s in samples]

    rows = [dict(split=s["split"], idx=s["idx"], family=s["family"], n_holes=s["shape"]["n_holes"],
                 phi=s["phi"], Bi=s["Bi"], K=s["K"], n_nodes=len(s["p"]), eta_fem=s["eta"],
                 fem_seconds=s["fem_seconds"]) for s in samples]
    for r, s in zip(rows, samples):
        r["eta_baseline"] = eta_aris_bischoff(s["area"], s["perimeter"], s["phi"], s["Bi"], s["K"])
        r["eta_rel_err_baseline"] = abs(r["eta_baseline"] - s["eta"]) / s["eta"]

    preds, timing = {}, {}
    for tag in MODELS:
        ck = ROOT / cfg.train.out_dir / f"{tag}.mdlus"
        if not ck.exists() or not (ROOT / cfg.train.out_dir / f"{tag}_stats.json").exists():
            print(f"skip {tag}: no checkpoint")
            continue
        st = json.loads((ROOT / cfg.train.out_dir / f"{tag}_stats.json").read_text())
        model = physicsnemo.Module.from_checkpoint(str(ck))
        graphs = [to_graph(s, st) for s in samples]
        out = predict(model, graphs)
        preds[tag] = out["c_pred"]
        for i, r in enumerate(rows):
            r[f"field_l2_{tag}"] = float(out["field_l2"][i])
            r[f"eta_{tag}"] = float(out["eta_pred"][i])
            r[f"eta_rel_err_{tag}"] = abs(out["eta_pred"][i] - samples[i]["eta"]) / samples[i]["eta"]
            assert abs(out["eta_true"][i] - samples[i]["eta"]) < 1e-9
        # speed, one sample at a time
        model.eval()
        t_fwd, t_feat = [], []
        with torch.no_grad():
            for s in samples[:40]:
                t0 = time.perf_counter()
                g = to_graph(s, st)
                g.batch = torch.zeros(g.num_nodes, dtype=torch.long)
                t1 = time.perf_counter()
                forward(model, g)
                t2 = time.perf_counter()
                t_feat.append(t1 - t0)
                t_fwd.append(t2 - t1)
        timing[tag] = dict(forward_s_median=float(np.median(t_fwd)), features_s_median=float(np.median(t_feat)))

    # Switch rule: the formula for phi >= phi*, the MeshGraphNet below. phi is known before any run.
    # phi* is chosen on the validation set only.
    switch = None
    if "mgn" in preds:
        val = pickle.load(open(data_dir / "val.pkl", "rb"))
        st = json.loads((ROOT / cfg.train.out_dir / "mgn_stats.json").read_text())
        vout = predict(physicsnemo.Module.from_checkpoint(str(ROOT / cfg.train.out_dir / "mgn.mdlus")),
                       [to_graph(s, st) for s in val])
        vphi = np.array([s["phi"] for s in val])
        veta = np.array([s["eta"] for s in val])
        e_m = np.abs(vout["eta_pred"] - veta) / veta
        e_f = np.array([abs(eta_aris_bischoff(s["area"], s["perimeter"], s["phi"], s["Bi"], s["K"]) - s["eta"]) / s["eta"]
                        for s in val])
        cands = np.geomspace(0.3, 15.0, 41)
        score = [np.mean(np.where(vphi >= c, e_f, e_m)) for c in cands]
        phi_star = float(cands[int(np.argmin(score))])
        switch = dict(phi_star=phi_star, val_eta_rel_err_mean=float(min(score)),
                      val_formula=float(e_f.mean()), val_mgn=float(e_m.mean()))
        for r in rows:
            src = "baseline" if r["phi"] >= phi_star else "mgn"
            r["eta_switch"] = r["eta_baseline"] if src == "baseline" else r["eta_mgn"]
            r["eta_rel_err_switch"] = r[f"eta_rel_err_{src}"]
        preds_switch = True
    else:
        preds_switch = False

    # FEM speed: re-time 40 samples in this process (1 thread), assembly + solve
    t_fem = []
    for s in samples[:40]:
        t0 = time.perf_counter()
        S = assemble(s["p"], s["t"].astype(np.int64))
        solve(S, s["phi"], s["Bi"], s["K"], tol=cfg.solver.newton_tol, max_iter=cfg.solver.newton_max_iter)
        t_fem.append(time.perf_counter() - t0)
    timing["fem"] = dict(assemble_and_solve_s_median=float(np.median(t_fem)))
    t_formula = []
    for s in samples[:40]:
        t0 = time.perf_counter()
        eta_aris_bischoff(s["area"], s["perimeter"], s["phi"], s["Bi"], s["K"])
        t_formula.append(time.perf_counter() - t0)
    timing["formula"] = dict(s_median=float(np.median(t_formula)))

    # summary by group
    groups = ["test:all"] + sorted(set(group))
    summary = dict(n_samples={g: (len(sets["test"]) if g == "test:all" else group.count(g)) for g in groups},
                   timing=timing, switch=switch, groups={})
    tags = [t for t in MODELS if t in preds]
    for g in groups:
        idx = [i for i, gg in enumerate(group) if (g == "test:all" and gg.startswith("test")) or gg == g]
        blk = {"baseline": dict(eta_rel_err=stats_block([rows[i]["eta_rel_err_baseline"] for i in idx]))}
        if preds_switch:
            blk["switch"] = dict(eta_rel_err=stats_block([rows[i]["eta_rel_err_switch"] for i in idx]))
        for t in tags:
            blk[t] = dict(field_l2=stats_block([rows[i][f"field_l2_{t}"] for i in idx]),
                          eta_rel_err=stats_block([rows[i][f"eta_rel_err_{t}"] for i in idx]))
        summary["groups"][g] = blk

    # eta error by phi bin (test + unseen)
    edges = np.array([0.3, 1.0, 3.0, 8.0, 15.0])
    phis = np.array([r["phi"] for r in rows])
    by_phi = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        idx = np.where((phis >= lo) & (phis < hi))[0]
        e = dict(phi_lo=float(lo), phi_hi=float(hi), n=int(len(idx)),
                 baseline=float(np.mean([rows[i]["eta_rel_err_baseline"] for i in idx])))
        if preds_switch:
            e["switch"] = float(np.mean([rows[i]["eta_rel_err_switch"] for i in idx]))
        for t in tags:
            e[t] = float(np.mean([rows[i][f"eta_rel_err_{t}"] for i in idx]))
            e[f"{t}_field"] = float(np.mean([rows[i][f"field_l2_{t}"] for i in idx]))
        by_phi.append(e)
    summary["eta_rel_err_mean_by_phi"] = by_phi

    rdir = ROOT / "results"
    (rdir / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(rdir / "per_sample.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(rdir / "predictions.pkl", "wb") as f:
        pickle.dump(dict(preds=preds, rows=rows), f, protocol=5)

    # markdown table
    lines = ["| group | n | method | field L2 mean | field L2 p90 | eta error mean | eta error p90 | eta error max |",
             "|---|---|---|---|---|---|---|---|"]
    ext = ["baseline"] + (["switch"] if preds_switch else []) + tags
    for g in groups:
        for t in ext:
            b = summary["groups"][g][t]
            fl = b.get("field_l2")
            lines.append(f"| {g} | {summary['n_samples'][g]} | {LABEL[t]} | "
                         + (f"{fl['mean']:.4f} | {fl['p90']:.4f}" if fl else "n/a | n/a")
                         + f" | {b['eta_rel_err']['mean']:.4f} | {b['eta_rel_err']['p90']:.4f} | {b['eta_rel_err']['max']:.4f} |")
    lines += ["", "| phi range | n | " + " | ".join(LABEL[t] for t in ext) + " |",
              "|---|---|" + "---|" * len(ext)]
    for e in by_phi:
        lines.append(f"| {e['phi_lo']:g} to {e['phi_hi']:g} | {e['n']} | "
                     + " | ".join(f"{e[t]:.4f}" for t in ext) + " |")
    if switch:
        lines += ["", f"Switch rule: phi* = {switch['phi_star']:.2f}, chosen on the validation set "
                      f"(validation eta error: switch {switch['val_eta_rel_err_mean']:.4f}, "
                      f"formula {switch['val_formula']:.4f}, MeshGraphNet {switch['val_mgn']:.4f})."]
    lines += ["", "Timing, one sample, 1 thread (median of 40): "
              + ", ".join(f"{k}: {json.dumps(v)}" for k, v in timing.items())]
    (rdir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
