"""All figures.

    python scripts/plots.py            # everything (needs evaluate.py output)
    python scripts/plots.py schematic  # only docs/schematic.png
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.tri as mtri  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pellet import ROOT, load_config  # noqa: E402
from pellet.geometry import lobed  # noqa: E402

FIG = ROOT / "figures"
COL = {"mgn": "#1f5fa6", "mgn_seed1": "#9ecae1", "mgn_prior": "#17becf", "mgn_no_wall": "#d07a12", "mlp": "#6a3d9a",
       "mlp_prior": "#e377c2", "baseline": "#7f7f7f"}
LAB = {"mgn": "MeshGraphNet", "mgn_seed1": "MeshGraphNet, seed 1", "mgn_prior": "MeshGraphNet + textbook profile",
       "mgn_no_wall": "MeshGraphNet, no wall distance",
       "mlp": "pointwise MLP", "mlp_prior": "pointwise MLP + textbook profile",
       "baseline": "Aris-Bischoff formula"}


def schematic(cfg):
    qs = 64
    rho, f, hole = 0.45, 0.9, 0.15
    poly = lobed(3, rho, f, np.pi / 2, qs, central_hole=hole)
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ext = np.array(poly.exterior.coords)
    ax.fill(ext[:, 0], ext[:, 1], color="#dfe9f5", zorder=1)
    ax.plot(ext[:, 0], ext[:, 1], color="#1f5fa6", lw=2.5, zorder=3, label="outer surface (ring 0)")
    for r in poly.interiors:
        h = np.array(r.coords)
        ax.fill(h[:, 0], h[:, 1], color="white", zorder=2)
        ax.plot(h[:, 0], h[:, 1], color="#c0392b", lw=2.5, zorder=3, label="hole surface (ring 1..)")
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), "k--", lw=0.8, label="circumscribed circle, radius R = 1")
    ax.annotate("", xy=(np.cos(-0.35), np.sin(-0.35)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1))
    ax.text(0.45, -0.28, "R", fontsize=11)
    a = np.pi / 2
    cx, cy = (1 - rho) * np.cos(a), (1 - rho) * np.sin(a)
    ax.plot(cx, cy, "k.", ms=4)
    ax.annotate("", xy=(cx + rho, cy), xytext=(cx, cy), arrowprops=dict(arrowstyle="->", lw=1))
    ax.text(cx + 0.12, cy + 0.04, r"$\rho$ (lobe)", fontsize=10)
    ax.annotate("", xy=(hole * np.cos(2.4), hole * np.sin(2.4)), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=1))
    ax.text(-0.33, 0.02, "hole", fontsize=9)
    ax.annotate(r"$\Omega$:  $-\nabla^2 c + \phi^2\, r(c) = 0$", xy=(-0.55, -0.3), xytext=(-1.75, 0.75), fontsize=11,
                arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.annotate(r"$-\partial c/\partial n = Bi\,(c-1)$", xy=(0.39, 0.775), xytext=(0.75, 1.05), fontsize=10,
                color="#1f5fa6", arrowprops=dict(arrowstyle="->", color="#1f5fa6"))
    ax.annotate(r"$-\partial c/\partial n = Bi\,(c-1)$" + "\n(same Bi)", xy=(0.1, -0.11), xytext=(0.35, -0.95),
                fontsize=10, color="#c0392b", arrowprops=dict(arrowstyle="->", color="#c0392b"))
    ax.text(0.15, -1.25, "axial direction: not modelled\n(long extrudate, 2D cross-section)", fontsize=8)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[:3], l[:3], loc="lower left", fontsize=8, frameon=False, bbox_to_anchor=(0.0, -0.08))
    ax.set_aspect("equal")
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.75, 1.25)
    ax.axis("off")
    ax.set_title("Pellet cross-section and boundary conditions (trilobe with central hole)", fontsize=10)
    (ROOT / "docs").mkdir(exist_ok=True)
    fig.savefig(ROOT / "docs" / "schematic.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def verification():
    v = json.loads((ROOT / "results" / "verification.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, shape in zip(axs, ["cylinder", "ring"]):
        for phi, ls in zip(sorted({x["phi"] for x in v["analytic"]}), ["-", "--", ":"]):
            for Bi, mk in zip(sorted({x["Bi"] for x in v["analytic"]}), ["o", "s"]):
                rr = [x for x in v["analytic"] if x["shape"] == shape and x["phi"] == phi and x["Bi"] == Bi]
                ax.loglog([x["h_wall"] for x in rr], [x["field_l2_rel"] for x in rr], ls, marker=mk, ms=4,
                          label=f"phi={phi:g}, Bi={Bi:g}")
            pm = [x for x in v["production_mesh"] if x["shape"] == shape and x["phi"] == phi]
            ax.plot([pm[0]["h_wall"]] * len(pm), [x["field_l2_rel"] for x in pm], "k*", ms=8)
        h = np.array([0.01, 0.08])
        ax.loglog(h, 2e-1 * h**2 / 0.08**2 * 0.08**2 * 10, "k-", lw=0.6)
        ax.text(0.03, 3e-3, "slope 2", fontsize=8)
        ax.set_xlabel("edge length h (uniform mesh)")
        ax.set_title(f"{shape}: error against the exact solution", fontsize=9)
        ax.grid(alpha=0.3)
    axs[0].set_ylabel("relative L2 error of c")
    axs[1].legend(fontsize=7, frameon=False)
    axs[0].text(0.02, 0.02, "stars: production mesh (graded)", transform=axs[0].transAxes, fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "verification.png", dpi=150)
    plt.close(fig)


def training_curves():
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for tag in [t for t in LAB if t != "baseline"]:
        p = ROOT / "results" / f"train_log_{tag}.json"
        if not p.exists():
            continue
        lg = json.loads(p.read_text())
        ax.semilogy([r["epoch"] for r in lg["log"]], [r["val_field_l2_mean"] for r in lg["log"]], "-o", ms=3,
                    color=COL[tag], label=f"{LAB[tag]} ({lg['train_seconds'] / 60:.0f} min)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation: mean relative L2 error of c")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "training.png", dpi=150)
    plt.close(fig)


def eta_parity(P):
    rows = P["rows"]
    tags = [t for t in ["mgn", "baseline"] if t == "baseline" or t in P["preds"]]
    fig, axs = plt.subplots(1, len(tags), figsize=(4.2 * len(tags), 4))
    for ax, t in zip(np.atleast_1d(axs), tags):
        for split, mk in [("test", "o"), ("unseen", "^")]:
            rr = [r for r in rows if r["split"] == split]
            x = [r["eta_fem"] for r in rr]
            y = [r[f"eta_{t}"] for r in rr]
            ax.scatter(x, y, s=10, marker=mk, alpha=0.6, color=COL[t] if split == "test" else "#2ca02c",
                       label=f"{split} ({len(rr)})")
        ax.plot([0, 1.1], [0, 1.1], "k-", lw=0.6)
        ax.set_xlabel("eta, FEM")
        ax.set_ylabel(f"eta, {LAB[t]}")
        ax.set_aspect("equal")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "eta_parity.png", dpi=150)
    plt.close(fig)


def error_vs_phi(P):
    rows = P["rows"]
    phi = np.array([r["phi"] for r in rows])
    K = np.array([r["K"] for r in rows])
    edges = np.geomspace(0.3, 15.0, 8)
    mid = np.sqrt(edges[:-1] * edges[1:])
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.9))
    for t in ["baseline", "mlp_prior", "mgn_no_wall", "mgn", "mgn_seed1", "mgn_prior"]:
        if t != "baseline" and t not in P["preds"]:
            continue
        e = np.array([r[f"eta_rel_err_{t}"] for r in rows])
        m = [e[(phi >= lo) & (phi < hi)].mean() for lo, hi in zip(edges[:-1], edges[1:])]
        axs[0].plot(mid, m, "-o", ms=4, color=COL[t], lw=2.2 if t in ("baseline", "mgn") else 1.2, label=LAB[t])
    axs[0].set_xscale("log")
    axs[0].set_yscale("log")
    axs[0].set_xlabel("Thiele modulus phi (on R)")
    axs[0].set_ylabel("mean relative error of eta (test + unseen)")
    axs[0].grid(alpha=0.3, which="both")
    axs[0].legend(fontsize=7, frameon=False)
    e = np.array([r["eta_rel_err_baseline"] for r in rows])
    sc = axs[1].scatter(phi, e, s=8, c=K, cmap="viridis")
    fig.colorbar(sc, ax=axs[1], label="K (Langmuir-Hinshelwood)")
    axs[1].set_xscale("log")
    axs[1].set_yscale("log")
    axs[1].set_xlabel("Thiele modulus phi (on R)")
    axs[1].set_ylabel("relative error of eta, formula")
    axs[1].set_title("Formula error, every sample", fontsize=9)
    axs[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG / "error_vs_phi.png", dpi=150)
    plt.close(fig)


def fields(P, cfg):
    data = {k: pickle.load(open(ROOT / cfg.data.out_dir / f"{k}.pkl", "rb")) for k in ("test", "unseen")}
    samples = data["test"] + data["unseen"]
    rows = P["rows"]
    tags = [t for t in ["mgn", "mgn_no_wall"] if t in P["preds"]]
    err = np.array([r["field_l2_mgn"] for r in rows])
    pick = []
    for fam, split in [("trilobe", "test"), ("quadrilobe", "test"), ("pentalobe", "unseen"), ("trilobe_lobe_holes", "unseen")]:
        idx = [i for i, r in enumerate(rows) if r["family"] == fam and r["split"] == split and 2.0 < r["phi"] < 6.0]
        pick.append(idx[len(idx) // 2] if idx else next(i for i, r in enumerate(rows) if r["family"] == fam))
    pick.append(int(np.argmax(err)))
    fig, axs = plt.subplots(len(pick), 1 + 2 * len(tags), figsize=(3.0 * (1 + 2 * len(tags)), 2.9 * len(pick)))
    for row_i, i in enumerate(pick):
        s, r = samples[i], rows[i]
        tr = mtri.Triangulation(s["p"][:, 0], s["p"][:, 1], s["t"])
        ax = axs[row_i, 0]
        im = ax.tripcolor(tr, s["c"], shading="gouraud", cmap="viridis", vmin=0, vmax=1)
        ax.set_title(f"FEM  {r['family']} ({r['split']})\nphi={r['phi']:.1f} Bi={r['Bi']:.0f} K={r['K']:.2f}  eta={r['eta_fem']:.3f}", fontsize=8)
        for j, t in enumerate(tags):
            cp = P["preds"][t][i]
            ax = axs[row_i, 1 + 2 * j]
            ax.tripcolor(tr, cp, shading="gouraud", cmap="viridis", vmin=0, vmax=1)
            ax.set_title(f"{LAB[t]}\neta={r[f'eta_{t}']:.3f}", fontsize=8)
            ax = axs[row_i, 2 + 2 * j]
            e = np.abs(cp - s["c"])
            im2 = ax.tripcolor(tr, e, shading="gouraud", cmap="magma", vmin=0, vmax=max(0.05, float(e.max())))
            ax.set_title(f"|error|, L2 {r[f'field_l2_{t}']:.3f}", fontsize=8)
            fig.colorbar(im2, ax=ax, fraction=0.046)
        fig.colorbar(im, ax=axs[row_i, 0], fraction=0.046)
    for ax in axs.ravel():
        ax.set_aspect("equal")
        ax.axis("off")
    axs[-1, 0].text(0, -1.25, "last row: largest MeshGraphNet field error of all test and unseen samples",
                    fontsize=8, ha="center")
    fig.tight_layout()
    fig.savefig(FIG / "fields.png", dpi=120)
    plt.close(fig)


def main():
    cfg = load_config([a for a in sys.argv[1:] if "=" in a])
    FIG.mkdir(exist_ok=True)
    schematic(cfg)
    if "schematic" in sys.argv[1:]:
        return
    verification()
    training_curves()
    P = pickle.load(open(ROOT / "results" / "predictions.pkl", "rb"))
    eta_parity(P)
    error_vs_phi(P)
    fields(P, cfg)


if __name__ == "__main__":
    main()
