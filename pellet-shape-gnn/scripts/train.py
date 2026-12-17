"""Train one surrogate. All settings come from conf/config.yaml (model, train).

    python scripts/train.py                                               # MeshGraphNet
    python scripts/train.py model.use_wall_distance=false train.tag=mgn_no_wall
    python scripts/train.py model.use_prior=true train.tag=mgn_prior     # hybrid: textbook profile + correction
    python scripts/train.py model.type=mlp train.tag=mlp train.epochs=40 # pointwise baseline
    python scripts/train.py model.type=mlp model.use_prior=true train.tag=mlp_prior train.epochs=40

Writes checkpoints/<tag>.mdlus (PhysicsNeMo format, best validation epoch),
checkpoints/<tag>_stats.json and results/train_log_<tag>.json.
"""
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pellet import ROOT, load_config  # noqa: E402
from pellet.model import build_model, forward, predict  # noqa: E402  (imports compat first)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch_geometric.loader import DataLoader  # noqa: E402

from pellet.graph import fit_stats, rotate_edges, to_graph  # noqa: E402


def loss_fn(pred, batch, kind):
    if kind == "mse":       # mean squared error over all nodes
        return torch.mean((pred - batch.y) ** 2)
    if kind == "rel_l2":    # the evaluation metric: per-graph relative L2 (area weights), squared, mean over graphs
        w = batch.ml.float()
        n_g = batch.num_graphs
        err = torch.zeros(n_g).index_add(0, batch.batch, w * (pred[:, 0] - batch.y[:, 0]) ** 2)
        ref = torch.zeros(n_g).index_add(0, batch.batch, w * batch.y[:, 0] ** 2)
        return torch.mean(err / ref)
    raise ValueError(kind)


def main():
    cfg = load_config(sys.argv[1:])
    tc, mc = cfg.train, cfg.model
    torch.set_num_threads(int(tc.threads))
    torch.manual_seed(cfg.seed)
    gen = torch.Generator().manual_seed(cfg.seed)

    data_dir = ROOT / cfg.data.out_dir
    train = pickle.load(open(data_dir / "train.pkl", "rb"))
    val = pickle.load(open(data_dir / "val.pkl", "rb"))
    use_d = bool(mc.use_wall_distance)
    stats = fit_stats(train, use_d, bool(mc.use_prior))
    g_train = [to_graph(s, stats) for s in train]
    g_val = [to_graph(s, stats) for s in val]

    model = build_model(mc, len(stats["node_names"]))
    n_par = sum(p.numel() for p in model.parameters())
    loader = DataLoader(g_train, batch_size=int(tc.batch_size), shuffle=True, generator=gen)
    steps = int(tc.epochs) * len(loader)
    opt = torch.optim.Adam(model.parameters(), lr=float(tc.lr))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=float(tc.lr_min))
    ck_dir = ROOT / tc.out_dir
    ck_dir.mkdir(exist_ok=True)
    (ck_dir / f"{tc.tag}_stats.json").write_text(json.dumps(stats, indent=1))
    print(f"{tc.tag}: {type(model).__name__}, {n_par} parameters, features {stats['node_names']}, "
          f"{len(g_train)} train graphs, {steps} steps", flush=True)

    log, best, t0 = [], np.inf, time.perf_counter()
    for epoch in range(1, int(tc.epochs) + 1):
        model.train()
        losses = []
        for batch in loader:
            ea = batch.edge_attr
            if tc.rotate_augment:
                ea = rotate_edges(ea, batch.batch[batch.edge_index[0]], batch.num_graphs, gen)
            pred = forward(model, batch, ea)
            loss = loss_fn(pred, batch, str(tc.loss))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        v = predict(model, g_val)
        eta_err = np.abs(v["eta_pred"] - v["eta_true"]) / v["eta_true"]
        row = dict(epoch=epoch, seconds=time.perf_counter() - t0, train_loss=float(np.mean(losses)),
                   val_field_l2_mean=float(v["field_l2"].mean()), val_eta_rel_err_mean=float(eta_err.mean()),
                   lr=sched.get_last_lr()[0])
        log.append(row)
        print(json.dumps(row), flush=True)
        if row["val_field_l2_mean"] < best:
            best = row["val_field_l2_mean"]
            model.save(str(ck_dir / f"{tc.tag}.mdlus"))
            row["saved"] = True

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"train_log_{tc.tag}.json").write_text(json.dumps(dict(
        tag=tc.tag, seed=int(cfg.seed), model=type(model).__name__, parameters=n_par, threads=int(tc.threads),
        config=dict(model=dict(mc), train=dict(tc)), train_seconds=time.perf_counter() - t0, log=log), indent=1))


if __name__ == "__main__":
    main()
