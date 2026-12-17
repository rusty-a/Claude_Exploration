"""From FEM samples to PyTorch Geometric graphs for the PhysicsNeMo MeshGraphNet.

Graph: mesh nodes, and both directions of every mesh edge.
Node features (standardized with training-set statistics):
    wall distance d (optional), surface flag, log(phi), log(Bi), K
Edge features: dx, dy, |dx| of the edge, divided by the mean training edge
length. dx and dy share one scale, so a rotation of the pellet rotates the
edge features and changes nothing else.
Target: c at every node. With use_prior, the textbook slab profile
(pellet.baseline.profile) is one more node feature, and the model predicts
only the correction: c = c_prior + model output.
"""
from . import compat  # noqa: F401  (must come before torch_geometric)

import numpy as np
import torch
from torch_geometric.data import Data

from .baseline import profile
from .mesh import unique_edges

NODE_NAMES = ["wall_distance", "surface_flag", "log_phi", "log_Bi", "K"]


def prior(s):
    return profile(s["area"], s["perimeter"], s["phi"], s["Bi"], s["K"], s["wall_dist"])


def raw_features(s, use_wall_distance, use_prior=False):
    n = len(s["p"])
    surf = np.zeros(n)
    surf[: s["n_surface"]] = 1.0
    cols = [s["wall_dist"]] if use_wall_distance else []
    cols += [surf, np.full(n, np.log(s["phi"])), np.full(n, np.log(s["Bi"])), np.full(n, s["K"])]
    if use_prior:
        cols.append(prior(s))
    return np.stack(cols, axis=1)


def edges(s):
    e = unique_edges(s["t"].astype(np.int64))
    ei = np.concatenate([e, e[:, ::-1]], axis=0).T          # (2, E), both directions
    dx = s["p"][ei[1]] - s["p"][ei[0]]
    return ei, np.concatenate([dx, np.linalg.norm(dx, axis=1, keepdims=True)], axis=1)


def fit_stats(samples, use_wall_distance, use_prior=False):
    X = np.concatenate([raw_features(s, use_wall_distance, use_prior) for s in samples])
    mu, sd = X.mean(0), X.std(0)
    names = (NODE_NAMES if use_wall_distance else NODE_NAMES[1:]) + (["c_prior"] if use_prior else [])
    # do not shift the surface flag, keep it 0/1
    i = names.index("surface_flag")
    mu[i], sd[i] = 0.0, 1.0
    edge_scale = float(np.mean([edges(s)[1][:, 2].mean() for s in samples]))
    return dict(node_mean=mu.tolist(), node_std=sd.tolist(), edge_scale=edge_scale,
                node_names=names, use_wall_distance=use_wall_distance, use_prior=use_prior)


def to_graph(s, stats):
    use_prior = stats.get("use_prior", False)
    raw = raw_features(s, stats["use_wall_distance"], use_prior)
    x = (raw - np.array(stats["node_mean"])) / np.array(stats["node_std"])
    ei, ea = edges(s)
    extra = dict(prior=torch.tensor(raw[:, -1], dtype=torch.float32)[:, None]) if use_prior else {}
    return Data(
        x=torch.tensor(x, dtype=torch.float32),
        edge_index=torch.tensor(ei, dtype=torch.long),
        edge_attr=torch.tensor(ea / stats["edge_scale"], dtype=torch.float32),
        y=torch.tensor(s["c"], dtype=torch.float32)[:, None],
        ml=torch.tensor(s["ml"], dtype=torch.float64),
        K=torch.tensor([s["K"]], dtype=torch.float64),
        area=torch.tensor([s["area"]], dtype=torch.float64),
        num_nodes=len(s["p"]),
        **extra,
    )


def rotate_edges(edge_attr, edge_batch, n_graphs, generator=None):
    """Random rotation of (dx, dy), one angle per graph."""
    th = torch.rand(n_graphs, generator=generator) * 2 * np.pi
    c, s = torch.cos(th)[edge_batch], torch.sin(th)[edge_batch]
    dx, dy = edge_attr[:, 0], edge_attr[:, 1]
    return torch.stack([c * dx - s * dy, s * dx + c * dy, edge_attr[:, 2]], dim=1)
