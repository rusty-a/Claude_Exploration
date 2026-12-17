"""Models (all PhysicsNeMo modules), prediction and error metrics."""
from . import compat  # noqa: F401  (must come before torch_geometric)

import numpy as np
import torch
from physicsnemo.models.meshgraphnet import MeshGraphNet
from physicsnemo.models.mlp import FullyConnected


def build_model(mcfg, n_node_features):
    if mcfg.type == "mgn":
        h = int(mcfg.hidden_dim)
        nl = int(mcfg.num_layers_mlp)
        return MeshGraphNet(
            input_dim_nodes=n_node_features, input_dim_edges=3, output_dim=1,
            processor_size=int(mcfg.processor_size), aggregation=str(mcfg.aggregation),
            hidden_dim_processor=h, hidden_dim_node_encoder=h, hidden_dim_edge_encoder=h, hidden_dim_node_decoder=h,
            num_layers_node_processor=nl, num_layers_edge_processor=nl, num_layers_node_encoder=nl,
            num_layers_edge_encoder=nl, num_layers_node_decoder=nl)
    if mcfg.type == "mlp":
        # pointwise baseline: every node alone, no mesh connectivity
        return FullyConnected(in_features=n_node_features, layer_size=int(mcfg.mlp_width),
                              out_features=1, num_layers=int(mcfg.mlp_layers), activation_fn="silu")
    raise ValueError(mcfg.type)


def forward(model, batch, edge_attr=None):
    if isinstance(model, MeshGraphNet):
        out = model(batch.x, batch.edge_attr if edge_attr is None else edge_attr, batch)
    else:
        out = model(batch.x)
    prior = getattr(batch, "prior", None)
    return out if prior is None else prior + out     # hybrid: learn the correction only


def rate_t(c, K):
    return (1.0 + K) ** 2 * c / (1.0 + K * c) ** 2


@torch.no_grad()
def graph_metrics(pred, batch):
    """Per-graph relative L2 error of c (lumped-mass weight) and eta from the field."""
    b = batch.batch
    n_g = batch.num_graphs
    c_true = batch.y[:, 0].double()
    c_pred = pred[:, 0].double()
    ml = batch.ml
    K = batch.K[b]
    err2 = torch.zeros(n_g, dtype=torch.float64).index_add_(0, b, ml * (c_pred - c_true) ** 2)
    ref2 = torch.zeros(n_g, dtype=torch.float64).index_add_(0, b, ml * c_true**2)
    eta_t = torch.zeros(n_g, dtype=torch.float64).index_add_(0, b, ml * rate_t(c_true, K)) / batch.area
    eta_p = torch.zeros(n_g, dtype=torch.float64).index_add_(0, b, ml * rate_t(c_pred, K)) / batch.area
    return dict(field_l2=(err2 / ref2).sqrt().numpy(), eta_true=eta_t.numpy(), eta_pred=eta_p.numpy())


def predict(model, graphs, batch_size=16):
    from torch_geometric.loader import DataLoader
    model.eval()
    out = dict(field_l2=[], eta_true=[], eta_pred=[], c_pred=[])
    with torch.no_grad():
        for batch in DataLoader(graphs, batch_size=batch_size, shuffle=False):
            pred = forward(model, batch)
            m = graph_metrics(pred, batch)
            for k in ("field_l2", "eta_true", "eta_pred"):
                out[k].append(m[k])
            sizes = torch.bincount(batch.batch, minlength=batch.num_graphs).tolist()
            out["c_pred"] += [x.numpy() for x in torch.split(pred[:, 0], sizes)]
    for k in ("field_l2", "eta_true", "eta_pred"):
        out[k] = np.concatenate(out[k])
    return out
