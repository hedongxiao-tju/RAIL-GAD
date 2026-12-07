from pathlib import Path

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
from torch import Tensor


PROJECT_ROOT = Path(__file__).resolve().parent
LOW_DIM_RANDOM_PROJECTION_DIM = 256
ALPHA = { "amazon": 0.0, "yelpchi": 0.0, "imdb": 6.0, "freebase": 4.0}


def _to_dense_tensor(matrix) -> Tensor:
    if sp.issparse(matrix):
        matrix = matrix.toarray()
    return torch.from_numpy(np.asarray(matrix))


def _relation_edge_index(matrix) -> Tensor:
    coo_matrix = matrix.tocoo() if sp.issparse(matrix) else sp.coo_matrix(matrix)
    indices = np.vstack((coo_matrix.row, coo_matrix.col)).astype(np.int64)
    return torch.from_numpy(indices).long()


def _fuse_relation_edges(relation_edges: list[Tensor], num_nodes: int) -> Tensor:
    all_edges = torch.cat(relation_edges, dim=1)
    source, target = all_edges
    valid = (source >= 0) & (target >= 0) & (source < num_nodes) & (target < num_nodes)
    packed = (source[valid] * num_nodes + target[valid]).unique()
    return torch.stack([torch.div(packed, num_nodes, rounding_mode="floor"), packed % num_nodes], dim=0).long()


def _align_features(x: Tensor, feature_dim: int, seed: int) -> Tensor:
    from sklearn.decomposition import PCA
    from sklearn.random_projection import GaussianRandomProjection

    x_array = x.detach().cpu().numpy()
    input_dim = x_array.shape[1]

    if input_dim > feature_dim:
        x_array = PCA(n_components=feature_dim, random_state=seed).fit_transform(x_array)
    elif input_dim < feature_dim:
        expanded = GaussianRandomProjection(n_components=LOW_DIM_RANDOM_PROJECTION_DIM, random_state=seed).fit_transform(x_array)
        x_array = PCA(n_components=feature_dim, random_state=seed).fit_transform(expanded)

    return torch.from_numpy(np.asarray(x_array)).float()


def _featurewise_minmax(x: Tensor) -> Tensor:
    minimum = x.min(dim=0, keepdim=True).values
    maximum = x.max(dim=0, keepdim=True).values
    return (x - minimum) / (maximum - minimum).clamp_min(1e-12)


def _normalize_topology(edge_index: Tensor, num_nodes: int, self_loop_weight: float) -> tuple[Tensor, Tensor]:
    source, target = edge_index
    valid = (
        (source != target) & (source >= 0) & (target >= 0)
        & (source < num_nodes) & (target < num_nodes)
    )
    edge_index = edge_index[:, valid]
    edge_weight = torch.ones(edge_index.size(1), dtype=torch.float32)

    if self_loop_weight > 0:
        nodes = torch.arange(num_nodes, dtype=torch.long)
        self_loops = torch.stack([nodes, nodes], dim=0)
        self_loop_values = torch.full((num_nodes,), float(self_loop_weight), dtype=torch.float32)
        edge_index = torch.cat([edge_index, self_loops], dim=1)
        edge_weight = torch.cat([edge_weight, self_loop_values], dim=0)

    source, target = edge_index
    degree = torch.zeros(num_nodes, dtype=torch.float32)
    degree.index_add_(0, target, edge_weight)
    inverse_sqrt_degree = degree.clamp_min(1.0).pow(-0.5)
    normalized_weight = inverse_sqrt_degree[source] * edge_weight * inverse_sqrt_degree[target]
    return edge_index, normalized_weight


def _sparse_propagate(edge_index: Tensor, edge_weight: Tensor, x: Tensor) -> Tensor:
    num_nodes = x.size(0)
    adjacency = torch.sparse_coo_tensor(edge_index, edge_weight, (num_nodes, num_nodes), device=x.device)
    return torch.sparse.mm(adjacency.coalesce(), x)


def _assemble_graph(
    dataset_name: str,
    x: Tensor,
    label: Tensor,
    relation_edges: list[Tensor],
    self_loop_weight: float,
    device: torch.device,
) -> dict:
    num_nodes = x.size(0)
    fused_edge = _fuse_relation_edges(relation_edges, num_nodes)
    all_edges = [fused_edge, *relation_edges]

    normalized_edges: list[Tensor] = []
    normalized_weights: list[Tensor] = []
    for edge_index in all_edges:
        normalized_edge, normalized_weight = _normalize_topology(edge_index, num_nodes, self_loop_weight)
        normalized_edges.append(normalized_edge.to(device))
        normalized_weights.append(normalized_weight.to(device))

    x = x.to(device)
    propagated_features = [
        _sparse_propagate(edge_index, edge_weight, x)
        for edge_index, edge_weight in zip(normalized_edges, normalized_weights)
    ]
    return {
        "dataset_name": dataset_name,
        "x": x,
        "label": label.to(device),
        "edge_index": normalized_edges,
        "edge_weight": normalized_weights,
        "h": propagated_features,
    }


def load_amazon_graph(data_root: str, feature_dim: int, seed: int, device: torch.device) -> dict:
    data = sio.loadmat(Path(data_root) / "Amazon.mat")
    x = _to_dense_tensor(data["features"]).float()
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    label = (torch.from_numpy(np.asarray(data["label"])).view(-1) > 0).long()
    relation_edges = [_relation_edge_index(data[key]) for key in ("net_upu", "net_usu", "net_uvu")]

    num_nodes = x.size(0)
    lower_index = max(1, int(num_nodes * 0.01))
    upper_index = min(num_nodes, max(1, int(num_nodes * (1.0 - 0.01))))
    lower = torch.kthvalue(x, lower_index, dim=0).values
    upper = torch.kthvalue(x, upper_index, dim=0).values
    x = torch.maximum(x, lower.unsqueeze(0))
    x = torch.minimum(x, upper.unsqueeze(0))

    x = _featurewise_minmax(x)
    x = _align_features(x, feature_dim, seed)
    return _assemble_graph("amazon", x, label, relation_edges, ALPHA["amazon"], device)


def load_yelpchi_graph(data_root: str, feature_dim: int, seed: int, device: torch.device) -> dict:
    data = sio.loadmat(Path(data_root) / "YelpChi.mat")
    x = _to_dense_tensor(data["features"]).float()
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    label = (torch.from_numpy(np.asarray(data["label"])).view(-1) > 0).long()
    relation_edges = [_relation_edge_index(data[key]) for key in ("net_rur", "net_rtr", "net_rsr")]

    x = _align_features(x, feature_dim, seed)
    x = _featurewise_minmax(x)
    return _assemble_graph("yelpchi", x, label, relation_edges, ALPHA["yelpchi"], device)


def load_imdb_graph(data_root: str, feature_dim: int, seed: int, device: torch.device) -> dict:
    data = sio.loadmat(Path(data_root) / "imdb_injected.mat")
    x = _to_dense_tensor(data["Attributes"]).float()
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    label = (torch.from_numpy(np.asarray(data["Label"])).view(-1) > 0).long()
    relation_edges = [_relation_edge_index(data[key]) for key in ("MAM_INJ", "MDM_INJ")]

    x = _align_features(x, feature_dim, seed)
    return _assemble_graph("imdb", x, label, relation_edges, ALPHA["imdb"], device)


def load_freebase_graph(data_root: str, feature_dim: int, seed: int, device: torch.device) -> dict:
    data = sio.loadmat(Path(data_root) / "freebase_injected.mat")
    x = _to_dense_tensor(data["Attributes"]).float()
    x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    label = (torch.from_numpy(np.asarray(data["Label"])).view(-1) > 0).long()
    relation_edges = [_relation_edge_index(data[key]) for key in ("MAM_INJ", "MDM_INJ", "MWM_INJ")]

    x = _align_features(x, feature_dim, seed)
    return _assemble_graph("freebase", x, label, relation_edges, ALPHA["freebase"], device)


GRAPH_LOADERS = {
    "amazon": load_amazon_graph,
    "yelpchi": load_yelpchi_graph,
    "imdb": load_imdb_graph,
    "freebase": load_freebase_graph,
}


def prepare_train_test_graphs(
    dataset_names: list[str],
    test_name: str,
    data_root: str,
    feature_dim: int,
    seed: int,
    device: torch.device,
) -> tuple[list[dict], dict]:
    train_names = [name for name in dataset_names if name != test_name]
    train_graphs = [GRAPH_LOADERS[name](data_root, feature_dim, seed, device) for name in train_names]
    test_graph = GRAPH_LOADERS[test_name](data_root, feature_dim, seed, device)
    return train_graphs, test_graph
