from collections.abc import Sequence
from typing import Optional

import torch
from torch import Tensor, nn


DISCREPANCY_EPS = 1e-6


def relative_discrepancy(a: Tensor, b: Tensor) -> Tensor:
    discrepancy = (a - b).abs() / (a.abs() + b.abs() + DISCREPANCY_EPS)

    return torch.nan_to_num(discrepancy, nan=0.0, posinf=1.0, neginf=0.0).clamp_(0.0, 1.0)


def minmax_normalize_energy(energy: Tensor) -> Tensor:
    energy_min = energy.min().detach()
    energy_max = energy.max().detach()
    energy_range = energy_max - energy_min
    has_variation = energy_range > 0
    safe_range = torch.where(has_variation, energy_range, torch.ones_like(energy_range))
    normalized = (energy - energy_min) / safe_range

    return torch.where(has_variation, normalized, torch.zeros_like(normalized))


class ProjectionNetwork(nn.Module):
    def __init__(self, input_dim: int, projection_dims: Sequence[int], dropout: float) -> None:
        super().__init__()
        dimensions = [input_dim, *[int(dim) for dim in projection_dims]]
        layers: list[nn.Module] = []

        for layer_index in range(len(dimensions) - 1):
            layers.append(nn.Linear(dimensions[layer_index], dimensions[layer_index + 1]))
            if layer_index < len(dimensions) - 2:
                layers.extend([nn.ReLU(), nn.Dropout(dropout)])

        self.network = nn.Sequential(*layers)
        self.output_dim = dimensions[-1]

    def forward(self, x: Tensor) -> Tensor:
        return self.network(x)


class SemanticAttention(nn.Module):
    def __init__(self, hidden_dim: int, attention_dim: int) -> None:
        super().__init__()
        self.transform = nn.Linear(hidden_dim, attention_dim)
        self.scorer = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, relation_tensor: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        num_nodes, num_relations, _ = relation_tensor.shape
        logits = self.scorer(torch.tanh(self.transform(relation_tensor))).squeeze(-1)

        if mask is None:
            valid_mask = torch.ones((num_nodes, num_relations), dtype=torch.bool, device=relation_tensor.device)
        else:
            valid_mask = mask.to(device=relation_tensor.device, dtype=torch.bool).unsqueeze(0).expand(num_nodes, -1)

        logits = logits.masked_fill(~valid_mask, torch.finfo(logits.dtype).min)
        weights = torch.softmax(logits, dim=1).masked_fill(~valid_mask, 0.0)
        weights = weights / weights.sum(dim=1, keepdim=True).clamp_min(1e-12)
        return (weights.unsqueeze(-1) * relation_tensor).sum(dim=1)


class ExpertEncoder(nn.Module):
    def __init__(
        self, input_dim: int, projection_dims: Sequence[int], dropout: float, attention_dim: int
    ) -> None:
        super().__init__()
        self.projection = ProjectionNetwork(input_dim=input_dim, projection_dims=projection_dims, dropout=dropout)
        self.attention = SemanticAttention(hidden_dim=self.projection.output_dim, attention_dim=attention_dim)


class RAILGAD(nn.Module):
    def __init__(
        self, input_dim: int, attention_dim: int = 32,
        projection_dims: Sequence[int] = (128, 128, 32), dropout: float = 0.2,
    ) -> None:
        super().__init__()
        encoder_arguments = {
            "input_dim": input_dim,
            "projection_dims": projection_dims,
            "dropout": dropout,
            "attention_dim": attention_dim,
        }

        self.relation_encoder = ExpertEncoder(**encoder_arguments)
        self.neighborhood_encoder = ExpertEncoder(**encoder_arguments)

    @staticmethod
    def _non_self_neighbor_mask(edge_index: Tensor, num_nodes: int) -> Tensor:
        source, target = edge_index
        non_self = source != target
        has_neighbor = torch.zeros(num_nodes, dtype=torch.bool, device=edge_index.device)
        has_neighbor[target[non_self]] = True
        return has_neighbor

    def forward(self, graph_data: dict) -> dict[str, Tensor]:
        x = graph_data["x"]
        num_nodes = x.size(0)
        num_relations = len(graph_data["h"]) - 1

        relation_input = torch.stack(graph_data["h"][1:], dim=1)

        relation_repr = self.relation_encoder.projection(relation_input)

        loo_discrepancies = []
        for excluded_relation in range(num_relations):
            loo_mask = torch.ones(num_relations, dtype=torch.bool, device=x.device)
            loo_mask[excluded_relation] = False
            remaining_context = self.relation_encoder.attention(relation_repr, loo_mask)
            excluded_repr = relation_repr[:, excluded_relation, :]
            loo_discrepancies.append(relative_discrepancy(excluded_repr, remaining_context))

        loo_vector = torch.stack(loo_discrepancies, dim=1).sum(dim=1)

        pair_discrepancies = []
        for first_relation in range(num_relations):
            for second_relation in range(first_relation + 1, num_relations):
                pair_discrepancies.append(relative_discrepancy(
                    relation_repr[:, first_relation, :], relation_repr[:, second_relation, :]
                ))

        pair_vector = torch.stack(pair_discrepancies, dim=1).sum(dim=1)
        relation_vector = torch.cat([loo_vector, pair_vector], dim=-1)
        relation_energy = torch.sqrt(relation_vector.square().mean(dim=-1) + 1e-12)

        neighborhood_relation_repr = self.neighborhood_encoder.projection(relation_input)
        anchor_repr = self.neighborhood_encoder.projection(x)

        # global_context = self.neighborhood_encoder.attention(neighborhood_relation_repr)
        # global_discrepancy = relative_discrepancy(anchor_repr, global_context)
        fused_repr = self.neighborhood_encoder.projection(graph_data["h"][0])
        global_context = self.neighborhood_encoder.attention(neighborhood_relation_repr)
        global_discrepancy = relative_discrepancy(global_context, fused_repr)

        self_context_discrepancy = relative_discrepancy(anchor_repr.unsqueeze(1),neighborhood_relation_repr)
        self_context_vector = self_context_discrepancy.sum(dim=1)

        neighborhood_vector = torch.cat([global_discrepancy, self_context_vector], dim=-1)
        neighborhood_energy = torch.sqrt(neighborhood_vector.square().mean(dim=-1) + 1e-12)

        relation_energy = minmax_normalize_energy(relation_energy)
        neighborhood_energy = minmax_normalize_energy(neighborhood_energy)
        score = 0.5 * (relation_energy + neighborhood_energy)

        return {
            "score": score,
            "relation_energy": relation_energy,
            "neighborhood_energy": neighborhood_energy,
        }
