"""2-Layer Heterogeneous Relational Graph Convolutional Network (Schlichtkrull et al., 2018)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from easrca.graph.builder import HeterogeneousEvidenceGraph, NUM_RELATIONS
from easrca.graph.features import METRIC_FEATURE_DIM, SERVICE_FEATURE_DIM


class RGCNLayer(nn.Module):
    """Relational GCN layer with basis decomposition and degree-normalized message passing."""

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_relations: int = NUM_RELATIONS,
        num_bases: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.num_relations = num_relations
        self.num_bases = min(num_bases, num_relations)

        self.bases = nn.Parameter(torch.empty(self.num_bases, in_dim, out_dim))
        self.comp = nn.Parameter(torch.empty(num_relations, self.num_bases))
        self.self_loop = nn.Linear(in_dim, out_dim, bias=True)
        self.norm = nn.LayerNorm(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.comp)
        nn.init.xavier_uniform_(self.self_loop.weight)
        nn.init.zeros_(self.self_loop.bias)

    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
    ) -> torch.Tensor:
        out = self.self_loop(x)
        if edge_index.numel() > 0:
            # Synthesize relation weights from bases: (R, in_dim, out_dim)
            rel_weights = torch.einsum("rb,bio->rio", self.comp, self.bases)
            src, dst = edge_index[0], edge_index[1]
            agg = torch.zeros_like(out)

            for r in range(self.num_relations):
                mask = edge_type == r
                if not torch.any(mask):
                    continue
                src_r = src[mask]
                dst_r = dst[mask]
                msg = x[src_r] @ rel_weights[r]

                # Normalize by incoming relation degree c_{i,r}
                deg = torch.zeros(x.size(0), device=x.device, dtype=x.dtype)
                deg.index_add_(0, dst_r, torch.ones_like(dst_r, dtype=x.dtype))
                norm_factor = deg[dst_r].clamp(min=1.0).unsqueeze(-1)
                agg.index_add_(0, dst_r, msg / norm_factor)

            out = out + agg

        out = self.norm(out)
        out = F.silu(out)
        out = self.dropout(out)
        if self.in_dim == self.out_dim:
            out = out + x
        return out


class HeterogeneousRGCNEncoder(nn.Module):
    """Encodes `service`, `metric`, and `log` nodes via type-specific input projections
    followed by 2 layers of 256-dim R-GCN message passing, returning candidate service embeddings.
    """

    def __init__(
        self,
        log_in_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_bases: int = 6,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.service_proj = nn.Sequential(
            nn.Linear(SERVICE_FEATURE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.metric_proj = nn.Sequential(
            nn.Linear(METRIC_FEATURE_DIM, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.log_proj = nn.Sequential(
            nn.Linear(log_in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList(
            [
                RGCNLayer(
                    in_dim=hidden_dim,
                    out_dim=hidden_dim,
                    num_relations=NUM_RELATIONS,
                    num_bases=num_bases,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )

    def forward_single(self, graph: HeterogeneousEvidenceGraph, device: torch.device) -> torch.Tensor:
        """Encode a single HeterogeneousEvidenceGraph and return `(N_svc, hidden_dim)`."""
        svc_x = torch.as_tensor(graph.service_features, dtype=torch.float32, device=device)
        parts = [self.service_proj(svc_x)]

        if graph.num_metric_nodes > 0:
            met_x = torch.as_tensor(graph.metric_features, dtype=torch.float32, device=device)
            parts.append(self.metric_proj(met_x))

        if graph.num_log_nodes > 0:
            log_x = torch.as_tensor(graph.log_features, dtype=torch.float32, device=device)
            parts.append(self.log_proj(log_x))

        x = torch.cat(parts, dim=0)
        edge_index = torch.as_tensor(graph.edge_index, dtype=torch.long, device=device)
        edge_type = torch.as_tensor(graph.edge_type, dtype=torch.long, device=device)

        for layer in self.layers:
            x = layer(x, edge_index, edge_type)

        return x[: graph.num_service_nodes]
