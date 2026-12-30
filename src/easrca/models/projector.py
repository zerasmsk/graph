"""Learnable projection mapping R-GCN service embeddings to LLM graph tokens (Section 3.3)."""

from __future__ import annotations

import torch
import torch.nn as nn


class ServiceGraphProjector(nn.Module):
    """Projects 256-dim R-GCN service representations into Qwen's hidden space."""

    def __init__(self, graph_dim: int = 256, llm_dim: int = 3584, dropout: float = 0.1) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(graph_dim, llm_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(llm_dim, llm_dim),
            nn.LayerNorm(llm_dim),
        )

    def forward(self, service_embs: torch.Tensor) -> torch.Tensor:
        return self.net(service_embs)
