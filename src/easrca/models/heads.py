"""System-agnostic Root-Cause Pointer Head and Evidence-Sufficiency Head (Section 3.4)."""

from __future__ import annotations

from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class ServicePointerHead(nn.Module):
    """Scores arbitrary numbers of candidate services contrastively within an incident.

    Generalizes zero-shot across systems with unseen service sets (e.g., Online Boutique
    and Sock Shop -> Train Ticket) because parameters depend only on hidden dimension,
    never on fixed class indices or service names.
    """

    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        mid_dim = max(64, hidden_dim // 4)
        # Concatenate [z_i, z_i - mean(z), z_i - max(z)] -> 3 * hidden_dim
        self.scorer = nn.Sequential(
            nn.Linear(hidden_dim * 3, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, 1),
        )

    def forward(self, candidate_states: torch.Tensor) -> torch.Tensor:
        """Args:
            candidate_states: `(N_svc, D)` float32 tensor for one instance.
        Returns:
            logits: `(N_svc,)` unnormalized root-cause logits.
        """
        mean_ctx = candidate_states.mean(dim=0, keepdim=True)
        max_ctx = candidate_states.max(dim=0, keepdim=True).values
        rel_feats = torch.cat(
            [candidate_states, candidate_states - mean_ctx, candidate_states - max_ctx],
            dim=-1,
        )
        return self.scorer(rel_feats).squeeze(-1)


class EvidenceSufficiencyHead(nn.Module):
    """Predicts adequacy score `q in (0, 1)` of visible evidence for definitive diagnosis.

    Combines the global `<SUFF_TOKEN>` (or graph-pooled) representation with candidate
    distribution statistics (top1-top2 probability margin, normalized entropy, candidate count)
    and explicit instance-level telemetry availability statistics.
    """

    def __init__(self, hidden_dim: int, aux_dim: int = 8, dropout: float = 0.1) -> None:
        super().__init__()
        mid_dim = max(64, hidden_dim // 4)
        # Input: [global_state, mean_cand_state, max_cand_state, aux_stats]
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim * 3 + aux_dim, mid_dim),
            nn.LayerNorm(mid_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mid_dim, 1),
        )

    def forward(
        self,
        global_state: torch.Tensor,
        candidate_states: torch.Tensor,
        service_logits: torch.Tensor,
        observability_stats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns `(sufficiency_logit, sufficiency_prob)` as scalar tensors."""
        probs = F.softmax(service_logits, dim=-1)
        n_svc = probs.numel()
        if n_svc >= 2:
            top2 = torch.topk(probs, k=2).values
            margin = top2[0] - top2[1]
            top1_p = top2[0]
        else:
            margin = torch.ones((), device=probs.device, dtype=probs.dtype)
            top1_p = probs[0]

        ent = -(probs * torch.log(probs.clamp(min=1e-8))).sum()
        norm_ent = ent / max(float(torch.log(torch.tensor(float(max(2, n_svc))))), 1e-6)

        dist_feats = torch.stack([top1_p, margin, norm_ent]).to(global_state.dtype)
        # observability_stats has 5 elements: [frac_has_m, frac_has_l, frac_has_t, max_m_z, max_l_var]
        aux = torch.cat([dist_feats, observability_stats.to(global_state.dtype)], dim=0)

        mean_c = candidate_states.mean(dim=0)
        max_c = candidate_states.max(dim=0).values
        feat = torch.cat([global_state, mean_c, max_c, aux], dim=-1)
        logit = self.mlp(feat).squeeze(-1)
        prob = torch.sigmoid(logit)
        return logit, prob
