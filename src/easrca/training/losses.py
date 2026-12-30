"""Four-objective loss function for selective diagnosis under incomplete evidence (Section 3.4).

Objectives:
1. L_rca:  Root-cause cross-entropy applied STRICTLY to views verified as `sufficient`.
2. L_suff: Binary cross-entropy on evidence sufficiency (`sufficient`=1, `insufficient`=0; `undecided` masked).
3. L_cons: Prediction & sufficiency invariance under harmless record loss (`orig` -> `preserved`).
4. L_sens: Sufficiency drop + uncertainty floor under critical diagnostic evidence loss (`preserved` -> `critical_missing`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
import torch
import torch.nn.functional as F

from easrca.config import TrainingConfig
from easrca.data.schema import INSUFFICIENT, SUFFICIENT
from easrca.models.graph_llm import ModelForwardOutput


@dataclass
class LossBreakdown:
    total: torch.Tensor
    l_rca: torch.Tensor
    l_suff: torch.Tensor
    l_cons: torch.Tensor
    l_sens: torch.Tensor

    def to_float_dict(self) -> Dict[str, float]:
        return {
            "total": float(self.total.detach().cpu()),
            "l_rca": float(self.l_rca.detach().cpu()),
            "l_suff": float(self.l_suff.detach().cpu()),
            "l_cons": float(self.l_cons.detach().cpu()),
            "l_sens": float(self.l_sens.detach().cpu()),
        }


def _single_view_supervised_losses(
    out: ModelForwardOutput,
    root_cause_idx: int,
    sufficiency_label: str,
) -> tuple[torch.Tensor, bool, torch.Tensor, bool]:
    dev = out.service_logits.device
    zero = torch.zeros((), device=dev, dtype=torch.float32)

    # Objective 1: Root-cause prediction loss ONLY on verified `sufficient` views!
    if sufficiency_label == SUFFICIENT and root_cause_idx >= 0:
        target = torch.tensor([root_cause_idx], dtype=torch.long, device=dev)
        l_rca = F.cross_entropy(out.service_logits.unsqueeze(0), target)
        has_rca = True
    else:
        l_rca = zero
        has_rca = False

    # Objective 2: Sufficiency binary cross-entropy (`undecided` excluded)
    if sufficiency_label in (SUFFICIENT, INSUFFICIENT):
        y_q = torch.tensor(1.0 if sufficiency_label == SUFFICIENT else 0.0, device=dev)
        l_suff = F.binary_cross_entropy_with_logits(out.sufficiency_logit, y_q)
        has_suff = True
    else:
        l_suff = zero
        has_suff = False

    return l_rca, has_rca, l_suff, has_suff


def compute_four_objective_triplet_loss(
    out_orig: ModelForwardOutput,
    lbl_orig: str,
    out_pres: ModelForwardOutput,
    lbl_pres: str,
    out_crit: ModelForwardOutput,
    lbl_crit: str,
    root_cause_idx: int,
    tcfg: TrainingConfig,
    enable_paired_objectives: bool = True,
) -> LossBreakdown:
    """Compute the joint 4-objective loss across a paired triplet `(orig, preserved, critical_missing)`."""
    dev = out_orig.service_logits.device
    zero = torch.zeros((), device=dev, dtype=torch.float32)

    rca_terms = []
    suff_terms = []
    for out_v, lbl_v in ((out_orig, lbl_orig), (out_pres, lbl_pres), (out_crit, lbl_crit)):
        lr, hr, ls, hs = _single_view_supervised_losses(out_v, root_cause_idx, lbl_v)
        if hr:
            rca_terms.append(lr)
        if hs:
            suff_terms.append(ls)

    l_rca = torch.stack(rca_terms).mean() if rca_terms else zero
    l_suff = torch.stack(suff_terms).mean() if suff_terms else zero

    # Objectives 3 and 4 are valid only for semantically matched preserved and
    # critical-missing views. Random-pruned augmentation views are supervised
    # independently and must not receive these pair-specific targets.
    if enable_paired_objectives and lbl_orig == SUFFICIENT and lbl_pres == SUFFICIENT:
        p_teacher = out_orig.service_probs.detach().clamp(min=1e-8)
        log_p_student = F.log_softmax(out_pres.service_logits, dim=-1)
        kl_pres = F.kl_div(log_p_student, p_teacher, reduction="sum")
        q_drop_penalty = F.relu(
            out_orig.sufficiency_prob.detach()
            - out_pres.sufficiency_prob
            - tcfg.paired_consistency_margin
        )
        l_cons = kl_pres + q_drop_penalty
    else:
        l_cons = zero

    # Objective 4: Sensitivity to critical information loss (matched record count!)
    if enable_paired_objectives and lbl_pres == SUFFICIENT and lbl_crit == INSUFFICIENT:
        margin_loss = F.relu(
            tcfg.sensitivity_margin - (out_pres.sufficiency_prob - out_crit.sufficiency_prob)
        )
        probs_crit = out_crit.service_probs.clamp(min=1e-8)
        n_svc = probs_crit.numel()
        ent_crit = -(probs_crit * torch.log(probs_crit)).sum()
        norm_ent_crit = ent_crit / max(float(torch.log(torch.tensor(float(max(2, n_svc))))), 1e-6)
        ent_penalty = F.relu(tcfg.entropy_floor - norm_ent_crit)
        l_sens = margin_loss + tcfg.entropy_weight * ent_penalty
    else:
        l_sens = zero

    total = (
        tcfg.lambda_rca * l_rca
        + tcfg.lambda_suff * l_suff
        + tcfg.lambda_cons * l_cons
        + tcfg.lambda_sens * l_sens
    )
    return LossBreakdown(
        total=total,
        l_rca=l_rca,
        l_suff=l_suff,
        l_cons=l_cons,
        l_sens=l_sens,
    )
