"""Training loop with differential parameter groups, gradient accumulation, and dev early stopping."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Sequence
import numpy as np
import torch

from easrca.config import ExperimentConfig
from easrca.data.schema import SUFFICIENT
from easrca.models.graph_llm import EvidenceAwareGraphLLM
from easrca.training.dataset import PreparedTripletItem, PreparedViewItem
from easrca.training.losses import compute_four_objective_triplet_loss


@dataclass
class TrainingHistory:
    epoch_losses: List[Dict[str, float]] = field(default_factory=list)
    train_scores: List[Dict[str, float]] = field(default_factory=list)
    dev_scores: List[Dict[str, float]] = field(default_factory=list)
    best_epoch: int = 0
    best_dev_composite: float = -1.0


def _build_optimizer(model: EvidenceAwareGraphLLM, cfg: ExperimentConfig) -> torch.optim.Optimizer:
    lora_params = []
    head_and_graph_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "llm_backbone" in name and not model._is_stub:
            lora_params.append(p)
        else:
            head_and_graph_params.append(p)

    groups = []
    if head_and_graph_params:
        groups.append({"params": head_and_graph_params, "lr": cfg.training.lr_graph_and_heads})
    if lora_params:
        groups.append({"params": lora_params, "lr": cfg.training.lr_lora})

    return torch.optim.AdamW(groups, weight_decay=cfg.training.weight_decay)


@torch.no_grad()
def evaluate_supervised_composite(
    model: EvidenceAwareGraphLLM,
    views: Sequence[PreparedViewItem],
) -> Dict[str, float]:
    """Evaluate RCA Top-1 and sufficiency accuracy on a fixed view collection."""
    model.eval()
    rca_hits = []
    suff_hits = []
    for item in views:
        out = model.forward_instance(item.case, item.graph, item.prompt)
        pred_svc = int(torch.argmax(out.service_probs).item())
        if item.case.sufficiency_label == SUFFICIENT and item.case.root_cause_index >= 0:
            rca_hits.append(1.0 if pred_svc == item.case.root_cause_index else 0.0)
        if item.case.sufficiency_label in ("sufficient", "insufficient"):
            target_q = 1 if item.case.sufficiency_label == SUFFICIENT else 0
            pred_q = 1 if float(out.sufficiency_prob.item()) >= 0.5 else 0
            suff_hits.append(1.0 if pred_q == target_q else 0.0)

    top1 = float(np.mean(rca_hits)) if rca_hits else 0.0
    suff_acc = float(np.mean(suff_hits)) if suff_hits else 0.0
    composite = 0.65 * top1 + 0.35 * suff_acc
    return {"top1": top1, "suff_acc": suff_acc, "composite": composite}


@torch.no_grad()
def evaluate_dev_composite(
    model: EvidenceAwareGraphLLM,
    dev_views: Sequence[PreparedViewItem],
) -> Dict[str, float]:
    """Backward-compatible wrapper for dev-set composite evaluation."""
    summary = evaluate_supervised_composite(model, dev_views)
    return {
        "dev_top1": summary["top1"],
        "dev_suff_acc": summary["suff_acc"],
        "dev_composite": summary["composite"],
    }


def train_model(
    model: EvidenceAwareGraphLLM,
    train_triplets: Sequence[PreparedTripletItem],
    dev_views: Sequence[PreparedViewItem],
    cfg: ExperimentConfig,
    seed: int,
) -> TrainingHistory:
    """Train R-GCN + Projector + Qwen2.5 (QLoRA) + Prediction Heads jointly."""
    rng = np.random.default_rng(seed)
    optimizer = _build_optimizer(model, cfg)
    history = TrainingHistory()

    trainable_state_keys = {name for name, p in model.named_parameters() if p.requires_grad}
    best_trainable_state: Dict[str, torch.Tensor] = {}
    no_improve = 0
    eff_accum = max(1, cfg.training.batch_size * cfg.training.grad_accum_steps)
    train_orig_views = [trip.orig for trip in train_triplets]

    for epoch in range(1, cfg.training.epochs + 1):
        model.train()
        order = rng.permutation(len(train_triplets))
        optimizer.zero_grad()

        accum_metrics: Dict[str, List[float]] = {
            "total": [],
            "l_rca": [],
            "l_suff": [],
            "l_cons": [],
            "l_sens": [],
        }

        for step_idx, idx in enumerate(order, start=1):
            trip = train_triplets[int(idx)]
            out_orig = model.forward_instance(trip.orig.case, trip.orig.graph, trip.orig.prompt)
            out_pres = model.forward_instance(
                trip.preserved.case, trip.preserved.graph, trip.preserved.prompt
            )
            out_crit = model.forward_instance(
                trip.critical.case, trip.critical.graph, trip.critical.prompt
            )

            breakdown = compute_four_objective_triplet_loss(
                out_orig=out_orig,
                lbl_orig=trip.orig.case.sufficiency_label,
                out_pres=out_pres,
                lbl_pres=trip.preserved.case.sufficiency_label,
                out_crit=out_crit,
                lbl_crit=trip.critical.case.sufficiency_label,
                root_cause_idx=trip.orig.case.root_cause_index,
                tcfg=cfg.training,
                enable_paired_objectives=trip.paired_objectives_enabled,
            )

            scaled_loss = breakdown.total / float(min(eff_accum, len(train_triplets)))
            if scaled_loss.requires_grad:
                scaled_loss.backward()

            for k, v in breakdown.to_float_dict().items():
                accum_metrics[k].append(v)

            if step_idx % eff_accum == 0 or step_idx == len(train_triplets):
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    cfg.training.max_grad_norm,
                )
                optimizer.step()
                optimizer.zero_grad()

        epoch_summary = {k: float(np.mean(vals)) for k, vals in accum_metrics.items()}
        train_summary = evaluate_supervised_composite(model, train_orig_views)
        dev_summary = evaluate_dev_composite(model, dev_views)
        history.epoch_losses.append(epoch_summary)
        history.train_scores.append(train_summary)
        history.dev_scores.append(dev_summary)
        print(
            f"  Epoch {epoch:02d}/{cfg.training.epochs:02d} | "
            f"loss={epoch_summary['total']:.4f} "
            f"(rca={epoch_summary['l_rca']:.4f}, suff={epoch_summary['l_suff']:.4f}, "
            f"cons={epoch_summary['l_cons']:.4f}, sens={epoch_summary['l_sens']:.4f}) | "
            f"train_top1={train_summary['top1']:.4f}, "
            f"train_suff={train_summary['suff_acc']:.4f} | "
            f"dev_top1={dev_summary['dev_top1']:.4f}, dev_suff={dev_summary['dev_suff_acc']:.4f}",
            flush=True,
        )

        # Use a strict, configurable improvement threshold. With a small dev
        # set, >= would reset patience forever when the metric plateaus at 1.0.
        if dev_summary["dev_composite"] > (
            history.best_dev_composite + cfg.training.early_stopping_min_delta
        ):
            history.best_dev_composite = dev_summary["dev_composite"]
            history.best_epoch = epoch
            best_trainable_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
                if k in trainable_state_keys
            }
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.training.patience:
                break

    if best_trainable_state:
        cur_sd = model.state_dict()
        for k, v in best_trainable_state.items():
            cur_sd[k] = v.to(cur_sd[k].device)
        model.load_state_dict(cur_sd, strict=False)

    print(
        f"  Best checkpoint: epoch={history.best_epoch}, "
        f"dev_composite={history.best_dev_composite:.4f}, "
        f"epochs_ran={len(history.epoch_losses)}",
        flush=True,
    )

    return history
