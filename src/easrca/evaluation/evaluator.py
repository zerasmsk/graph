"""End-to-end evaluator for Internal Held-Out Test, External OOD Test, and Missingness Sweeps."""

from __future__ import annotations

from typing import Dict, List, Sequence
import numpy as np
import torch

from easrca.config import ExperimentConfig
from easrca.data.masking import apply_raw_telemetry_mask
from easrca.data.schema import TelemetryCase
from easrca.evaluation.calibration import SelectiveCalibrator
from easrca.evaluation.metrics import (
    PredictionRecord,
    compute_case_level_metrics,
    compute_group_bootstrap_ci,
    compute_selective_and_rca_metrics,
)
from easrca.graph.text_encoder import FrozenTextEncoder
from easrca.models.graph_llm import EvidenceAwareGraphLLM
from easrca.training.dataset import PreparedViewItem, build_eval_views, prepare_single_view
from easrca.utils.profiler import CostProfiler
from easrca.utils.reproducibility import stable_seed


@torch.no_grad()
def fit_calibrator_on_source(
    model: EvidenceAwareGraphLLM,
    cal_views: Sequence[PreparedViewItem],
    target_coverage: float = 0.80,
    allowed_case_ids: Sequence[str] | None = None,
    allowed_systems: Sequence[str] | None = None,
) -> SelectiveCalibrator:
    """Fit SelectiveCalibrator strictly on Source Calibration views (never touching internal/external test!)."""
    if allowed_case_ids is not None:
        allowed_ids = set(allowed_case_ids)
        observed_ids = {item.case.case_id for item in cal_views}
        unexpected_ids = observed_ids - allowed_ids
        if unexpected_ids:
            raise ValueError(
                "Calibration leakage guard: unexpected case IDs were supplied: "
                f"{sorted(unexpected_ids)[:5]}"
            )
    if allowed_systems is not None:
        allowed_system_set = set(allowed_systems)
        unexpected_systems = {
            item.case.system for item in cal_views if item.case.system not in allowed_system_set
        }
        if unexpected_systems:
            raise ValueError(
                "Calibration leakage guard: unexpected systems were supplied: "
                f"{sorted(unexpected_systems)}"
            )

    model.eval()
    s_logits = []
    q_logits = []
    rc_idxs = []
    suff_lbls = []
    for item in cal_views:
        out = model.forward_instance(item.case, item.graph, item.prompt)
        s_logits.append(out.service_logits.detach().cpu().numpy())
        q_logits.append(float(out.sufficiency_logit.detach().cpu().item()))
        rc_idxs.append(item.case.root_cause_index)
        suff_lbls.append(item.case.sufficiency_label)

    calibrator = SelectiveCalibrator()
    calibrator.fit(
        service_logits_list=s_logits,
        sufficiency_logits=q_logits,
        true_root_indices=rc_idxs,
        sufficiency_labels=suff_lbls,
        target_coverage=target_coverage,
    )
    return calibrator


@torch.no_grad()
def predict_views(
    model: EvidenceAwareGraphLLM,
    views: Sequence[PreparedViewItem],
    calibrator: SelectiveCalibrator,
    profiler: CostProfiler | None = None,
) -> List[PredictionRecord]:
    model.eval()
    records: List[PredictionRecord] = []
    for item in views:
        if profiler is not None:
            profiler.start_case()
        out = model.forward_instance(item.case, item.graph, item.prompt)
        if profiler is not None:
            profiler.end_case(item.case.view_id, out.prompt_tokens, out.graph_tokens)

        s_np = out.service_logits.detach().cpu().numpy()
        q_val = float(out.sufficiency_logit.detach().cpu().item())
        probs, q_cal, margin, d_score = calibrator.compute_decision_score(s_np, q_val)

        m_prof = item.case.missingness
        is_nat = bool(
            m_prof.natural_missing_metrics
            or m_prof.natural_missing_logs
            or m_prof.natural_missing_traces
            or len(m_prof.services_naturally_without_traces) > 0
        )
        is_sim = m_prof.simulated_mechanism != "none"

        records.append(
            PredictionRecord(
                case_id=item.case.case_id,
                view_id=item.case.view_id,
                group_id=item.case.group_id,
                system=item.case.system,
                view_type=item.case.view_type,
                is_natural_missing=is_nat,
                is_simulated_missing=is_sim,
                true_root_idx=item.case.root_cause_index,
                sufficiency_label=item.case.sufficiency_label,
                service_probs=probs,
                sufficiency_prob=q_cal,
                top2_margin=margin,
                decision_score=d_score,
            )
        )
    return records


def _evaluate_test_partition(
    model: EvidenceAwareGraphLLM,
    calibrator: SelectiveCalibrator,
    test_cases: Sequence[TelemetryCase],
    text_encoder: FrozenTextEncoder,
    cfg: ExperimentConfig,
    seed: int,
    profiler: CostProfiler | None = None,
) -> Dict[str, object]:
    """Evaluate a locked test partition (Internal Held-Out or External OOD) across:
    1. Paired 3-view diagnostic set + Group-Clustered Bootstrap 95% CIs
    2. Natural Missingness vs Complete-Modality breakdown
    3. Raw-masked Simulated Missingness Sweeps
    """
    if not test_cases:
        return {}

    paired_views = build_eval_views(
        test_cases, text_encoder, cfg, include_paired_eval=True, seed=seed
    )
    paired_recs = predict_views(model, paired_views, calibrator, profiler=profiler)
    paired_metrics = compute_selective_and_rca_metrics(
        paired_recs,
        fixed_threshold_tau=calibrator.threshold_tau,
        target_coverage=cfg.evaluation.target_coverage,
    )
    case_level_metrics = compute_case_level_metrics(
        paired_recs,
        fixed_threshold_tau=calibrator.threshold_tau,
        target_coverage=cfg.evaluation.target_coverage,
    )
    paired_ci = compute_group_bootstrap_ci(
        paired_recs,
        fixed_threshold_tau=calibrator.threshold_tau,
        target_coverage=cfg.evaluation.target_coverage,
        n_bootstrap=cfg.evaluation.bootstrap_samples,
        confidence_level=cfg.evaluation.confidence_level,
        seed=seed,
    )

    unmasked_views = build_eval_views(
        test_cases, text_encoder, cfg, include_paired_eval=False, seed=seed
    )
    unmasked_recs = predict_views(model, unmasked_views, calibrator, profiler=None)
    nat_missing_recs = [r for r in unmasked_recs if r.is_natural_missing]
    nat_complete_recs = [r for r in unmasked_recs if not r.is_natural_missing]

    natural_breakdown = {
        "natural_missing_subset": compute_selective_and_rca_metrics(
            nat_missing_recs, calibrator.threshold_tau, cfg.evaluation.target_coverage
        )
        if nat_missing_recs
        else {},
        "natural_complete_subset": compute_selective_and_rca_metrics(
            nat_complete_recs, calibrator.threshold_tau, cfg.evaluation.target_coverage
        )
        if nat_complete_recs
        else {},
    }

    sweep_results: Dict[str, object] = {}
    mask_manifest: Dict[str, List[Dict[str, object]]] = {}
    for sweep in cfg.evaluation.missingness_test_sweeps:
        masked_views: List[PreparedViewItem] = []
        sweep_manifest: List[Dict[str, object]] = []
        for c in test_cases:
            case_seed = stable_seed(seed, c.case_id, sweep.name, sweep.mechanism)
            rng = np.random.default_rng(case_seed)
            mc = apply_raw_telemetry_mask(
                case=c,
                mechanism=sweep.mechanism,
                severity=sweep.severity,
                rng=rng,
            )
            masked_views.append(prepare_single_view(mc, text_encoder, cfg))
            sweep_manifest.append(
                {
                    "case_id": c.case_id,
                    "seed": case_seed,
                    "mechanism": sweep.mechanism,
                    "severity": sweep.severity,
                    "removed_metric_series": mc.missingness.removed_metric_series,
                    "removed_log_records": mc.missingness.removed_log_records,
                    "removed_trace_spans": mc.missingness.removed_trace_spans,
                    "sufficiency_label": mc.sufficiency_label,
                }
            )
        s_recs = predict_views(model, masked_views, calibrator, profiler=None)
        sweep_results[sweep.name] = compute_selective_and_rca_metrics(
            s_recs, calibrator.threshold_tau, cfg.evaluation.target_coverage
        )
        mask_manifest[sweep.name] = sweep_manifest

    return {
        "paired_metrics": paired_metrics,
        "case_level_metrics": case_level_metrics,
        "bootstrap_ci": paired_ci,
        "natural_missingness_breakdown": natural_breakdown,
        "simulated_missingness_sweeps": sweep_results,
        "missingness_manifest": mask_manifest,
    }


def run_comprehensive_evaluation(
    model: EvidenceAwareGraphLLM,
    calibrator: SelectiveCalibrator,
    internal_test_cases: Sequence[TelemetryCase],
    external_test_cases: Sequence[TelemetryCase],
    text_encoder: FrozenTextEncoder,
    cfg: ExperimentConfig,
    seed: int = 42,
) -> Dict[str, object]:
    """Execute full Q1 evaluation protocol on BOTH:
    - Locked Internal Held-Out Test (`Online Boutique + Sock Shop` unseen groups)
    - Locked External OOD Test (`Train Ticket` unseen microservice system)
    """
    profiler = CostProfiler()

    internal_res = _evaluate_test_partition(
        model=model,
        calibrator=calibrator,
        test_cases=internal_test_cases,
        text_encoder=text_encoder,
        cfg=cfg,
        seed=seed,
        profiler=profiler,
    )
    external_res = _evaluate_test_partition(
        model=model,
        calibrator=calibrator,
        test_cases=external_test_cases,
        text_encoder=text_encoder,
        cfg=cfg,
        seed=seed,
        profiler=profiler,
    )

    return {
        "calibration_params": {
            "temp_service": calibrator.temp_service,
            "temp_sufficiency": calibrator.temp_sufficiency,
            "alpha": calibrator.alpha,
            "fixed_threshold_tau": calibrator.threshold_tau,
        },
        "internal_heldout_test": internal_res,
        "external_ood_test": external_res,
        # Keep backward-compatible top-level aliases for external test
        "external_test_paired_metrics": external_res.get("paired_metrics", {}),
        "external_test_bootstrap_ci": external_res.get("bootstrap_ci", {}),
        "computational_cost": profiler.summarize(),
    }
