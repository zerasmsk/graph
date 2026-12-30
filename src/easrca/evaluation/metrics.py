"""Selective Risk-Coverage metrics, HR@k, MRR, Sufficiency AUROC/ECE, and Group Bootstrap CIs."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Sequence
import numpy as np

from easrca.data.schema import INSUFFICIENT, SUFFICIENT


@dataclass
class PredictionRecord:
    case_id: str
    view_id: str
    group_id: str
    system: str
    view_type: str
    is_natural_missing: bool
    is_simulated_missing: bool
    true_root_idx: int
    sufficiency_label: str
    service_probs: np.ndarray
    sufficiency_prob: float
    top2_margin: float
    decision_score: float


def _binary_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Mann-Whitney U statistic with tie handling
    diff = pos[:, None] - neg[None, :]
    u = float(np.sum(diff > 0) + 0.5 * np.sum(diff == 0))
    return u / float(len(pos) * len(neg))


def _expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))
    for b in range(n_bins):
        if b == n_bins - 1:
            mask = (y_prob >= bins[b]) & (y_prob <= bins[b + 1])
        else:
            mask = (y_prob >= bins[b]) & (y_prob < bins[b + 1])
        if np.any(mask):
            acc = float(np.mean(y_true[mask]))
            conf = float(np.mean(y_prob[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def compute_selective_and_rca_metrics(
    records: Sequence[PredictionRecord],
    fixed_threshold_tau: float,
    target_coverage: float = 0.80,
) -> Dict[str, object]:
    """Compute standard RCA metrics (Top-1, Top-3, MRR), Risk-Coverage curves,
    primary metric `joint_risk_at_80_cov`, fixed-threshold risk/coverage, and sufficiency errors.
    """
    n = len(records)
    if n == 0:
        return {}

    # 1. Standard RCA ranking metrics (evaluated on sufficient cases with known root cause, plus all cases)
    top1_suff, top3_suff, mrr_suff = [], [], []
    top1_all, mrr_all = [], []

    scores = np.zeros(n, dtype=np.float64)
    std_err = np.zeros(n, dtype=np.float64)
    joint_err = np.zeros(n, dtype=np.float64)

    q_labels, q_probs = [], []

    for i, rec in enumerate(records):
        order = np.argsort(rec.service_probs)[::-1]
        pred_1 = int(order[0])
        is_wrong_svc = pred_1 != rec.true_root_idx

        if rec.true_root_idx >= 0:
            rank_pos = int(np.where(order == rec.true_root_idx)[0][0]) + 1
            hit1 = 1.0 if rank_pos == 1 else 0.0
            hit3 = 1.0 if rank_pos <= 3 else 0.0
            rr = 1.0 / float(rank_pos)
            top1_all.append(hit1)
            mrr_all.append(rr)
            if rec.sufficiency_label == SUFFICIENT:
                top1_suff.append(hit1)
                top3_suff.append(hit3)
                mrr_suff.append(rr)

        scores[i] = rec.decision_score
        std_err[i] = 1.0 if is_wrong_svc else 0.0
        # Joint error (Section 3.5): wrong root cause OR providing definitive diagnosis despite insufficient evidence
        joint_err[i] = 1.0 if (is_wrong_svc or rec.sufficiency_label == INSUFFICIENT) else 0.0

        if rec.sufficiency_label in (SUFFICIENT, INSUFFICIENT):
            q_labels.append(1.0 if rec.sufficiency_label == SUFFICIENT else 0.0)
            q_probs.append(rec.sufficiency_prob)

    # 2. Risk-Coverage Curve (sorted by descending decision_score)
    sort_idx = np.argsort(scores)[::-1]
    sorted_std = std_err[sort_idx]
    sorted_joint = joint_err[sort_idx]

    coverages = np.arange(1, n + 1, dtype=np.float64) / float(n)
    cum_std_risk = np.cumsum(sorted_std) / np.arange(1, n + 1, dtype=np.float64)
    cum_joint_risk = np.cumsum(sorted_joint) / np.arange(1, n + 1, dtype=np.float64)

    # Primary metric: Joint Risk at 80% coverage (interpolated / exact index)
    k_target = max(1, min(n, int(np.round(target_coverage * n))))
    joint_risk_at_target = float(cum_joint_risk[k_target - 1])
    std_risk_at_target = float(cum_std_risk[k_target - 1])

    aurc_joint = float(np.trapezoid(cum_joint_risk, coverages)) if n > 1 else float(cum_joint_risk[0])
    aurc_std = float(np.trapezoid(cum_std_risk, coverages)) if n > 1 else float(cum_std_risk[0])

    # 3. Fixed-threshold evaluation using frozen tau* from Source Calibration data
    accepted_mask = scores >= fixed_threshold_tau
    achieved_cov = float(np.mean(accepted_mask))
    if np.any(accepted_mask):
        fixed_joint_risk = float(np.mean(joint_err[accepted_mask]))
        fixed_std_risk = float(np.mean(std_err[accepted_mask]))
    else:
        fixed_joint_risk = 0.0
        fixed_std_risk = 0.0

    # False sufficiency rate: fraction of `insufficient` cases erroneously accepted at tau*
    insuff_indices = [i for i, r in enumerate(records) if r.sufficiency_label == INSUFFICIENT]
    if insuff_indices:
        false_suff_rate = float(np.mean(accepted_mask[insuff_indices]))
    else:
        false_suff_rate = 0.0

    # 4. Sufficiency estimation quality
    if q_labels:
        yq = np.asarray(q_labels, dtype=np.float64)
        pq = np.asarray(q_probs, dtype=np.float64)
        q_auroc = _binary_auroc(yq, pq)
        q_brier = float(np.mean((pq - yq) ** 2))
        q_ece = _expected_calibration_error(yq, pq, n_bins=10)
    else:
        q_auroc, q_brier, q_ece = 0.5, 0.0, 0.0

    # Subsample curve to 20 points for compact JSON reporting
    curve_step = max(1, n // 20)
    rc_curve = [
        {
            "coverage": round(float(coverages[i]), 4),
            "joint_risk": round(float(cum_joint_risk[i]), 4),
            "std_risk": round(float(cum_std_risk[i]), 4),
        }
        for i in range(0, n, curve_step)
    ]

    return {
        "num_evaluated_views": n,
        "num_cases": len({r.case_id for r in records}),
        "num_groups": len({r.group_id for r in records}),
        "num_sufficient_views": sum(r.sufficiency_label == SUFFICIENT for r in records),
        "num_insufficient_views": sum(r.sufficiency_label == INSUFFICIENT for r in records),
        "top1_sufficient": float(np.mean(top1_suff)) if top1_suff else 0.0,
        "top3_sufficient": float(np.mean(top3_suff)) if top3_suff else 0.0,
        "mrr_sufficient": float(np.mean(mrr_suff)) if mrr_suff else 0.0,
        "top1_all": float(np.mean(top1_all)) if top1_all else 0.0,
        "mrr_all": float(np.mean(mrr_all)) if mrr_all else 0.0,
        "joint_risk_at_80_cov": joint_risk_at_target,
        "std_risk_at_80_cov": std_risk_at_target,
        "aurc_joint": aurc_joint,
        "aurc_std": aurc_std,
        "fixed_tau": float(fixed_threshold_tau),
        "fixed_tau_coverage": achieved_cov,
        "fixed_tau_joint_risk": fixed_joint_risk,
        "fixed_tau_std_risk": fixed_std_risk,
        "false_sufficiency_rate_at_tau": false_suff_rate,
        "sufficiency_auroc": q_auroc,
        "sufficiency_brier": q_brier,
        "sufficiency_ece": q_ece,
        "risk_coverage_curve": rc_curve,
    }


def compute_case_level_metrics(
    records: Sequence[PredictionRecord],
    fixed_threshold_tau: float,
    target_coverage: float = 0.80,
) -> Dict[str, object]:
    """Evaluate one canonical view per case for case-level reporting.

    Paired evaluation intentionally contains three views per source case. This
    helper selects the original view when available, making the case-level
    result independent of how many perturbation views were generated. If an
    original view is absent, the first deterministic view is used as a safe
    fallback.
    """
    by_case: Dict[str, List[PredictionRecord]] = defaultdict(list)
    for record in records:
        by_case[record.case_id].append(record)

    selected: List[PredictionRecord] = []
    for case_id in sorted(by_case):
        candidates = by_case[case_id]
        orig = [r for r in candidates if r.view_type == "orig"]
        selected.append(sorted(orig or candidates, key=lambda r: r.view_id)[0])

    result = compute_selective_and_rca_metrics(
        selected,
        fixed_threshold_tau=fixed_threshold_tau,
        target_coverage=target_coverage,
    )
    result["aggregation_unit"] = "case_original_view"
    return result


def compute_group_bootstrap_ci(
    records: Sequence[PredictionRecord],
    fixed_threshold_tau: float,
    target_coverage: float = 0.80,
    n_bootstrap: int = 1000,
    confidence_level: float = 0.95,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compute group-clustered bootstrap confidence intervals (Section 3.5).

    Resamples `group_id` clusters with replacement so repetitions and derived views
    of the same service-fault group stay together during resampling.
    """
    by_group: Dict[str, List[PredictionRecord]] = defaultdict(list)
    for r in records:
        by_group[r.group_id or r.case_id].append(r)

    group_keys = sorted(by_group.keys())
    n_groups = len(group_keys)
    if n_groups < 2 or n_bootstrap <= 0:
        point = compute_selective_and_rca_metrics(records, fixed_threshold_tau, target_coverage)
        return {
            k: {"mean": float(v), "ci_low": float(v), "ci_high": float(v)}
            for k, v in point.items()
            if isinstance(v, (int, float))
        }

    rng = np.random.default_rng(seed)
    tracked_keys = [
        "top1_sufficient",
        "mrr_sufficient",
        "joint_risk_at_80_cov",
        "aurc_joint",
        "fixed_tau_coverage",
        "fixed_tau_joint_risk",
        "false_sufficiency_rate_at_tau",
        "sufficiency_auroc",
    ]
    samples: Dict[str, List[float]] = {k: [] for k in tracked_keys}

    for _ in range(n_bootstrap):
        drawn = rng.choice(group_keys, size=n_groups, replace=True)
        boot_recs: List[PredictionRecord] = []
        for gk in drawn:
            boot_recs.extend(by_group[gk])
        m = compute_selective_and_rca_metrics(boot_recs, fixed_threshold_tau, target_coverage)
        for k in tracked_keys:
            if k in m:
                samples[k].append(float(m[k]))

    alpha = (1.0 - confidence_level) / 2.0
    point = compute_selective_and_rca_metrics(records, fixed_threshold_tau, target_coverage)
    out: Dict[str, Dict[str, float]] = {}
    for k in tracked_keys:
        arr = np.asarray(samples[k], dtype=np.float64)
        out[k] = {
            "point": float(point.get(k, 0.0)),
            "mean": float(np.mean(arr)),
            "ci_low": float(np.percentile(arr, 100.0 * alpha)),
            "ci_high": float(np.percentile(arr, 100.0 * (1.0 - alpha))),
        }
    return out
