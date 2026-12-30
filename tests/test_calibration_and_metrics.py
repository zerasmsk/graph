"""Tests for SelectiveCalibrator, Joint Risk @ 80% Coverage, and Group-Clustered Bootstrap CIs."""

from __future__ import annotations

import numpy as np
import pytest

from easrca.data.schema import INSUFFICIENT, SUFFICIENT
from easrca.evaluation.calibration import SelectiveCalibrator
from easrca.evaluation.metrics import (
    PredictionRecord,
    compute_case_level_metrics,
    compute_group_bootstrap_ci,
    compute_selective_and_rca_metrics,
)


def test_joint_risk_counts_insufficient_evidence_diagnosis_as_error() -> None:
    recs = [
        # High score, sufficient, correct service -> NOT an error
        PredictionRecord(
            "c1", "v1", "g1", "re2-tt", "orig", False, False, 0, SUFFICIENT,
            np.array([0.9, 0.1]), 0.92, 0.80, 0.88
        ),
        # High score, INSUFFICIENT evidence, even though argmax==0 matches true_root_idx -> JOINT ERROR!
        PredictionRecord(
            "c2", "v2", "g2", "re2-tt", "critical_missing", False, True, 0, INSUFFICIENT,
            np.array([0.85, 0.15]), 0.80, 0.70, 0.76
        ),
        # Low score, deferred at tau=0.50 -> excluded from fixed-tau risk
        PredictionRecord(
            "c3", "v3", "g3", "re2-tt", "critical_missing", False, True, 1, INSUFFICIENT,
            np.array([0.55, 0.45]), 0.15, 0.10, 0.12
        ),
    ]
    m = compute_selective_and_rca_metrics(recs, fixed_threshold_tau=0.50, target_coverage=2 / 3)
    # Top 2 accepted (coverage = 2/3): v1 is clean, v2 has std_err=0 but joint_err=1!
    assert np.isclose(m["fixed_tau_coverage"], 2.0 / 3.0)
    assert np.isclose(m["fixed_tau_std_risk"], 0.0)
    assert np.isclose(m["fixed_tau_joint_risk"], 0.5)
    assert np.isclose(m["false_sufficiency_rate_at_tau"], 0.5)

    ci = compute_group_bootstrap_ci(recs, fixed_threshold_tau=0.50, n_bootstrap=50, seed=11)
    assert "joint_risk_at_80_cov" in ci
    assert ci["joint_risk_at_80_cov"]["ci_low"] <= ci["joint_risk_at_80_cov"]["ci_high"]


def test_calibrator_fits_temperature_and_threshold() -> None:
    s_logits = [np.array([3.0, 0.2, -1.0]), np.array([2.5, 0.1, 0.0]), np.array([0.2, 0.1, 0.0])]
    q_logits = [2.2, 1.8, -2.0]
    rc_idx = [0, 0, 1]
    lbls = [SUFFICIENT, SUFFICIENT, INSUFFICIENT]

    cal = SelectiveCalibrator().fit(s_logits, q_logits, rc_idx, lbls, target_coverage=0.67)
    assert 0.25 <= cal.temp_service <= 5.0
    assert 0.0 < cal.threshold_tau <= 1.0


def test_calibration_case_allowlist_rejects_unexpected_case() -> None:
    # The production guard is exercised through a small fake view/model only
    # for the allowlist check; no model forward pass is needed on failure.
    from easrca.evaluation.evaluator import fit_calibrator_on_source

    class _UnusedModel:
        def eval(self) -> None:
            raise AssertionError("The guard should fail before model evaluation.")

    class _Case:
        case_id = "unexpected"
        system = "re2-tt"

    class _Item:
        case = _Case()

    with pytest.raises(ValueError, match="Calibration leakage guard"):
        fit_calibrator_on_source(
            _UnusedModel(),  # type: ignore[arg-type]
            [_Item()],  # type: ignore[arg-type]
            allowed_case_ids={"locked_calibration_case"},
            allowed_systems={"re2-ob", "re2-ss"},
        )


def test_case_level_metrics_use_one_original_view_per_case() -> None:
    recs = [
        PredictionRecord(
            "case_a", "case_a__orig", "group_a", "re2-ob", "orig", False, False,
            0, SUFFICIENT, np.array([0.9, 0.1]), 0.9, 0.8, 0.8
        ),
        PredictionRecord(
            "case_a", "case_a__critical", "group_a", "re2-ob", "critical_missing", False, True,
            0, INSUFFICIENT, np.array([0.99, 0.01]), 0.1, 0.98, 0.7
        ),
        PredictionRecord(
            "case_b", "case_b__orig", "group_b", "re2-ob", "orig", False, False,
            1, SUFFICIENT, np.array([0.2, 0.8]), 0.9, 0.6, 0.6
        ),
    ]
    result = compute_case_level_metrics(recs, fixed_threshold_tau=0.5)
    assert result["aggregation_unit"] == "case_original_view"
    assert result["num_cases"] == 2
    assert result["num_evaluated_views"] == 2
    assert np.isclose(result["top1_sufficient"], 1.0)
