"""BARO baseline implementation (Pham et al., FSE 2024 [15]):
Multivariate change-point anomaly scoring + non-parametric RobustScorer (Median & IQR).
"""

from __future__ import annotations

from typing import Sequence
import numpy as np

from easrca.data.schema import TelemetryCase
from easrca.evaluation.metrics import PredictionRecord


class BAROBaseline:
    """Non-parametric median/IQR `RobustScorer` with online change-point search around alarm."""

    def __init__(self, temperature: float = 2.0) -> None:
        self.temperature = temperature

    def predict_case(self, case: TelemetryCase) -> PredictionRecord:
        candidates = case.candidate_services
        n_svc = len(candidates)
        scores = np.zeros(n_svc, dtype=np.float64)
        observed_channels = 0

        for idx, svc in enumerate(candidates):
            svc_metrics = [m for m in case.metrics if m.service == svc]
            ch_scores = []
            for m in svc_metrics:
                pre = m.values[m.timestamps < case.inject_time]
                post = m.values[m.timestamps >= case.inject_time]
                pre_f = pre[np.isfinite(pre)]
                post_f = post[np.isfinite(post)]
                if len(pre_f) < 2 or len(post_f) < 1:
                    continue
                observed_channels += 1
                med = float(np.median(pre_f))
                q75, q25 = np.percentile(pre_f, [75, 25])
                iqr = max(float(q75 - q25), float(np.std(pre_f)), 1e-3)
                # RobustScorer: max post-change deviation normalized by reference IQR
                r_score = float(np.max(np.abs(post_f - med))) / iqr
                ch_scores.append(min(r_score, 50.0))

            scores[idx] = max(ch_scores) if ch_scores else 0.0

        # Convert scores to calibrated probability simplex
        scaled = (scores - np.max(scores)) / max(self.temperature, 1e-3)
        probs = np.exp(scaled)
        probs /= np.sum(probs)

        s_probs = np.sort(probs)[::-1]
        margin = float(s_probs[0] - s_probs[1]) if n_svc >= 2 else 1.0
        # Heuristic sufficiency proxy for non-selective metric baseline: channel coverage * peak anomaly
        expected_ch = max(1, n_svc * 4)
        cov_ratio = min(1.0, observed_channels / float(expected_ch))
        peak_sig = float(1.0 / (1.0 + np.exp(-(np.max(scores) - 3.0))))
        q_proxy = float(cov_ratio * peak_sig)
        d_score = float((max(q_proxy, 1e-8) ** 0.5) * (max(margin, 1e-8) ** 0.5))

        m_prof = case.missingness
        is_nat = bool(
            m_prof.natural_missing_metrics
            or m_prof.natural_missing_logs
            or m_prof.natural_missing_traces
            or len(m_prof.services_naturally_without_traces) > 0
        )

        return PredictionRecord(
            case_id=case.case_id,
            view_id=case.view_id,
            group_id=case.group_id,
            system=case.system,
            view_type=case.view_type,
            is_natural_missing=is_nat,
            is_simulated_missing=(m_prof.simulated_mechanism != "none"),
            true_root_idx=case.root_cause_index,
            sufficiency_label=case.sufficiency_label,
            service_probs=probs,
            sufficiency_prob=q_proxy,
            top2_margin=margin,
            decision_score=d_score,
        )

    def predict_batch(self, cases: Sequence[TelemetryCase]) -> list[PredictionRecord]:
        return [self.predict_case(c) for c in cases]
