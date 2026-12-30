"""Source-only selective calibration: temperature scaling, alpha fusion, and fixed threshold tau*."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence
import numpy as np
from scipy.optimize import minimize_scalar

from easrca.data.schema import INSUFFICIENT, SUFFICIENT


@dataclass
class SelectiveCalibrator:
    """Calibrates decision score `D(x) = q_cal^alpha * margin_cal^(1 - alpha)` and threshold `tau*`
    strictly on the 30-case Source Calibration split (Section 3.4 & 3.5).
    """

    temp_service: float = 1.0
    temp_sufficiency: float = 1.0
    alpha: float = 0.65
    threshold_tau: float = 0.25
    target_coverage: float = 0.80

    @staticmethod
    def _softmax(logits: np.ndarray, temp: float) -> np.ndarray:
        scaled = logits / max(temp, 1e-3)
        scaled = scaled - np.max(scaled)
        exp_v = np.exp(scaled)
        return exp_v / np.sum(exp_v)

    @staticmethod
    def _sigmoid(logit: float, temp: float) -> float:
        z = float(np.clip(logit / max(temp, 1e-3), -40.0, 40.0))
        return 1.0 / (1.0 + float(np.exp(-z)))

    def compute_decision_score(
        self, service_logits: np.ndarray, sufficiency_logit: float
    ) -> tuple[np.ndarray, float, float, float]:
        """Return `(cal_probs, cal_q, cal_margin, decision_score)`."""
        probs = self._softmax(service_logits, self.temp_service)
        if len(probs) >= 2:
            s_probs = np.sort(probs)[::-1]
            margin = float(s_probs[0] - s_probs[1])
        else:
            margin = 1.0
        q_cal = self._sigmoid(sufficiency_logit, self.temp_sufficiency)
        q_term = max(q_cal, 1e-8) ** self.alpha
        m_term = max(margin, 1e-8) ** (1.0 - self.alpha)
        score = float(q_term * m_term)
        return probs, q_cal, margin, score

    def fit(
        self,
        service_logits_list: Sequence[np.ndarray],
        sufficiency_logits: Sequence[float],
        true_root_indices: Sequence[int],
        sufficiency_labels: Sequence[str],
        target_coverage: float = 0.80,
    ) -> "SelectiveCalibrator":
        """Fit `(temp_service, temp_sufficiency, alpha, threshold_tau)` on Source Calibration data."""
        self.target_coverage = target_coverage

        # 1. Fit service temperature via NLL on sufficient calibration views
        suff_mask = [
            i
            for i, (lbl, rci) in enumerate(zip(sufficiency_labels, true_root_indices))
            if lbl == SUFFICIENT and rci >= 0
        ]
        if suff_mask:
            def nll_svc(t: float) -> float:
                losses = []
                for idx in suff_mask:
                    p = self._softmax(service_logits_list[idx], t)
                    losses.append(-float(np.log(max(p[true_root_indices[idx]], 1e-12))))
                return float(np.mean(losses))

            res_s = minimize_scalar(nll_svc, bounds=(0.25, 5.0), method="bounded")
            self.temp_service = float(res_s.x)

        # 2. Fit sufficiency temperature via BCE on labeled sufficient/insufficient calibration views
        q_mask = [
            i for i, lbl in enumerate(sufficiency_labels) if lbl in (SUFFICIENT, INSUFFICIENT)
        ]
        if q_mask:
            def bce_q(t: float) -> float:
                losses = []
                for idx in q_mask:
                    q = np.clip(self._sigmoid(sufficiency_logits[idx], t), 1e-8, 1.0 - 1e-8)
                    y = 1.0 if sufficiency_labels[idx] == SUFFICIENT else 0.0
                    losses.append(-(y * np.log(q) + (1.0 - y) * np.log(1.0 - q)))
                return float(np.mean(losses))

            res_q = minimize_scalar(bce_q, bounds=(0.25, 5.0), method="bounded")
            self.temp_sufficiency = float(res_q.x)

        # 3. Grid-search alpha in [0.0, 1.0] minimizing Joint Risk @ target_coverage on calibration
        best_alpha = 0.65
        best_risk = float("inf")
        n = len(service_logits_list)
        if n > 0:
            cal_margins = []
            cal_qs = []
            is_joint_err = []
            for s_log, q_log, rci, lbl in zip(
                service_logits_list, sufficiency_logits, true_root_indices, sufficiency_labels
            ):
                probs = self._softmax(s_log, self.temp_service)
                s_p = np.sort(probs)[::-1]
                cal_margins.append(float(s_p[0] - s_p[1]) if len(s_p) >= 2 else 1.0)
                cal_qs.append(self._sigmoid(q_log, self.temp_sufficiency))
                pred_idx = int(np.argmax(probs))
                err = (pred_idx != rci) or (lbl == INSUFFICIENT)
                is_joint_err.append(1.0 if err else 0.0)

            q_arr = np.maximum(np.asarray(cal_qs, dtype=np.float64), 1e-8)
            m_arr = np.maximum(np.asarray(cal_margins, dtype=np.float64), 1e-8)
            err_arr = np.asarray(is_joint_err, dtype=np.float64)
            k_keep = max(1, int(np.ceil(target_coverage * n)))

            for alpha_cand in np.linspace(0.1, 0.95, 18):
                scores = (q_arr ** alpha_cand) * (m_arr ** (1.0 - alpha_cand))
                top_idx = np.argsort(scores)[::-1][:k_keep]
                jr = float(np.mean(err_arr[top_idx]))
                if jr < best_risk:
                    best_risk = jr
                    best_alpha = float(alpha_cand)

            self.alpha = best_alpha
            final_scores = (q_arr ** self.alpha) * (m_arr ** (1.0 - self.alpha))
            sorted_scores = np.sort(final_scores)[::-1]
            # Threshold at target_coverage quantile on Source Calibration split
            self.threshold_tau = float(sorted_scores[min(k_keep - 1, n - 1)])

        return self
