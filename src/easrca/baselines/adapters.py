"""Modality-aware external baseline adapter protocol for FoundRoot, GALA, TORAI, and RCAEval."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Dict, List, Sequence, Set
import numpy as np

from easrca.data.schema import TelemetryCase
from easrca.evaluation.metrics import PredictionRecord


@dataclass
class ExternalBaselineSpec:
    name: str
    supported_modalities: Set[str]  # Subset of {"metrics", "logs", "traces"}
    reference_citation: str


BASELINE_REGISTRY: Dict[str, ExternalBaselineSpec] = {
    "BARO": ExternalBaselineSpec(
        name="BARO",
        supported_modalities={"metrics"},
        reference_citation="Pham et al., FSE 2024 [15]",
    ),
    "FoundRoot": ExternalBaselineSpec(
        name="FoundRoot",
        supported_modalities={"metrics", "logs", "traces"},
        reference_citation="Xie et al., ICSE 2026 [39]",
    ),
    "GALA": ExternalBaselineSpec(
        name="GALA",
        supported_modalities={"metrics", "logs", "traces"},
        reference_citation="Tian et al., ASE 2026 [40]",
    ),
    "TORAI": ExternalBaselineSpec(
        name="TORAI",
        supported_modalities={"metrics", "logs", "traces"},
        reference_citation="Pham et al., FSE 2026 [41]",
    ),
}


def load_external_baseline_predictions(
    jsonl_path: str | Path,
    cases_by_view_id: Dict[str, TelemetryCase],
) -> List[PredictionRecord]:
    """Import ranked predictions exported by external baseline repositories (FoundRoot, GALA,
    TORAI, RCAEval) into EASRCA's unified Risk-Coverage & Group-Bootstrap evaluator.

    Expected JSONL schema per line:
      {"view_id": "...", "service_scores": {"svc_a": 0.72, ...}, "confidence": 0.81}
    """
    records: List[PredictionRecord] = []
    path = Path(jsonl_path)
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        obj = json.loads(line)
        vid = obj["view_id"]
        if vid not in cases_by_view_id:
            continue
        case = cases_by_view_id[vid]
        s_map: Dict[str, float] = obj.get("service_scores", {})
        raw = np.array([float(s_map.get(svc, 0.0)) for svc in case.candidate_services], dtype=np.float64)
        if np.sum(raw) <= 0.0:
            probs = np.ones(len(case.candidate_services), dtype=np.float64) / max(1, len(case.candidate_services))
        else:
            probs = raw / np.sum(raw)

        s_p = np.sort(probs)[::-1]
        margin = float(s_p[0] - s_p[1]) if len(s_p) >= 2 else 1.0
        conf = float(obj.get("confidence", s_p[0]))
        d_score = float(np.sqrt(max(conf, 1e-8) * max(margin, 1e-8)))

        m_prof = case.missingness
        is_nat = bool(
            m_prof.natural_missing_metrics
            or m_prof.natural_missing_logs
            or m_prof.natural_missing_traces
            or len(m_prof.services_naturally_without_traces) > 0
        )
        records.append(
            PredictionRecord(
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
                sufficiency_prob=conf,
                top2_margin=margin,
                decision_score=d_score,
            )
        )
    return records
