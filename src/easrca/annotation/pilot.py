"""30-case source annotation pilot builder, blind randomizer, and agreement statistics."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import numpy as np

from easrca.data.schema import INSUFFICIENT, SUFFICIENT, TelemetryCase, UNDECIDED
from easrca.graph.builder import build_heterogeneous_evidence_graph
from easrca.graph.summary import build_textual_evidence_summaries
from easrca.graph.text_encoder import FrozenTextEncoder
from easrca.views.paired_views import generate_paired_views


VALID_LABELS = (SUFFICIENT, INSUFFICIENT, UNDECIDED)


@dataclass
class BlindAnnotationItem:
    blind_id: str                 # Randomized ID shown to assessors (hides view_type!)
    candidate_services: List[str]
    rendered_evidence: str        # Visible telemetry summary across candidates
    # Ground-truth provenance stored ONLY in the sealed key file, NOT shown in assessor UI!
    case_id: str = ""
    view_id: str = ""
    view_type: str = ""
    system: str = ""
    fault_type: str = ""
    true_root_cause: str = ""


def build_blind_annotation_pilot(
    source_cases: Sequence[TelemetryCase],
    output_dir: str | Path,
    pilot_size: int = 30,
    seed: int = 42,
) -> Path:
    """Select a stratified 30-case pilot from source systems (Online Boutique + Sock Shop),
    generate `(orig, preserved, critical_missing)` views (= 90 blind items), and export:
      - `blind_items_for_assessors.json` (zero view_type or root_cause hints!)
      - `sealed_pilot_key.json` (maps `blind_id` -> provenance for agreement analysis)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Stratified pick across (system, fault_type)
    buckets: Dict[str, List[TelemetryCase]] = defaultdict(list)
    for c in source_cases:
        buckets[f"{c.system}::{c.fault_type}"].append(c)

    selected: List[TelemetryCase] = []
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    idx = 0
    while len(selected) < min(pilot_size, len(source_cases)) and any(buckets.values()):
        k = keys[idx % len(keys)]
        if buckets[k]:
            selected.append(buckets[k].pop())
        idx += 1

    enc = FrozenTextEncoder(model_name="hash_384", embedding_dim=384)
    raw_items: List[Tuple[TelemetryCase, str]] = []
    for case in selected:
        v_orig, v_pres, v_crit = generate_paired_views(case, rng=rng, strategy="matched")
        for v in (v_orig, v_pres, v_crit):
            g = build_heterogeneous_evidence_graph(v, text_encoder=enc, top_k_templates=6)
            ser = build_textual_evidence_summaries(v, g, max_service_chars=360)
            rendered = ser.preamble + "\n" + "\n".join(ser.service_blocks)
            raw_items.append((v, rendered))

    # Blind shuffle so assessors cannot guess order of (orig, preserved, critical_missing)
    order = rng.permutation(len(raw_items))
    assessor_payload: List[Dict[str, object]] = []
    sealed_key: Dict[str, Dict[str, object]] = {}

    for rank, item_idx in enumerate(order, start=1):
        v, rendered = raw_items[int(item_idx)]
        blind_id = f"PILOT_{rank:03d}"
        assessor_payload.append(
            {
                "blind_id": blind_id,
                "candidate_services": v.candidate_services,
                "rendered_evidence": rendered,
            }
        )
        sealed_key[blind_id] = {
            "case_id": v.case_id,
            "view_id": v.view_id,
            "view_type": v.view_type,
            "system": v.system,
            "fault_type": v.fault_type,
            "true_root_cause": v.root_cause,
            "silver_label": v.sufficiency_label,
        }

    (out / "blind_items_for_assessors.json").write_text(
        json.dumps(assessor_payload, indent=2), encoding="utf-8"
    )
    (out / "sealed_pilot_key.json").write_text(
        json.dumps(sealed_key, indent=2), encoding="utf-8"
    )
    return out


def compute_inter_annotator_agreement(
    assessor_1: Dict[str, str],
    assessor_2: Dict[str, str],
) -> Dict[str, object]:
    """Compute Cohen's kappa, Gwet's AC1, percent agreement, and adjudicated labels
    across `('sufficient', 'insufficient', 'undecided')` for Q1 reporting.
    """
    common_ids = sorted(set(assessor_1.keys()) & set(assessor_2.keys()))
    if not common_ids:
        raise ValueError("No overlapping blind_ids between Assessor 1 and Assessor 2.")

    n = len(common_ids)
    k = len(VALID_LABELS)
    lbl_to_idx = {lbl: i for i, lbl in enumerate(VALID_LABELS)}
    conf = np.zeros((k, k), dtype=np.int64)

    adjudicated: Dict[str, str] = {}
    disagreements: List[str] = []

    for bid in common_ids:
        l1 = assessor_1[bid]
        l2 = assessor_2[bid]
        if l1 not in lbl_to_idx or l2 not in lbl_to_idx:
            raise ValueError(f"Invalid label on {bid}: ({l1}, {l2})")
        conf[lbl_to_idx[l1], lbl_to_idx[l2]] += 1
        if l1 == l2:
            adjudicated[bid] = l1
        else:
            # Conservative Q1 adjudication prior to 3rd-assessor tie-break: mark undecided
            adjudicated[bid] = UNDECIDED
            disagreements.append(bid)

    p_o = float(np.trace(conf)) / float(n)
    row_marg = conf.sum(axis=1) / float(n)
    col_marg = conf.sum(axis=0) / float(n)
    p_e_cohen = float(np.sum(row_marg * col_marg))
    cohens_kappa = 1.0 if p_e_cohen >= 1.0 - 1e-12 else (p_o - p_e_cohen) / (1.0 - p_e_cohen)

    # Gwet's AC1 (robust to marginal prevalence skew!)
    pi_k = 0.5 * (row_marg + col_marg)
    p_e_gwet = float(np.sum(pi_k * (1.0 - pi_k))) / float(k - 1)
    gwets_ac1 = 1.0 if p_e_gwet >= 1.0 - 1e-12 else (p_o - p_e_gwet) / (1.0 - p_e_gwet)

    return {
        "num_items": n,
        "percent_agreement": p_o,
        "cohens_kappa": float(cohens_kappa),
        "gwets_ac1": float(gwets_ac1),
        "confusion_matrix_labels": list(VALID_LABELS),
        "confusion_matrix": conf.tolist(),
        "num_disagreements": len(disagreements),
        "disagreement_ids": disagreements,
        "adjudicated_labels": adjudicated,
    }


def export_adjudicated_sufficiency_annotations(
    pilot_dir: str | Path,
    output_path: str | Path | None = None,
) -> Path:
    """Export view-level labels after a complete dual-assessor pilot.

    The exported mapping uses the sealed ``view_id`` values expected by the
    training/evaluation pipeline.  Disagreements are conservatively exported
    as ``undecided``; they are therefore masked from the binary sufficiency
    loss and excluded from AUROC rather than silently resolved by the model.
    Both assessors must have rated every blind item before export.
    """
    pdir = Path(pilot_dir)
    key_path = pdir / "sealed_pilot_key.json"
    r1_path = pdir / "assessor_1_ratings.json"
    r2_path = pdir / "assessor_2_ratings.json"
    for path in (key_path, r1_path, r2_path):
        if not path.exists():
            raise FileNotFoundError(f"Missing annotation workflow file: {path}")

    sealed_key = json.loads(key_path.read_text(encoding="utf-8"))
    raw_ratings = []
    for path in (r1_path, r2_path):
        payload = json.loads(path.read_text(encoding="utf-8"))
        raw_ratings.append({k: v["label"] if isinstance(v, dict) else v for k, v in payload.items()})

    expected_ids = set(sealed_key)
    missing = [
        sorted(expected_ids - set(ratings))
        for ratings in raw_ratings
    ]
    extra = [
        sorted(set(ratings) - expected_ids)
        for ratings in raw_ratings
    ]
    if any(missing) or any(extra):
        raise ValueError(
            "Both assessors must rate exactly the sealed pilot items before export. "
            f"Missing={missing}; extra={extra}."
        )

    agreement = compute_inter_annotator_agreement(raw_ratings[0], raw_ratings[1])
    labels_by_view = {
        sealed_key[blind_id]["view_id"]: label
        for blind_id, label in agreement["adjudicated_labels"].items()
    }
    out_path = Path(output_path) if output_path else pdir / "adjudicated_sufficiency_annotations.json"
    payload = {
        "labels": labels_by_view,
        "metadata": {
            "source": "dual_assessor_blind_annotation",
            "num_items": agreement["num_items"],
            "cohens_kappa": agreement["cohens_kappa"],
            "gwets_ac1": agreement["gwets_ac1"],
            "percent_agreement": agreement["percent_agreement"],
            "disagreements_as": UNDECIDED,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
