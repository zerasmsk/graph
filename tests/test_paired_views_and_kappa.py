"""Tests for matched paired evidence views and dual-assessor Cohen's kappa / Gwet's AC1."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

from easrca.annotation.pilot import (
    compute_inter_annotator_agreement,
    export_adjudicated_sufficiency_annotations,
)
from easrca.data.loader import discover_and_load_re2_cases
from easrca.data.schema import INSUFFICIENT, SUFFICIENT, UNDECIDED
from easrca.data.synthetic import generate_synthetic_re2_dataset
from easrca.views.paired_views import generate_paired_views


def test_paired_views_strictly_match_record_counts_and_types(tmp_path: Path) -> None:
    data_dir = generate_synthetic_re2_dataset(
        tmp_path / "re2_mini", duration_pre_sec=25, duration_post_sec=25, sample_step_sec=5, seed=99
    )
    cases = discover_and_load_re2_cases(data_dir, systems=["re2-ob"])
    rng = np.random.default_rng(42)

    for c in cases[:10]:
        v_orig, v_pres, v_crit = generate_paired_views(c, rng=rng, strategy="matched")
        # Exact match in record quantity and modality between preserved and critical_missing!
        assert len(v_pres.metrics) == len(v_crit.metrics)
        assert len(v_pres.logs) == len(v_crit.logs)
        assert len(v_pres.traces) == len(v_crit.traces)
        assert len(v_pres.metrics) < len(v_orig.metrics)
        assert v_pres.sufficiency_label == SUFFICIENT
        assert v_crit.sufficiency_label == INSUFFICIENT


def test_inter_annotator_agreement_kappa_and_ac1() -> None:
    a1 = {
        "PILOT_001": SUFFICIENT,
        "PILOT_002": INSUFFICIENT,
        "PILOT_003": SUFFICIENT,
        "PILOT_004": INSUFFICIENT,
        "PILOT_005": UNDECIDED,
    }
    a2 = {
        "PILOT_001": SUFFICIENT,
        "PILOT_002": INSUFFICIENT,
        "PILOT_003": INSUFFICIENT,  # 1 disagreement
        "PILOT_004": INSUFFICIENT,
        "PILOT_005": UNDECIDED,
    }
    res = compute_inter_annotator_agreement(a1, a2)
    assert res["num_items"] == 5
    assert res["num_disagreements"] == 1
    assert 0.5 < res["cohens_kappa"] < 1.0
    assert 0.5 < res["gwets_ac1"] < 1.0
    assert res["adjudicated_labels"]["PILOT_003"] == UNDECIDED


def test_export_adjudicated_annotations_maps_blind_ids_to_view_ids(tmp_path: Path) -> None:
    pilot_dir = tmp_path / "pilot"
    pilot_dir.mkdir()
    (pilot_dir / "sealed_pilot_key.json").write_text(
        '{"PILOT_001": {"view_id": "case_a__orig"}, '
        '"PILOT_002": {"view_id": "case_a__critical_missing"}}',
        encoding="utf-8",
    )
    ratings = {
        "PILOT_001": {"label": SUFFICIENT},
        "PILOT_002": {"label": INSUFFICIENT},
    }
    for assessor in ("assessor_1", "assessor_2"):
        (pilot_dir / f"{assessor}_ratings.json").write_text(
            json.dumps(ratings), encoding="utf-8"
        )

    out = export_adjudicated_sufficiency_annotations(pilot_dir)
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["labels"] == {
        "case_a__orig": SUFFICIENT,
        "case_a__critical_missing": INSUFFICIENT,
    }
    assert payload["metadata"]["cohens_kappa"] == 1.0
