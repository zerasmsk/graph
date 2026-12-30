"""Tests for anti-leakage sanitization, K-Fold Group CV, Locked Internal Held-Out Test, and Run Seeds."""

from __future__ import annotations

from pathlib import Path
import pytest

from easrca.config import load_config
from easrca.data.loader import discover_and_load_re2_cases
from easrca.data.registry import is_infrastructure_component, resolve_candidate_services
from easrca.data.sanitizer import assert_no_leakage_in_text, sanitize_log_records
from easrca.data.schema import LogRecord
from easrca.data.splits import (
    assert_zero_leakage,
    create_group_stratified_splits,
    split_group_train_dev_calibration,
)
from easrca.data.synthetic import generate_synthetic_re2_dataset


def test_candidate_resolution_excludes_infra_and_keeps_traceless_apps() -> None:
    observed = ["frontend", "orders-db", "redis-cart", "istio-ingressgateway", "loadgenerator"]
    cands = resolve_candidate_services("re2-ob", observed)
    assert "frontend" in cands
    assert "emailservice" in cands  # Included even without trace records!
    assert "orders-db" not in cands
    assert "redis-cart" not in cands
    assert "istio-ingressgateway" not in cands
    assert "loadgenerator" not in cands
    assert is_infrastructure_component("carts-db")


def test_sanitizer_blocks_fault_injection_leakage() -> None:
    logs = [
        LogRecord("1", 100.0, "frontend", "INFO GET /cart 200 OK"),
        LogRecord("2", 101.0, "frontend", "Injected stress-ng cpu stressor via chaos-mesh"),
    ]
    cleaned = sanitize_log_records(logs)
    assert len(cleaned) == 1
    assert cleaned[0].record_id == "1"

    with pytest.raises(ValueError):
        assert_no_leakage_in_text("Folder re2tt_ts-order-service_cpu_1 leaked")


def test_default_config_has_3_distinct_run_seeds_and_locked_split_seed() -> None:
    cfg = load_config("configs/default.yaml")
    assert len(cfg.run_seeds) == 3
    assert len(set(cfg.run_seeds)) == 3
    assert cfg.data.cv_folds == 5
    assert cfg.data.internal_test_cases == 30
    assert cfg.training.early_stopping_min_delta > 0.0


def test_locked_internal_heldout_test_and_5fold_group_cv_zero_leakage(tmp_path: Path) -> None:
    data_dir = generate_synthetic_re2_dataset(
        tmp_path / "re2", duration_pre_sec=20, duration_post_sec=20, sample_step_sec=10, seed=7
    )
    source = discover_and_load_re2_cases(data_dir, systems=["re2-ob", "re2-ss"])
    ext = discover_and_load_re2_cases(data_dir, systems=["re2-tt"])
    assert len(source) == 180
    assert len(ext) == 90

    splits = create_group_stratified_splits(
        source_cases=source,
        external_test_cases=ext,
        cv_pool_target_cases=120,
        cal_target_cases=30,
        internal_test_target_cases=30,
        cv_folds=5,
        split_seed=2026,
    )
    assert len(splits.cv_pool) == 120
    assert len(splits.calibration) == 30
    assert len(splits.internal_test) == 30
    assert len(splits.external_test) == 90
    assert len(splits.cv_folds) == 5

    # Every 5-fold CV split has 96 train + 24 val cases, and the 5 val folds partition the 120 CV pool
    val_case_ids = []
    for f_tr, f_va in splits.cv_folds:
        assert len(f_tr) == 96
        assert len(f_va) == 24
        val_case_ids.extend(c.case_id for c in f_va)
    assert sorted(val_case_ids) == sorted(c.case_id for c in splits.cv_pool)

    # Verify calling with identical split_seed produces the exact same locked Internal Held-Out Test
    splits_again = create_group_stratified_splits(
        source_cases=source,
        external_test_cases=ext,
        cv_pool_target_cases=120,
        cal_target_cases=30,
        internal_test_target_cases=30,
        cv_folds=5,
        split_seed=2026,
    )
    assert [c.case_id for c in splits.internal_test] == [
        c.case_id for c in splits_again.internal_test
    ]

    # Verify opaque case_id contains zero service or fault name
    for c in splits.cv_pool + splits.calibration + splits.internal_test + splits.external_test:
        assert c.root_cause not in c.case_id
        assert c.fault_type not in c.case_id


def test_nested_inner_splits_are_group_disjoint(tmp_path: Path) -> None:
    data_dir = generate_synthetic_re2_dataset(
        tmp_path / "re2_inner", duration_pre_sec=20, duration_post_sec=20, sample_step_sec=10, seed=17
    )
    source = discover_and_load_re2_cases(data_dir, systems=["re2-ob", "re2-ss"])
    train, dev, cal = split_group_train_dev_calibration(
        source[:120], dev_fraction=0.10, calibration_fraction=0.20, seed=2026
    )
    groups = [set(c.group_id for c in part) for part in (train, dev, cal)]
    assert groups[0].isdisjoint(groups[1])
    assert groups[0].isdisjoint(groups[2])
    assert groups[1].isdisjoint(groups[2])
    assert len(train) + len(dev) + len(cal) == 120


def test_locked_partitions_reject_duplicate_case_ids(tmp_path: Path) -> None:
    data_dir = generate_synthetic_re2_dataset(
        tmp_path / "re2_duplicate_guard",
        duration_pre_sec=20,
        duration_post_sec=20,
        sample_step_sec=10,
        seed=23,
    )
    source = discover_and_load_re2_cases(data_dir, systems=["re2-ob", "re2-ss"])
    external = discover_and_load_re2_cases(data_dir, systems=["re2-tt"])
    splits = create_group_stratified_splits(
        source_cases=source,
        external_test_cases=external,
        cv_pool_target_cases=120,
        cal_target_cases=30,
        internal_test_target_cases=30,
        cv_folds=5,
        split_seed=2026,
    )

    with pytest.raises(AssertionError, match="Duplicate case_id"):
        assert_zero_leakage(
            cv_folds=splits.cv_folds,
            calibration=splits.calibration,
            internal_test=splits.internal_test + [splits.internal_test[0]],
            external_test=splits.external_test,
        )
