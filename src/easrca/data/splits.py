"""Group-stratified splitting with locked Internal Held-Out Test, Calibration, K-Fold CV, and External OOD Test."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple
import numpy as np

from easrca.data.schema import TelemetryCase


@dataclass
class DatasetSplits:
    """Complete zero-leakage partition of RCAEval RE2:
    - `cv_pool`: 120 source cases (40 groups) partitioned into `cv_folds`
    - `cv_folds`: K group-stratified `(fold_train, fold_val)` pairs (e.g. 5 folds of 96 / 24)
    - `train` & `dev`: Primary fold (`cv_folds[0]`) used for the 3-run-seed training & early stopping
    - `calibration`: 30 source cases (10 groups) locked strictly for threshold tau* & temperature scaling
    - `internal_test`: 30 source cases (10 groups) locked as Internal Held-Out Test (OB + SS)
    - `external_test`: 90 external cases (30 groups) locked as External OOD Test (Train Ticket)
    """

    cv_pool: List[TelemetryCase]
    cv_folds: List[Tuple[List[TelemetryCase], List[TelemetryCase]]]
    train: List[TelemetryCase]
    dev: List[TelemetryCase]
    calibration: List[TelemetryCase]
    internal_test: List[TelemetryCase]
    external_test: List[TelemetryCase] = field(default_factory=list)


def split_group_train_dev_calibration(
    cases: Sequence[TelemetryCase],
    dev_fraction: float,
    calibration_fraction: float,
    seed: int,
) -> Tuple[List[TelemetryCase], List[TelemetryCase], List[TelemetryCase]]:
    """Create disjoint inner train/dev/calibration partitions by group.

    This helper is intended for nested CV only. The outer validation fold must
    be passed separately and is never used here. Every repetition of a
    service-fault group therefore remains in exactly one inner partition.
    """
    if not 0.0 <= dev_fraction < 1.0 or not 0.0 <= calibration_fraction < 1.0:
        raise ValueError("Inner split fractions must be in [0, 1).")
    if dev_fraction + calibration_fraction >= 1.0:
        raise ValueError("Inner dev and calibration fractions must sum to less than 1.")

    groups: Dict[str, List[TelemetryCase]] = defaultdict(list)
    for case in cases:
        if not case.group_id:
            raise ValueError(f"Case {case.case_id} lacks group_id for inner splitting.")
        groups[case.group_id].append(case)
    if len(groups) < 3:
        raise ValueError("At least three groups are required for train/dev/calibration splitting.")

    rng = np.random.default_rng(seed)
    group_ids = list(rng.permutation(sorted(groups.keys())))
    n_groups = len(group_ids)
    n_cal = max(1, int(round(n_groups * calibration_fraction)))
    n_dev = max(1, int(round(n_groups * dev_fraction)))
    if n_cal + n_dev >= n_groups:
        n_dev = max(1, n_groups - n_cal - 1)
    if n_cal + n_dev >= n_groups:
        n_cal = max(1, n_groups - n_dev - 1)

    cal_ids = set(group_ids[:n_cal])
    dev_ids = set(group_ids[n_cal : n_cal + n_dev])
    train_ids = set(group_ids[n_cal + n_dev :])

    train = [case for gid in sorted(train_ids) for case in groups[gid]]
    dev = [case for gid in sorted(dev_ids) for case in groups[gid]]
    calibration = [case for gid in sorted(cal_ids) for case in groups[gid]]
    return train, dev, calibration


def create_group_stratified_splits(
    source_cases: Sequence[TelemetryCase],
    external_test_cases: Sequence[TelemetryCase],
    cv_pool_target_cases: int = 120,
    cal_target_cases: int = 30,
    internal_test_target_cases: int = 30,
    cv_folds: int = 5,
    split_seed: int = 2026,
) -> DatasetSplits:
    """Partition source cases (Online Boutique + Sock Shop = 180 cases, 60 groups)
    using a FIXED `split_seed` into:
      1. Locked `internal_test` (30 cases = 10 groups, stratified across systems & fault types)
      2. Locked `calibration`   (30 cases = 10 groups, stratified across systems & fault types)
      3. `cv_pool`              (120 cases = 40 groups) -> split into `cv_folds` Group-Stratified CV folds!

    All repetitions of any `group_id = {system}::{root_cause}::{fault_type}` remain strictly
    in the same partition across every split and CV fold.
    """
    rng = np.random.default_rng(split_seed)

    groups: Dict[str, List[TelemetryCase]] = defaultdict(list)
    for case in source_cases:
        if not case.group_id:
            raise ValueError(f"Case {case.case_id} lacks group_id for group-safe splitting.")
        groups[case.group_id].append(case)

    if not groups:
        raise ValueError("No source cases provided for splitting.")

    # Stratify group_ids by (system, fault_type)
    strata: Dict[str, List[str]] = defaultdict(list)
    for gid, gcases in groups.items():
        skey = f"{gcases[0].system}::{gcases[0].fault_type}"
        strata[skey].append(gid)

    shuffled_strata = {
        skey: list(rng.permutation(sorted(strata[skey]))) for skey in sorted(strata.keys())
    }
    skeys = sorted(shuffled_strata.keys())

    total_target = float(cv_pool_target_cases + cal_target_cases + internal_test_target_cases)
    total_groups = len(groups)
    n_int_test_groups = max(1, int(round(total_groups * (internal_test_target_cases / total_target))))
    n_cal_groups = max(1, int(round(total_groups * (cal_target_cases / total_target))))

    internal_test_gids = set()
    cal_gids = set()

    # Round-robin stratified draw for locked Internal Held-Out Test
    idx = 0
    while len(internal_test_gids) < n_int_test_groups and any(shuffled_strata.values()):
        sk = skeys[idx % len(skeys)]
        if shuffled_strata[sk]:
            internal_test_gids.add(shuffled_strata[sk].pop())
        idx += 1

    # Round-robin stratified draw for locked Calibration
    while len(cal_gids) < n_cal_groups and any(shuffled_strata.values()):
        sk = skeys[idx % len(skeys)]
        if shuffled_strata[sk]:
            cal_gids.add(shuffled_strata[sk].pop())
        idx += 1

    # Remaining groups form the K-Fold CV Pool, ordered across strata for balanced K-fold assignment
    cv_gids_stratified: List[str] = []
    while any(shuffled_strata.values()):
        sk = skeys[idx % len(skeys)]
        if shuffled_strata[sk]:
            cv_gids_stratified.append(shuffled_strata[sk].pop())
        idx += 1

    k_eff = max(2, min(cv_folds, len(cv_gids_stratified)))
    fold_val_gids: List[set[str]] = [set() for _ in range(k_eff)]
    for i, gid in enumerate(cv_gids_stratified):
        fold_val_gids[i % k_eff].add(gid)

    cv_pool_cases: List[TelemetryCase] = []
    cal_cases: List[TelemetryCase] = []
    internal_test_cases: List[TelemetryCase] = []

    for gid in sorted(groups.keys()):
        if gid in internal_test_gids:
            internal_test_cases.extend(groups[gid])
        elif gid in cal_gids:
            cal_cases.extend(groups[gid])
        else:
            cv_pool_cases.extend(groups[gid])

    folds: List[Tuple[List[TelemetryCase], List[TelemetryCase]]] = []
    for f_idx in range(k_eff):
        val_set = fold_val_gids[f_idx]
        f_train: List[TelemetryCase] = []
        f_val: List[TelemetryCase] = []
        for gid in sorted(cv_gids_stratified):
            if gid in val_set:
                f_val.extend(groups[gid])
            else:
                f_train.extend(groups[gid])
        folds.append((f_train, f_val))

    assert_zero_leakage(
        cv_folds=folds,
        calibration=cal_cases,
        internal_test=internal_test_cases,
        external_test=list(external_test_cases),
    )

    primary_train, primary_dev = folds[0]
    return DatasetSplits(
        cv_pool=cv_pool_cases,
        cv_folds=folds,
        train=primary_train,
        dev=primary_dev,
        calibration=cal_cases,
        internal_test=internal_test_cases,
        external_test=list(external_test_cases),
    )


def assert_zero_leakage(
    cv_folds: Sequence[Tuple[Sequence[TelemetryCase], Sequence[TelemetryCase]]],
    calibration: Sequence[TelemetryCase],
    internal_test: Sequence[TelemetryCase],
    external_test: Sequence[TelemetryCase],
) -> None:
    """Verify strict group disjointness across all CV folds, calibration, internal held-out test,
    and external OOD test.
    """
    # Group IDs intentionally repeat across the three RCAEval repetitions, so
    # group-level checks alone cannot catch a duplicated case copied into a
    # different locked partition. Check both case and view identifiers too.
    locked_partitions = {
        "calibration": list(calibration),
        "internal_test": list(internal_test),
        "external_test": list(external_test),
    }
    for name, cases in locked_partitions.items():
        case_ids = [c.case_id for c in cases]
        view_ids = [c.view_id for c in cases]
        if len(case_ids) != len(set(case_ids)):
            raise AssertionError(f"Duplicate case_id inside {name} partition.")
        if len(view_ids) != len(set(view_ids)):
            raise AssertionError(f"Duplicate view_id inside {name} partition.")

    locked_names = list(locked_partitions)
    for i, left_name in enumerate(locked_names):
        for right_name in locked_names[i + 1 :]:
            left = locked_partitions[left_name]
            right = locked_partitions[right_name]
            left_case_ids = {c.case_id for c in left}
            right_case_ids = {c.case_id for c in right}
            if left_case_ids & right_case_ids:
                raise AssertionError(
                    f"Case ID leakage between {left_name} and {right_name}: "
                    f"{left_case_ids & right_case_ids}"
                )
            left_view_ids = {c.view_id for c in left}
            right_view_ids = {c.view_id for c in right}
            if left_view_ids & right_view_ids:
                raise AssertionError(
                    f"View ID leakage between {left_name} and {right_name}: "
                    f"{left_view_ids & right_view_ids}"
                )

    g_cal = {c.group_id for c in calibration}
    g_int = {c.group_id for c in internal_test}
    g_ext = {c.group_id for c in external_test}

    if g_cal & g_int:
        raise AssertionError(f"Leakage between calibration and internal_test: {g_cal & g_int}")

    all_cv_val_union: set[str] = set()
    all_cv_val_case_ids: set[str] = set()
    all_cv_val_view_ids: set[str] = set()
    locked_case_ids = {
        c.case_id for cases in locked_partitions.values() for c in cases
    }
    locked_view_ids = {
        c.view_id for cases in locked_partitions.values() for c in cases
    }
    for f_idx, (f_tr, f_va) in enumerate(cv_folds):
        g_tr = {c.group_id for c in f_tr}
        g_va = {c.group_id for c in f_va}
        if g_tr & g_va:
            raise AssertionError(f"Fold {f_idx} train/val group leakage: {g_tr & g_va}")
        if (g_tr | g_va) & g_cal:
            raise AssertionError(f"Fold {f_idx} leaks into calibration!")
        if (g_tr | g_va) & g_int:
            raise AssertionError(f"Fold {f_idx} leaks into internal held-out test!")
        if all_cv_val_union & g_va:
            raise AssertionError(f"Validation folds overlap at fold {f_idx}!")
        all_cv_val_union |= g_va

        val_case_ids = {c.case_id for c in f_va}
        val_view_ids = {c.view_id for c in f_va}
        if all_cv_val_case_ids & val_case_ids:
            raise AssertionError(f"Validation case IDs overlap at fold {f_idx}!")
        if all_cv_val_view_ids & val_view_ids:
            raise AssertionError(f"Validation view IDs overlap at fold {f_idx}!")
        if val_case_ids & locked_case_ids or val_view_ids & locked_view_ids:
            raise AssertionError(f"Fold {f_idx} leaks case/view IDs into a locked partition.")
        all_cv_val_case_ids |= val_case_ids
        all_cv_val_view_ids |= val_view_ids

    g_source_all = all_cv_val_union | g_cal | g_int
    if g_source_all & g_ext:
        raise AssertionError("Leakage between source partitions and external OOD test!")

    source_systems = {
        c.system
        for c in list(calibration) + list(internal_test) + [ x for f in cv_folds for x in f[1] ]
    }
    test_systems = {c.system for c in external_test}
    if source_systems & test_systems:
        raise AssertionError(f"Target system leakage into source splits: {source_systems & test_systems}")
