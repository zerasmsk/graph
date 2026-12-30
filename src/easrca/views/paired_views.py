"""Matched paired evidence views (`orig`, `preserved`, `critical_missing`) & `random_pruned`.

Implements Section 3.4:
'During training, the same fault case will be divided into three views: original records,
reduced records where distinguishing information is preserved, and records where critical
evidence is missing. The reduced views will be matched in terms of record quantity and type.'
"""

from __future__ import annotations

import copy
from typing import List, Tuple
import numpy as np

from easrca.data.schema import (
    INSUFFICIENT,
    LogRecord,
    MetricSeries,
    MissingnessProfile,
    SUFFICIENT,
    TelemetryCase,
    TraceSpan,
)
from easrca.data.labels import require_human_label


def _metric_salience(m: MetricSeries, inject_time: float) -> float:
    pre = m.values[m.timestamps < inject_time]
    post = m.values[m.timestamps >= inject_time]
    pre_f = pre[np.isfinite(pre)]
    post_f = post[np.isfinite(post)]
    if len(pre_f) == 0 or len(post_f) == 0:
        return 0.0
    q75, q25 = np.percentile(pre_f, [75, 25])
    scale = max(float(q75 - q25), float(np.std(pre_f)), 1e-3)
    return float(abs(np.median(post_f) - np.median(pre_f)) / scale)


def _is_diagnostic_log(lg: LogRecord, root_cause: str | None, inject_time: float) -> bool:
    if lg.timestamp < inject_time:
        return False
    upper = lg.message.upper()
    has_sev = any(k in upper for k in ("ERROR", "WARN", "EXCEPTION", "TIMEOUT", "FAIL", "EXCEEDED", "EXHAUSTION"))
    return bool(lg.service == root_cause or has_sev)


def _is_diagnostic_span(sp: TraceSpan, root_cause: str | None, inject_time: float) -> bool:
    if sp.start_time < inject_time:
        return False
    return bool(sp.service == root_cause or sp.status_code >= 400 or sp.duration_ms >= 100.0)


def _clone_view(
    base: TelemetryCase,
    metrics: List[MetricSeries],
    logs: List[LogRecord],
    traces: List[TraceSpan],
    view_type: str,
    sufficiency_label: str,
    label_source: str = "silver_rule",
) -> TelemetryCase:
    prof = MissingnessProfile(
        natural_missing_metrics=base.missingness.natural_missing_metrics,
        natural_missing_logs=base.missingness.natural_missing_logs,
        natural_missing_traces=base.missingness.natural_missing_traces,
        services_naturally_without_traces=list(base.missingness.services_naturally_without_traces),
        simulated_mechanism=f"paired_{view_type}",
        simulated_severity=0.0,
        removed_metric_series=len(base.metrics) - len(metrics),
        removed_log_records=len(base.logs) - len(logs),
        removed_trace_spans=len(base.traces) - len(traces),
    )
    return TelemetryCase(
        case_id=base.case_id,
        system=base.system,
        inject_time=base.inject_time,
        pre_window_sec=base.pre_window_sec,
        post_window_sec=base.post_window_sec,
        candidate_services=list(base.candidate_services),
        metrics=copy.deepcopy(metrics),
        logs=copy.deepcopy(logs),
        traces=copy.deepcopy(traces),
        missingness=prof,
        view_type=view_type,
        view_id=f"{base.case_id}__{view_type}",
        sufficiency_label=sufficiency_label,
        label_source=label_source,
        root_cause=base.root_cause,
        fault_type=base.fault_type,
        repetition=base.repetition,
        group_id=base.group_id,
    )


def verify_original_sufficiency(case: TelemetryCase) -> str:
    """Even complete records are not automatically deemed sufficient (Section 3.4).

    Checks whether the original record set actually contains discernible post-event evidence
    for the root-cause service; if natural missingness wiped out all signals on `root_cause`,
    labels it `insufficient`.
    """
    rc = case.root_cause
    if rc is None:
        return case.sufficiency_label
    t0 = case.inject_time

    rc_metrics = [m for m in case.metrics if m.service == rc]
    has_salient_m = any(_metric_salience(m, t0) >= 2.0 for m in rc_metrics)
    has_diag_l = any(
        lg.service == rc and _is_diagnostic_log(lg, rc, t0) for lg in case.logs
    )
    has_diag_t = any(
        sp.service == rc and _is_diagnostic_span(sp, rc, t0) for sp in case.traces
    )
    if has_salient_m or has_diag_l or has_diag_t:
        return SUFFICIENT
    return INSUFFICIENT


def generate_paired_views(
    case: TelemetryCase,
    rng: np.random.Generator,
    strategy: str = "matched",
    metric_drop_fraction: float = 0.35,
    log_drop_fraction: float = 0.40,
    trace_drop_fraction: float = 0.40,
    sufficiency_label_source: str = "silver_rule",
    sufficiency_annotations: dict[str, str] | None = None,
) -> Tuple[TelemetryCase, TelemetryCase, TelemetryCase]:
    """Produce `(v_orig, v_preserved, v_critical_missing)` strictly matched in record count
    and modality (`len(metrics)`, `len(logs)`, `len(traces)` are identical between the two
    reduced views!).

    If `strategy == 'random_pruning'` (ablation on p. 18), both reduced views drop the exact
    same budget randomly rather than separating harmless vs critical records.
    """
    if sufficiency_label_source not in {"silver_rule", "human_adjudicated"}:
        raise ValueError(
            "sufficiency_label_source must be 'silver_rule' or 'human_adjudicated'."
        )

    orig_suff = verify_original_sufficiency(case)
    v_orig = _clone_view(
        case,
        case.metrics,
        case.logs,
        case.traces,
        "orig",
        orig_suff,
        label_source=sufficiency_label_source,
    )

    rc = case.root_cause
    t0 = case.inject_time

    # Partition records into critical (diagnostic of root cause) vs harmless (background/non-root)
    crit_m = [i for i, m in enumerate(case.metrics) if m.service == rc or _metric_salience(m, t0) >= 3.0]
    harm_m = [i for i in range(len(case.metrics)) if i not in set(crit_m)]

    crit_l = [i for i, lg in enumerate(case.logs) if lg.service == rc or _is_diagnostic_log(lg, rc, t0)]
    harm_l = [i for i in range(len(case.logs)) if i not in set(crit_l)]

    crit_t = [i for i, sp in enumerate(case.traces) if sp.service == rc or _is_diagnostic_span(sp, rc, t0)]
    harm_t = [i for i in range(len(case.traces)) if i not in set(crit_t)]

    # Exact matched removal budgets (B_M, B_L, B_T) feasible for BOTH views!
    # In critical_missing, we must drop ALL root-cause evidence if feasible, matched by harmless drops in preserved.
    rc_m_indices = [i for i, m in enumerate(case.metrics) if m.service == rc]
    rc_l_indices = [i for i, lg in enumerate(case.logs) if lg.service == rc and lg.timestamp >= t0]
    rc_t_indices = [i for i, sp in enumerate(case.traces) if sp.service == rc and sp.start_time >= t0]

    target_b_m = max(len(rc_m_indices), int(round(len(case.metrics) * metric_drop_fraction)))
    b_m = min(target_b_m, len(harm_m), len(case.metrics))

    target_b_l = max(len(rc_l_indices), int(round(len(case.logs) * log_drop_fraction)))
    b_l = min(target_b_l, len(harm_l), len(case.logs))

    target_b_t = max(len(rc_t_indices), int(round(len(case.traces) * trace_drop_fraction)))
    b_t = min(target_b_t, len(harm_t), len(case.traces))

    if strategy == "random_pruning":
        all_m = np.arange(len(case.metrics))
        all_l = np.arange(len(case.logs))
        all_t = np.arange(len(case.traces))

        drop_m_1 = set(rng.choice(all_m, size=b_m, replace=False).tolist()) if b_m > 0 else set()
        drop_l_1 = set(rng.choice(all_l, size=b_l, replace=False).tolist()) if b_l > 0 else set()
        drop_t_1 = set(rng.choice(all_t, size=b_t, replace=False).tolist()) if b_t > 0 else set()

        drop_m_2 = set(rng.choice(all_m, size=b_m, replace=False).tolist()) if b_m > 0 else set()
        drop_l_2 = set(rng.choice(all_l, size=b_l, replace=False).tolist()) if b_l > 0 else set()
        drop_t_2 = set(rng.choice(all_t, size=b_t, replace=False).tolist()) if b_t > 0 else set()

        m1 = [m for i, m in enumerate(case.metrics) if i not in drop_m_1]
        l1 = [lg for i, lg in enumerate(case.logs) if i not in drop_l_1]
        t1 = [sp for i, sp in enumerate(case.traces) if i not in drop_t_1]

        m2 = [m for i, m in enumerate(case.metrics) if i not in drop_m_2]
        l2 = [lg for i, lg in enumerate(case.logs) if i not in drop_l_2]
        t2 = [sp for i, sp in enumerate(case.traces) if i not in drop_t_2]

        v1 = _clone_view(
            case,
            m1,
            l1,
            t1,
            "random_pruned_a",
            verify_original_sufficiency(case),
            label_source=sufficiency_label_source,
        )
        v1.sufficiency_label = verify_original_sufficiency(v1)
        v2 = _clone_view(
            case,
            m2,
            l2,
            t2,
            "random_pruned_b",
            verify_original_sufficiency(case),
            label_source=sufficiency_label_source,
        )
        v2.sufficiency_label = verify_original_sufficiency(v2)
        views = (v_orig, v1, v2)
        if sufficiency_label_source == "human_adjudicated":
            labels = sufficiency_annotations or {}
            for view in views:
                view.sufficiency_label = require_human_label(
                    labels, view.view_id, view.case_id
                )
        return views

    # 1. Preserved view: drop (b_m, b_l, b_t) strictly from harmless records
    drop_m_pres = set(rng.choice(harm_m, size=b_m, replace=False).tolist()) if b_m > 0 else set()
    drop_l_pres = set(rng.choice(harm_l, size=b_l, replace=False).tolist()) if b_l > 0 else set()
    drop_t_pres = set(rng.choice(harm_t, size=b_t, replace=False).tolist()) if b_t > 0 else set()

    m_pres = [m for i, m in enumerate(case.metrics) if i not in drop_m_pres]
    l_pres = [lg for i, lg in enumerate(case.logs) if i not in drop_l_pres]
    t_pres = [sp for i, sp in enumerate(case.traces) if i not in drop_t_pres]
    v_pres = _clone_view(
        case,
        m_pres,
        l_pres,
        t_pres,
        "preserved",
        orig_suff,
        label_source=sufficiency_label_source,
    )

    # 2. Critical-missing view: prioritize dropping root-cause records first, then salient records,
    # padding from harmless if needed so total removed count is IDENTICAL (b_m, b_l, b_t)!
    def _pick_critical_drops(
        rc_idxs: List[int], crit_idxs: List[int], harm_idxs: List[int], budget: int
    ) -> set[int]:
        if budget <= 0:
            return set()
        ordered: List[int] = list(rc_idxs)
        rc_set = set(rc_idxs)
        extra_crit = [i for i in crit_idxs if i not in rc_set]
        rng.shuffle(extra_crit)
        ordered.extend(extra_crit)
        extra_harm = [i for i in harm_idxs if i not in set(ordered)]
        rng.shuffle(extra_harm)
        ordered.extend(extra_harm)
        return set(ordered[:budget])

    drop_m_crit = _pick_critical_drops(rc_m_indices, crit_m, harm_m, b_m)
    drop_l_crit = _pick_critical_drops(rc_l_indices, crit_l, harm_l, b_l)
    drop_t_crit = _pick_critical_drops(rc_t_indices, crit_t, harm_t, b_t)

    m_crit = [m for i, m in enumerate(case.metrics) if i not in drop_m_crit]
    l_crit = [lg for i, lg in enumerate(case.logs) if i not in drop_l_crit]
    t_crit = [sp for i, sp in enumerate(case.traces) if i not in drop_t_crit]

    v_crit = _clone_view(
        case,
        m_crit,
        l_crit,
        t_crit,
        "critical_missing",
        INSUFFICIENT,
        label_source=sufficiency_label_source,
    )
    # Double check: if b_m/b_l/b_t couldn't remove all rc evidence (rare edge case), verify
    v_crit.sufficiency_label = verify_original_sufficiency(v_crit)

    views = (v_orig, v_pres, v_crit)
    if sufficiency_label_source == "human_adjudicated":
        labels = sufficiency_annotations or {}
        for view in views:
            view.sufficiency_label = require_human_label(
                labels, view.view_id, view.case_id
            )
    return views
