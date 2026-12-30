"""Raw telemetry masking prior to graph and textual summary construction (Section 3.2 & 3.5)."""

from __future__ import annotations

import copy
from typing import List
import numpy as np

from easrca.data.schema import (
    INSUFFICIENT,
    LogRecord,
    MetricSeries,
    MissingnessProfile,
    TelemetryCase,
    TraceSpan,
)


def apply_raw_telemetry_mask(
    case: TelemetryCase,
    mechanism: str,
    severity: float,
    rng: np.random.Generator,
) -> TelemetryCase:
    """Apply realistic missing-data masks directly to raw telemetry records BEFORE
    constructing heterogeneous graphs or textual summaries.

    Supported mechanisms:
      - "none": Returns unmodified shallow-copied records.
      - "trace_tail_sampling": Drops `severity` fraction of distributed traces/spans.
      - "metric_channel_drop": Drops `severity` fraction of metric channels across services.
      - "service_blackout": Drops all post-event records for `severity` fraction of services.
      - "temporal_gap": Masks a contiguous `severity` fraction of the post-event window.
    """
    if mechanism == "none" or severity <= 0.0:
        cloned = copy.deepcopy(case)
        cloned.missingness.simulated_mechanism = "none"
        cloned.missingness.simulated_severity = 0.0
        return cloned

    severity = float(np.clip(severity, 0.0, 1.0))
    metrics_out: List[MetricSeries] = []
    logs_out: List[LogRecord] = []
    traces_out: List[TraceSpan] = []

    orig_m_count = len(case.metrics)
    orig_l_count = len(case.logs)
    orig_t_count = len(case.traces)

    if mechanism == "trace_tail_sampling":
        metrics_out = copy.deepcopy(case.metrics)
        logs_out = copy.deepcopy(case.logs)
        # Drop entire traces + random individual span loss to mimic head/tail sampling + collector loss
        trace_ids = sorted({s.trace_id for s in case.traces})
        keep_trace_prob = max(0.0, 1.0 - severity)
        kept_traces = {tid for tid in trace_ids if rng.random() < keep_trace_prob}
        span_keep_prob = 0.0 if severity >= 1.0 else max(0.0, 1.0 - severity * 0.25)
        for sp in case.traces:
            if sp.trace_id in kept_traces and rng.random() < span_keep_prob:
                traces_out.append(copy.deepcopy(sp))

    elif mechanism == "metric_channel_drop":
        logs_out = copy.deepcopy(case.logs)
        traces_out = copy.deepcopy(case.traces)
        for m in case.metrics:
            if rng.random() >= severity:
                metrics_out.append(copy.deepcopy(m))

    elif mechanism == "service_blackout":
        n_drop = max(1, int(round(len(case.candidate_services) * severity)))
        blackout_svcs = set(
            rng.choice(case.candidate_services, size=min(n_drop, len(case.candidate_services)), replace=False)
        )
        t0 = case.inject_time
        for m in case.metrics:
            mc = copy.deepcopy(m)
            if mc.service in blackout_svcs:
                # Agent crash post-event: values become NaN (never zero-imputed!)
                post_mask = mc.timestamps >= t0
                mc.values = mc.values.copy()
                mc.values[post_mask] = np.nan
            metrics_out.append(mc)
        for lg in case.logs:
            if lg.service in blackout_svcs and lg.timestamp >= t0:
                continue
            logs_out.append(copy.deepcopy(lg))
        for sp in case.traces:
            if sp.service in blackout_svcs and sp.start_time >= t0:
                continue
            traces_out.append(copy.deepcopy(sp))

    elif mechanism == "temporal_gap":
        t0 = case.inject_time
        gap_dur = case.post_window_sec * severity
        max_start_offset = max(1.0, case.post_window_sec - gap_dur)
        gap_start = t0 + float(rng.uniform(0.0, max_start_offset * 0.5))
        gap_end = gap_start + gap_dur

        for m in case.metrics:
            mc = copy.deepcopy(m)
            gap_mask = (mc.timestamps >= gap_start) & (mc.timestamps <= gap_end)
            mc.values = mc.values.copy()
            mc.values[gap_mask] = np.nan
            metrics_out.append(mc)
        for lg in case.logs:
            if gap_start <= lg.timestamp <= gap_end:
                continue
            logs_out.append(copy.deepcopy(lg))
        for sp in case.traces:
            if gap_start <= sp.start_time <= gap_end:
                continue
            traces_out.append(copy.deepcopy(sp))
    else:
        raise ValueError(f"Unsupported missingness mechanism: {mechanism}")

    # Check if root-cause evidence was completely wiped out in post-event window
    rc = case.root_cause
    t0 = case.inject_time
    rc_has_post_metric = any(
        m.service == rc and np.any(np.isfinite(m.values[m.timestamps >= t0]))
        for m in metrics_out
    )
    rc_has_post_log = any(lg.service == rc and lg.timestamp >= t0 for lg in logs_out)
    rc_has_post_trace = any(sp.service == rc and sp.start_time >= t0 for sp in traces_out)

    new_suff = case.sufficiency_label
    if rc is not None and not (rc_has_post_metric or rc_has_post_log or rc_has_post_trace):
        new_suff = INSUFFICIENT

    prof = MissingnessProfile(
        natural_missing_metrics=case.missingness.natural_missing_metrics,
        natural_missing_logs=case.missingness.natural_missing_logs,
        natural_missing_traces=case.missingness.natural_missing_traces,
        services_naturally_without_traces=list(case.missingness.services_naturally_without_traces),
        simulated_mechanism=mechanism,
        simulated_severity=severity,
        removed_metric_series=max(0, orig_m_count - len(metrics_out)),
        removed_log_records=max(0, orig_l_count - len(logs_out)),
        removed_trace_spans=max(0, orig_t_count - len(traces_out)),
    )

    return TelemetryCase(
        case_id=case.case_id,
        system=case.system,
        inject_time=case.inject_time,
        pre_window_sec=case.pre_window_sec,
        post_window_sec=case.post_window_sec,
        candidate_services=list(case.candidate_services),
        metrics=metrics_out,
        logs=logs_out,
        traces=traces_out,
        missingness=prof,
        view_type=f"masked_{mechanism}",
        view_id=f"{case.case_id}__masked_{mechanism}_{int(severity*100)}",
        sufficiency_label=new_suff,
        label_source=case.label_source,
        root_cause=case.root_cause,
        fault_type=case.fault_type,
        repetition=case.repetition,
        group_id=case.group_id,
    )
