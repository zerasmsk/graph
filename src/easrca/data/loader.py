"""Universal RCAEval RE2 loader supporting Parquet, JSON, and CSV distributions."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple
import numpy as np

from easrca.data.registry import (
    is_infrastructure_component,
    normalize_service_name,
    resolve_candidate_services,
)
from easrca.data.sanitizer import sanitize_log_records
from easrca.data.schema import (
    LogRecord,
    MetricSeries,
    MissingnessProfile,
    SUFFICIENT,
    TelemetryCase,
    TraceSpan,
)


# Matches e.g. re2ob_checkoutservice_cpu_1 or re2-tt_ts-order-service_delay_2
_CASE_DIR_RE = re.compile(
    r"^(re2-?(?:ob|ss|tt))_([a-zA-Z0-9\-]+)_([a-zA-Z0-9]+)_(\d+)$"
)
_SYSTEM_MAP = {
    "re2ob": "re2-ob",
    "re2-ob": "re2-ob",
    "re2ss": "re2-ss",
    "re2-ss": "re2-ss",
    "re2tt": "re2-tt",
    "re2-tt": "re2-tt",
}


def parse_case_folder_metadata(case_dir: Path) -> Tuple[str, str, str, int]:
    """Extract (system, root_cause, fault_type, repetition) strictly for target_metadata.

    Supports both flat `{benchmark}_{service}_{fault}_{rep}` and nested
    `{system}/{service}_{fault}/{rep}` RCAEval layouts.
    """
    m = _CASE_DIR_RE.match(case_dir.name)
    if m:
        sys_raw, svc_raw, fault_raw, rep_raw = m.groups()
        system = _SYSTEM_MAP.get(sys_raw.lower(), sys_raw.lower())
        svc = normalize_service_name(svc_raw, system=system)
        return system, svc, fault_raw.lower(), int(rep_raw)

    # Try nested layout: e.g. RE2-OB/checkoutservice_cpu/1 (or deeper archive nesting)
    if case_dir.name.isdigit() and "_" in case_dir.parent.name:
        rep = int(case_dir.name)
        svc_raw, fault_raw = case_dir.parent.name.rsplit("_", 1)
        system = ""
        for anc in case_dir.parents:
            cand = anc.name.lower()
            if cand in _SYSTEM_MAP:
                system = _SYSTEM_MAP[cand]
                break
        if system:
            svc = normalize_service_name(svc_raw, system=system)
            return system, svc, fault_raw.lower(), rep

    raise ValueError(f"Unrecognized RCAEval RE2 directory naming: {case_dir}")


def _split_service_and_metric(col_name: str, system: str) -> Tuple[str, str]:
    """Split RCAEval metric column `{service}_{metric}` into canonical `(service, metric)`."""
    if "_" in col_name:
        svc_raw, metric_name = col_name.split("_", 1)
        return normalize_service_name(svc_raw, system=system), metric_name
    return normalize_service_name(col_name, system=system), "value"


def _load_metrics_from_dir(
    case_dir: Path, system: str, t_min: float, t_max: float
) -> List[MetricSeries]:
    series_list: List[MetricSeries] = []
    parquet_path = case_dir / "metrics.parquet"
    json_path = case_dir / "metrics.json"
    csv_candidates = [
        case_dir / "metrics.csv",
        case_dir / "simple_metrics.csv",
        case_dir / "data.csv",
    ]

    if parquet_path.exists():
        import pandas as pd

        df = pd.read_parquet(parquet_path)
        time_col = "time" if "time" in df.columns else df.columns[0]
        ts = df[time_col].to_numpy(dtype=np.float64)
        mask = (ts >= t_min) & (ts <= t_max)
        ts = ts[mask]
        for col in df.columns:
            if col == time_col:
                continue
            svc, mname = _split_service_and_metric(col, system)
            if is_infrastructure_component(svc):
                continue
            vals = df[col].to_numpy(dtype=np.float64)[mask]
            series_list.append(MetricSeries(service=svc, metric_name=mname, timestamps=ts, values=vals))
        return series_list

    if json_path.exists():
        with json_path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        # RCAEval metrics.json maps metric_col -> [[ts, val], ...] or {"time": [...], col: [...]}
        if isinstance(data, dict) and "time" in data:
            ts_all = np.asarray(data["time"], dtype=np.float64)
            mask = (ts_all >= t_min) & (ts_all <= t_max)
            ts = ts_all[mask]
            for col, raw_vals in data.items():
                if col == "time":
                    continue
                svc, mname = _split_service_and_metric(col, system)
                if is_infrastructure_component(svc):
                    continue
                vals = np.asarray(
                    [np.nan if v is None else float(v) for v in raw_vals], dtype=np.float64
                )[mask]
                series_list.append(MetricSeries(service=svc, metric_name=mname, timestamps=ts, values=vals))
        elif isinstance(data, dict):
            for col, pairs in data.items():
                if not pairs:
                    continue
                svc, mname = _split_service_and_metric(col, system)
                if is_infrastructure_component(svc):
                    continue
                ts_arr = np.asarray([float(p[0]) for p in pairs], dtype=np.float64)
                val_arr = np.asarray(
                    [np.nan if p[1] is None else float(p[1]) for p in pairs], dtype=np.float64
                )
                mask = (ts_arr >= t_min) & (ts_arr <= t_max)
                if np.any(mask):
                    series_list.append(
                        MetricSeries(
                            service=svc,
                            metric_name=mname,
                            timestamps=ts_arr[mask],
                            values=val_arr[mask],
                        )
                    )
        return series_list

    for csv_path in csv_candidates:
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh)
                if not reader.fieldnames:
                    return []
                time_col = "time" if "time" in reader.fieldnames else reader.fieldnames[0]
                cols = [c for c in reader.fieldnames if c != time_col]
                ts_buf: List[float] = []
                val_buf: Dict[str, List[float]] = {c: [] for c in cols}
                for row in reader:
                    raw_t = row.get(time_col, "")
                    if raw_t == "":
                        continue
                    t = float(raw_t)
                    if t < t_min or t > t_max:
                        continue
                    ts_buf.append(t)
                    for c in cols:
                        rv = row.get(c, "")
                        val_buf[c].append(np.nan if rv in ("", "NaN", "nan", "None", None) else float(rv))
                ts = np.asarray(ts_buf, dtype=np.float64)
                for c in cols:
                    svc, mname = _split_service_and_metric(c, system)
                    if is_infrastructure_component(svc):
                        continue
                    series_list.append(
                        MetricSeries(
                            service=svc,
                            metric_name=mname,
                            timestamps=ts,
                            values=np.asarray(val_buf[c], dtype=np.float64),
                        )
                    )
            return series_list

    return series_list


def _normalize_timestamp_seconds(val: float) -> float:
    """Normalize ns/us/ms timestamps to Unix seconds."""
    if val > 1e16:
        return val / 1e9
    if val > 1e13:
        return val / 1e6
    if val > 1e11:
        return val / 1e3
    return val


def _normalize_ts_array(arr: np.ndarray) -> np.ndarray:
    """Vectorized normalization of ns/us/ms timestamps to Unix seconds."""
    if arr.size == 0:
        return arr
    med = float(np.nanmedian(arr))
    if med > 1e16:
        return arr / 1e9
    if med > 1e13:
        return arr / 1e6
    if med > 1e11:
        return arr / 1e3
    return arr


def _load_logs_from_dir(
    case_dir: Path,
    system: str,
    t_min: float,
    t_max: float,
    max_logs_per_case: int = 12000,
) -> List[LogRecord]:
    records: List[LogRecord] = []
    parquet_path = case_dir / "logs.parquet"
    csv_path = case_dir / "logs.csv"

    if parquet_path.exists():
        import pandas as pd

        df = pd.read_parquet(parquet_path)
        if df.empty:
            return []
        ts_col = next((c for c in ("timestamp", "time", "ts") if c in df.columns), df.columns[0])
        svc_col = next(
            (c for c in ("service", "container_name", "serviceName") if c in df.columns), None
        )
        msg_col = next((c for c in ("message", "log", "content") if c in df.columns), None)
        if svc_col is None or msg_col is None:
            return []

        ts_num = pd.to_numeric(df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
        ts_sec = _normalize_ts_array(ts_num)
        mask = np.isfinite(ts_sec) & (ts_sec >= t_min) & (ts_sec <= t_max)
        if not np.any(mask):
            return []

        sub = df.loc[mask, [svc_col, msg_col]].copy()
        ts_sub = ts_sec[mask]

        # Deterministic uniform stride if huge log volume (> max_logs_per_case)
        if len(sub) > max_logs_per_case:
            step = max(1, len(sub) // max_logs_per_case)
            sub = sub.iloc[::step]
            ts_sub = ts_sub[::step]

        uniq_raw = sub[svc_col].dropna().astype(str).unique().tolist()
        svc_map = {
            r: normalize_service_name(r, system=system) for r in uniq_raw
        }
        valid_svcs = {
            r: n for r, n in svc_map.items() if n and not is_infrastructure_component(n)
        }

        raw_svcs = sub[svc_col].fillna("").astype(str).tolist()
        msgs = sub[msg_col].fillna("").astype(str).tolist()
        for idx, (t_val, r_svc, msg) in enumerate(zip(ts_sub.tolist(), raw_svcs, msgs)):
            norm_svc = valid_svcs.get(r_svc)
            if norm_svc is None:
                continue
            records.append(
                LogRecord(
                    record_id=f"log_{idx}",
                    timestamp=float(t_val),
                    service=norm_svc,
                    message=msg,
                )
            )
        return sanitize_log_records(records)

    if not csv_path.exists():
        return []

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))

    for idx, row in enumerate(rows):
        raw_ts = row.get("timestamp") or row.get("time") or row.get("ts")
        if raw_ts in (None, ""):
            continue
        try:
            ts = _normalize_timestamp_seconds(float(raw_ts))
        except (ValueError, TypeError):
            continue
        if ts < t_min or ts > t_max:
            continue
        raw_svc = (
            row.get("service")
            or row.get("container_name")
            or row.get("serviceName")
            or ""
        )
        svc = normalize_service_name(str(raw_svc), system=system)
        if not svc or is_infrastructure_component(svc):
            continue
        msg = str(row.get("message") or row.get("log") or row.get("content") or "")
        records.append(
            LogRecord(
                record_id=f"log_{idx}",
                timestamp=ts,
                service=svc,
                message=msg,
            )
        )
    return sanitize_log_records(records)


def _load_traces_from_dir(
    case_dir: Path,
    system: str,
    t_min: float,
    t_max: float,
    max_spans_per_case: int = 25000,
) -> List[TraceSpan]:
    spans: List[TraceSpan] = []
    parquet_path = case_dir / "traces.parquet"
    csv_path = case_dir / "traces.csv"

    if parquet_path.exists():
        import pandas as pd

        df = pd.read_parquet(parquet_path)
        if df.empty:
            return []

        ts_col = next(
            (c for c in ("startTime", "startTimeMillis", "timestamp", "time") if c in df.columns and pd.api.types.is_numeric_dtype(df[c])),
            None,
        )
        if ts_col is None:
            for c in ("startTime", "startTimeMillis", "timestamp"):
                if c in df.columns:
                    ts_col = c
                    break
        if ts_col is None:
            return []

        ts_num = pd.to_numeric(df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
        ts_sec = _normalize_ts_array(ts_num)
        mask = np.isfinite(ts_sec) & (ts_sec >= t_min) & (ts_sec <= t_max)
        if not np.any(mask):
            return []

        sub = df.loc[mask].copy()
        sub["_ts_sec"] = ts_sec[mask]

        tid_col = "traceID" if "traceID" in sub.columns else "trace_id"
        sid_col = "spanID" if "spanID" in sub.columns else "span_id"
        pid_col = next(
            (c for c in ("parentSpanID", "parent_span_id", "references") if c in sub.columns),
            None,
        )
        svc_col = "serviceName" if "serviceName" in sub.columns else "service"
        op_col = "operationName" if "operationName" in sub.columns else "operation"

        # Whole-trace deterministic subsampling when a case has > max_spans_per_case
        # Preserves 100% of parent-child links inside retained traceIDs!
        if len(sub) > max_spans_per_case and tid_col in sub.columns:
            uniq_tids = sub[tid_col].dropna().unique()
            avg_spans_per_trace = max(1.0, len(sub) / max(1, len(uniq_tids)))
            target_traces = max(100, int(max_spans_per_case / avg_spans_per_trace))
            if len(uniq_tids) > target_traces:
                step = max(1, len(uniq_tids) // target_traces)
                keep_tids = set(uniq_tids[::step].tolist())
                sub = sub[sub[tid_col].isin(keep_tids)]

        uniq_raw = sub[svc_col].dropna().astype(str).unique().tolist()
        valid_svcs = {}
        for r in uniq_raw:
            n = normalize_service_name(r, system=system)
            if n and not is_infrastructure_component(n):
                valid_svcs[r] = n

        tids = sub[tid_col].fillna("").astype(str).tolist()
        sids = sub[sid_col].fillna("").astype(str).tolist()
        pids = (
            sub[pid_col].fillna("").astype(str).tolist()
            if pid_col is not None
            else [""] * len(sub)
        )
        r_svcs = sub[svc_col].fillna("").astype(str).tolist()
        ops = (
            sub[op_col].fillna("op").astype(str).tolist()
            if op_col in sub.columns
            else ["op"] * len(sub)
        )

        is_jaeger_us = ("startTime" in sub.columns and "duration_ms" not in sub.columns)
        dur_col = "duration_ms" if "duration_ms" in sub.columns else "duration"
        durs_raw = (
            pd.to_numeric(sub[dur_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
            if dur_col in sub.columns
            else np.zeros(len(sub), dtype=np.float64)
        )
        if is_jaeger_us:
            durs_ms = durs_raw / 1000.0
        else:
            durs_ms = durs_raw

        st_col = "statusCode" if "statusCode" in sub.columns else ("status_code" if "status_code" in sub.columns else None)
        if st_col is not None:
            st_num = pd.to_numeric(sub[st_col], errors="coerce").fillna(200.0).to_numpy(dtype=np.int64)
            # Map OpenTelemetry/gRPC 0 -> 200 OK, and gRPC error codes 1..16 -> 500
            st_norm = np.where(st_num == 0, 200, np.where((st_num > 0) & (st_num < 100), 500, st_num))
            statuses = st_norm.tolist()
        else:
            statuses = [200] * len(sub)

        ts_list = sub["_ts_sec"].tolist()
        for tid, sid, pid, r_svc, op, ts_v, d_ms, st_v in zip(
            tids, sids, pids, r_svcs, ops, ts_list, durs_ms.tolist(), statuses
        ):
            norm_svc = valid_svcs.get(r_svc)
            if norm_svc is None or not tid or not sid:
                continue
            clean_pid = "" if pid in ("None", "nan", "NaN", "<NA>") else pid.strip()
            spans.append(
                TraceSpan(
                    trace_id=tid.strip(),
                    span_id=sid.strip(),
                    parent_span_id=clean_pid,
                    service=norm_svc,
                    operation=op,
                    start_time=float(ts_v),
                    duration_ms=float(d_ms),
                    status_code=int(st_v),
                )
            )
        return spans

    if not csv_path.exists():
        return []

    with csv_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        rows = list(csv.DictReader(fh))

    for row in rows:
        raw_ts = (
            row.get("startTime")
            or row.get("startTimeMillis")
            or row.get("timestamp")
            or row.get("time")
        )
        if raw_ts in (None, ""):
            continue
        try:
            ts = _normalize_timestamp_seconds(float(raw_ts))
        except (ValueError, TypeError):
            continue
        if ts < t_min or ts > t_max:
            continue
        raw_svc = row.get("serviceName") or row.get("service") or ""
        svc = normalize_service_name(str(raw_svc), system=system)
        if not svc or is_infrastructure_component(svc):
            continue
        trace_id = str(row.get("traceID") or row.get("trace_id") or "").strip()
        span_id = str(row.get("spanID") or row.get("span_id") or "").strip()
        parent_id = str(
            row.get("parentSpanID") or row.get("parent_span_id") or row.get("references") or ""
        ).strip()
        if parent_id in ("None", "nan", "NaN", "<NA>"):
            parent_id = ""
        op = str(row.get("operationName") or row.get("operation") or "op")
        raw_dur = float(row.get("duration") or row.get("duration_ms") or 0.0)
        dur_ms = raw_dur / 1000.0 if ("startTime" in row and "duration_ms" not in row and raw_dur > 1000.0) else raw_dur
        try:
            raw_st = row.get("statusCode") if row.get("statusCode") not in (None, "") else row.get("status_code", 200)
            status = int(float(raw_st))
            if status == 0:
                status = 200
            elif 0 < status < 100:
                status = 500
        except (ValueError, TypeError):
            status = 500 if "err" in str(row.get("statusCode", "")).lower() else 200
        if trace_id and span_id:
            spans.append(
                TraceSpan(
                    trace_id=trace_id,
                    span_id=span_id,
                    parent_span_id=parent_id,
                    service=svc,
                    operation=op,
                    start_time=ts,
                    duration_ms=dur_ms,
                    status_code=status,
                )
            )
    return spans


def load_case_directory(
    case_dir: Path,
    pre_window_sec: float = 300.0,
    post_window_sec: float = 300.0,
) -> TelemetryCase:
    """Load a single RCAEval RE2 failure instance directory without synthetic imputation."""
    inject_file = case_dir / "inject_time.txt"
    if not inject_file.exists():
        raise FileNotFoundError(f"Missing inject_time.txt in {case_dir}")

    inject_time = _normalize_timestamp_seconds(float(inject_file.read_text(encoding="utf-8").strip()))
    system, root_cause, fault_type, repetition = parse_case_folder_metadata(case_dir)

    t_min = inject_time - pre_window_sec
    t_max = inject_time + post_window_sec

    metrics = _load_metrics_from_dir(case_dir, system, t_min, t_max)
    logs = _load_logs_from_dir(case_dir, system, t_min, t_max)
    traces = _load_traces_from_dir(case_dir, system, t_min, t_max)

    observed_svcs = (
        {m.service for m in metrics}
        | {l.service for l in logs}
        | {s.service for s in traces}
    )
    candidates = resolve_candidate_services(system=system, observed_services=observed_svcs)

    traced_svcs = {s.service for s in traces}
    svcs_no_traces = [c for c in candidates if c not in traced_svcs]

    missing_profile = MissingnessProfile(
        natural_missing_metrics=(len(metrics) == 0),
        natural_missing_logs=(len(logs) == 0),
        natural_missing_traces=(len(traces) == 0),
        services_naturally_without_traces=svcs_no_traces,
    )

    # Neutral, process-independent opaque case_id.  Python's built-in ``hash``
    # is intentionally randomized between processes, which would otherwise
    # change split manifests and annotation identifiers from run to run.
    stable_key = f"{system}\x1f{root_cause}\x1f{fault_type}\x1f{repetition}"
    case_token = hashlib.sha256(stable_key.encode("utf-8")).hexdigest()[:12]
    opaque_id = f"{system}_case_{case_token}_r{repetition}"

    return TelemetryCase(
        case_id=opaque_id,
        system=system,
        inject_time=inject_time,
        pre_window_sec=pre_window_sec,
        post_window_sec=post_window_sec,
        candidate_services=candidates,
        metrics=metrics,
        logs=logs,
        traces=traces,
        missingness=missing_profile,
        view_type="orig",
        sufficiency_label=SUFFICIENT,
        root_cause=root_cause,
        fault_type=fault_type,
        repetition=repetition,
    )


def discover_and_load_re2_cases(
    data_root: str | Path,
    systems: Optional[List[str]] = None,
    pre_window_sec: float = 300.0,
    post_window_sec: float = 300.0,
) -> List[TelemetryCase]:
    """Recursively discover all case directories containing `inject_time.txt`."""
    root = Path(data_root)
    if not root.exists():
        raise FileNotFoundError(f"Data root does not exist: {root}")

    allowed = set(systems) if systems else None
    case_dirs = sorted(p.parent for p in root.rglob("inject_time.txt"))
    cases: List[TelemetryCase] = []
    for cdir in case_dirs:
        try:
            system, _, _, _ = parse_case_folder_metadata(cdir)
        except ValueError:
            continue
        if allowed is not None and system not in allowed:
            continue
        cases.append(
            load_case_directory(
                cdir,
                pre_window_sec=pre_window_sec,
                post_window_sec=post_window_sec,
            )
        )
    return cases
