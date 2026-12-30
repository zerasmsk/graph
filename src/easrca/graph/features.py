"""Node and edge numerical feature extractors without synthetic zero-imputation."""

from __future__ import annotations

from typing import List
import numpy as np

from easrca.data.schema import MetricSeries
from easrca.graph.drain_parser import SelectedLogTemplate


METRIC_CATEGORIES = ("cpu", "mem", "disk", "latency", "workload", "loss", "socket", "other")
METRIC_FEATURE_DIM = 8 + len(METRIC_CATEGORIES)  # 16 features
SERVICE_FEATURE_DIM = 12


def classify_metric_category(metric_name: str) -> int:
    m = metric_name.lower()
    if "cpu" in m:
        return 0
    if "mem" in m:
        return 1
    if "disk" in m or "fs" in m or "io" in m:
        return 2
    if "lat" in m or "rt" in m or "duration" in m or "delay" in m:
        return 3
    if "workload" in m or "rps" in m or "qps" in m or "req" in m:
        return 4
    if "loss" in m or "drop" in m or "retrans" in m:
        return 5
    if "sock" in m or "conn" in m or "fd" in m:
        return 6
    return 7


def extract_metric_node_features(series: MetricSeries, inject_time: float) -> np.ndarray:
    """Compute reference level, magnitude of change, peak deviation, post-event trend,
    and missingness ratios strictly from finite observed points (no synthetic zero-filling).
    """
    ts = series.timestamps
    vals = series.values

    pre_mask = ts < inject_time
    post_mask = ts >= inject_time

    pre_vals_raw = vals[pre_mask]
    post_vals_raw = vals[post_mask]

    miss_pre = 1.0 if len(pre_vals_raw) == 0 else float(np.mean(~np.isfinite(pre_vals_raw)))
    miss_post = 1.0 if len(post_vals_raw) == 0 else float(np.mean(~np.isfinite(post_vals_raw)))

    pre_fin = pre_vals_raw[np.isfinite(pre_vals_raw)]
    post_fin = post_vals_raw[np.isfinite(post_vals_raw)]
    post_ts_fin = ts[post_mask][np.isfinite(post_vals_raw)]

    completely_missing = 1.0 if (len(pre_fin) == 0 and len(post_fin) == 0) else 0.0

    if len(pre_fin) > 0:
        ref_med = float(np.median(pre_fin))
        q75, q25 = np.percentile(pre_fin, [75, 25])
        ref_iqr = float(max(q75 - q25, np.std(pre_fin), 1e-3))
    elif len(post_fin) > 0:
        ref_med = float(np.median(post_fin))
        q75, q25 = np.percentile(post_fin, [75, 25])
        ref_iqr = float(max(q75 - q25, np.std(post_fin), 1e-3))
    else:
        ref_med = 0.0
        ref_iqr = 1.0

    if len(post_fin) > 0 and len(pre_fin) > 0:
        post_med = float(np.median(post_fin))
        mag_change = (post_med - ref_med) / ref_iqr
        peak_dev = float(np.max(np.abs(post_fin - ref_med))) / ref_iqr
    elif len(post_fin) > 0:
        mag_change = 0.0
        peak_dev = float(np.max(np.abs(post_fin - ref_med))) / ref_iqr
    else:
        mag_change = 0.0
        peak_dev = 0.0

    # Post-event trend slope normalized by ref_iqr
    if len(post_fin) >= 3:
        t_norm = (post_ts_fin - post_ts_fin[0]) / max(float(post_ts_fin[-1] - post_ts_fin[0]), 1.0)
        slope = float(np.polyfit(t_norm, (post_fin - ref_med) / ref_iqr, 1)[0])
    else:
        slope = 0.0

    # Smooth squash of unbounded robust z-scores to prevent exploding gradients on extreme spikes
    ref_lvl_compressed = float(np.arcsinh(ref_med / 100.0))
    scale_compressed = float(np.arcsinh(ref_iqr / 100.0))
    mag_compressed = float(np.clip(mag_change, -25.0, 25.0) / 5.0)
    peak_compressed = float(np.clip(peak_dev, 0.0, 35.0) / 5.0)
    slope_compressed = float(np.clip(slope, -20.0, 20.0) / 5.0)

    cat_onehot = np.zeros(len(METRIC_CATEGORIES), dtype=np.float32)
    cat_onehot[classify_metric_category(series.metric_name)] = 1.0

    numeric = np.array(
        [
            ref_lvl_compressed,
            scale_compressed,
            mag_compressed,
            peak_compressed,
            slope_compressed,
            miss_pre,
            miss_post,
            completely_missing,
        ],
        dtype=np.float32,
    )
    return np.concatenate([numeric, cat_onehot], axis=0)


def extract_log_numeric_features(
    tmpl: SelectedLogTemplate,
    pre_window_sec: float,
    post_window_sec: float,
) -> np.ndarray:
    """Numerical statistics paired with frozen template embedding for log nodes."""
    is_err = 1.0 if any(k in tmpl.template_text.upper() for k in ("ERROR", "EXCEPTION", "FAIL", "FATAL", "TIMEOUT")) else 0.0
    is_warn = 1.0 if "WARN" in tmpl.template_text.upper() else 0.0
    return np.array(
        [
            float(np.log1p(tmpl.count_pre)),
            float(np.log1p(tmpl.count_post)),
            float(np.clip(tmpl.variation_score, 0.0, 50.0) / 10.0),
            float(tmpl.first_ts_offset / max(pre_window_sec, 1.0)),
            float(tmpl.last_ts_offset / max(post_window_sec, 1.0)),
            is_err,
            is_warn,
        ],
        dtype=np.float32,
    )
