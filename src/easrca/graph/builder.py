"""Heterogeneous Evidence Graph builder with 6 directed relation types (Section 3.2)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from easrca.data.schema import MetricSeries, TelemetryCase, TraceSpan
from easrca.graph.drain_parser import SelectedLogTemplate, extract_top_k_service_templates
from easrca.graph.features import (
    METRIC_FEATURE_DIM,
    SERVICE_FEATURE_DIM,
    extract_log_numeric_features,
    extract_metric_node_features,
)
from easrca.graph.text_encoder import FrozenTextEncoder


# Relation type IDs (3 forward + 3 inverse, Section 3.2)
REL_CALLS = 0         # service -> service (strictly matched parent-child span in same trace)
REL_CALLED_BY = 1     # service -> service (inverse)
REL_MEASURED_AT = 2   # metric  -> service
REL_HAS_METRIC = 3    # service -> metric  (inverse)
REL_EMITTED_BY = 4    # log     -> service
REL_EMITS_LOG = 5     # service -> log     (inverse)
NUM_RELATIONS = 6


@dataclass
class HeterogeneousEvidenceGraph:
    """Unified node-indexed heterogeneous graph ready for R-GCN message passing.

    Node ordering:
      - `[0 .. N_svc - 1]`: Candidate `service` nodes (in exact `case.candidate_services` order!)
      - `[N_svc .. N_svc + N_met - 1]`: `metric` nodes
      - `[N_svc + N_met .. N_total - 1]`: `log` nodes
    """

    num_service_nodes: int
    num_metric_nodes: int
    num_log_nodes: int
    service_features: np.ndarray   # (N_svc, SERVICE_FEATURE_DIM)
    metric_features: np.ndarray    # (N_met, METRIC_FEATURE_DIM)
    log_features: np.ndarray       # (N_log, D_text + 7)
    edge_index: np.ndarray         # (2, E) int64 [src, dst]
    edge_type: np.ndarray          # (E,) int64 in {0..5}
    call_stats: Dict[Tuple[str, str], Dict[str, float]]
    selected_templates: Dict[str, List[SelectedLogTemplate]]
    metric_node_summaries: Dict[str, List[Tuple[str, float, float]]]  # svc -> [(name, mag_z, miss_post)]


def _derive_strict_calls_from_traces(
    traces: List[TraceSpan],
    candidate_set: set[str],
    inject_time: float,
) -> Dict[Tuple[str, str], Dict[str, float]]:
    """Derive CALLS edges strictly via parent-child span matches within the same traceID.

    Per Section 3.2: 'CALLS edges will be identified via parent-child span matches within
    the same distributed trace, and no calls will be derived for records that do not match
    or cannot be found. Distributed trace records will not be represented by separate nodes.'
    """
    by_trace: Dict[str, Dict[str, TraceSpan]] = defaultdict(dict)
    for sp in traces:
        by_trace[sp.trace_id][sp.span_id] = sp

    pair_durs_pre: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    pair_durs_post: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    pair_errs_post: Dict[Tuple[str, str], int] = defaultdict(int)
    pair_counts: Dict[Tuple[str, str], int] = defaultdict(int)

    for tid, span_map in by_trace.items():
        for sp in span_map.values():
            if not sp.parent_span_id or sp.parent_span_id not in span_map:
                continue
            parent = span_map[sp.parent_span_id]
            caller, callee = parent.service, sp.service
            if caller == callee or caller not in candidate_set or callee not in candidate_set:
                continue
            pair = (caller, callee)
            pair_counts[pair] += 1
            if sp.start_time < inject_time:
                pair_durs_pre[pair].append(sp.duration_ms)
            else:
                pair_durs_post[pair].append(sp.duration_ms)
                if sp.status_code >= 400:
                    pair_errs_post[pair] += 1

    stats: Dict[Tuple[str, str], Dict[str, float]] = {}
    for pair, total_cnt in pair_counts.items():
        pre_d = pair_durs_pre[pair]
        post_d = pair_durs_post[pair]
        med_pre = float(np.median(pre_d)) if pre_d else 0.0
        med_post = float(np.median(post_d)) if post_d else 0.0
        err_rate_post = float(pair_errs_post[pair]) / max(1, len(post_d))
        stats[pair] = {
            "count": float(total_cnt),
            "count_post": float(len(post_d)),
            "med_dur_pre_ms": med_pre,
            "med_dur_post_ms": med_post,
            "err_rate_post": err_rate_post,
        }
    return stats


def build_heterogeneous_evidence_graph(
    case: TelemetryCase,
    text_encoder: FrozenTextEncoder,
    top_k_templates: int = 8,
) -> HeterogeneousEvidenceGraph:
    """Construct the instance-level Heterogeneous Evidence Graph strictly from visible records."""
    candidates = case.candidate_services
    cand_to_idx = {svc: i for i, svc in enumerate(candidates)}
    cand_set = set(candidates)
    n_svc = len(candidates)

    # 1. Derive strict CALLS edges from visible distributed traces
    call_stats = _derive_strict_calls_from_traces(
        traces=case.traces,
        candidate_set=cand_set,
        inject_time=case.inject_time,
    )

    # 2. Extract Metric nodes & MEASURED_AT / HAS_METRIC edges
    valid_metrics: List[MetricSeries] = [m for m in case.metrics if m.service in cand_set]
    n_met = len(valid_metrics)
    met_feats = (
        np.stack([extract_metric_node_features(m, case.inject_time) for m in valid_metrics], axis=0)
        if n_met > 0
        else np.zeros((0, METRIC_FEATURE_DIM), dtype=np.float32)
    )

    metric_summaries: Dict[str, List[Tuple[str, float, float]]] = defaultdict(list)
    for idx, m in enumerate(valid_metrics):
        # Feature[2] is compressed mag_change (*5 recovers robust z-score), Feature[6] is miss_post
        mag_z = float(met_feats[idx, 2] * 5.0)
        miss_post = float(met_feats[idx, 6])
        metric_summaries[m.service].append((m.metric_name, mag_z, miss_post))

    # 3. Parse Logs via Drain & extract Top-K Log nodes per service
    valid_logs = [lg for lg in case.logs if lg.service in cand_set]
    selected_templates = extract_top_k_service_templates(
        logs=valid_logs,
        inject_time=case.inject_time,
        pre_window_sec=case.pre_window_sec,
        post_window_sec=case.post_window_sec,
        top_k=top_k_templates,
    )
    flat_templates: List[SelectedLogTemplate] = []
    for svc in candidates:
        flat_templates.extend(selected_templates.get(svc, []))
    n_log = len(flat_templates)

    if n_log > 0:
        tmpl_texts = [t.template_text for t in flat_templates]
        text_embs = text_encoder.encode_batch(tmpl_texts)
        num_embs = np.stack(
            [
                extract_log_numeric_features(t, case.pre_window_sec, case.post_window_sec)
                for t in flat_templates
            ],
            axis=0,
        )
        log_feats = np.concatenate([text_embs, num_embs], axis=1).astype(np.float32)
    else:
        log_feats = np.zeros((0, text_encoder.embedding_dim + 7), dtype=np.float32)

    # 4. Build edges across all 6 relation types
    src_list: List[int] = []
    dst_list: List[int] = []
    rel_list: List[int] = []

    out_deg = np.zeros(n_svc, dtype=np.float32)
    in_deg = np.zeros(n_svc, dtype=np.float32)
    callee_err_acc = np.zeros(n_svc, dtype=np.float32)
    callee_lat_shift = np.zeros(n_svc, dtype=np.float32)

    for (caller, callee), st in call_stats.items():
        u = cand_to_idx[caller]
        v = cand_to_idx[callee]
        src_list.extend([u, v])
        dst_list.extend([v, u])
        rel_list.extend([REL_CALLS, REL_CALLED_BY])
        out_deg[u] += 1.0
        in_deg[v] += 1.0
        callee_err_acc[v] = max(callee_err_acc[v], st["err_rate_post"])
        lat_ratio = (st["med_dur_post_ms"] - st["med_dur_pre_ms"]) / max(st["med_dur_pre_ms"], 10.0)
        callee_lat_shift[v] = max(callee_lat_shift[v], float(np.clip(lat_ratio, -5.0, 20.0) / 5.0))

    for m_idx, m in enumerate(valid_metrics):
        met_node = n_svc + m_idx
        svc_node = cand_to_idx[m.service]
        src_list.extend([met_node, svc_node])
        dst_list.extend([svc_node, met_node])
        rel_list.extend([REL_MEASURED_AT, REL_HAS_METRIC])

    for l_idx, tmpl in enumerate(flat_templates):
        log_node = n_svc + n_met + l_idx
        svc_node = cand_to_idx[tmpl.service]
        src_list.extend([log_node, svc_node])
        dst_list.extend([svc_node, log_node])
        rel_list.extend([REL_EMITTED_BY, REL_EMITS_LOG])

    # 5. Service node features: explicit modality availability indicators + structural & span summary
    # Zero service-name memorization -> transfers zero-shot across systems (e.g. to Train Ticket)!
    traced_post_svcs = {
        sp.service for sp in case.traces if sp.start_time >= case.inject_time
    }
    logged_post_svcs = {
        lg.service for lg in valid_logs if lg.timestamp >= case.inject_time
    }

    svc_feats = np.zeros((n_svc, SERVICE_FEATURE_DIM), dtype=np.float32)
    for idx, svc in enumerate(candidates):
        svc_m = [m for m in valid_metrics if m.service == svc]
        has_fin_post_m = any(
            np.any(np.isfinite(m.values[m.timestamps >= case.inject_time])) for m in svc_m
        )
        has_any_m = len(svc_m) > 0
        has_post_l = svc in logged_post_svcs
        has_post_t = svc in traced_post_svcs
        nat_no_trace = 1.0 if svc in case.missingness.services_naturally_without_traces else 0.0

        # Max metric anomaly z-score on this service (0 if missing, paired with explicit availability bit!)
        m_z_vals = [abs(z) for _, z, mp in metric_summaries.get(svc, []) if mp < 1.0]
        max_m_z = float(np.clip(max(m_z_vals) if m_z_vals else 0.0, 0.0, 25.0) / 5.0)
        mean_m_miss = (
            float(np.mean([mp for _, _, mp in metric_summaries[svc]]))
            if svc in metric_summaries
            else 1.0
        )
        svc_tmpls = selected_templates.get(svc, [])
        max_log_var = (
            float(np.clip(max(t.variation_score for t in svc_tmpls), 0.0, 50.0) / 10.0)
            if svc_tmpls
            else 0.0
        )

        svc_feats[idx] = np.array(
            [
                1.0 if has_any_m else 0.0,
                1.0 if has_fin_post_m else 0.0,
                1.0 if has_post_l else 0.0,
                1.0 if has_post_t else 0.0,
                nat_no_trace,
                mean_m_miss,
                float(np.log1p(in_deg[idx])),
                float(np.log1p(out_deg[idx])),
                max_m_z,
                max_log_var,
                callee_err_acc[idx],
                callee_lat_shift[idx],
            ],
            dtype=np.float32,
        )

    edge_index = (
        np.array([src_list, dst_list], dtype=np.int64)
        if src_list
        else np.zeros((2, 0), dtype=np.int64)
    )
    edge_type = np.array(rel_list, dtype=np.int64) if rel_list else np.zeros((0,), dtype=np.int64)

    return HeterogeneousEvidenceGraph(
        num_service_nodes=n_svc,
        num_metric_nodes=n_met,
        num_log_nodes=n_log,
        service_features=svc_feats,
        metric_features=met_feats,
        log_features=log_feats,
        edge_index=edge_index,
        edge_type=edge_type,
        call_stats=call_stats,
        selected_templates=selected_templates,
        metric_node_summaries=dict(metric_summaries),
    )
