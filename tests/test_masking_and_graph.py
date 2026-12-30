"""Tests for raw-record masking, strict parent-child CALLS derivation, and graph construction."""

from __future__ import annotations

import numpy as np

from easrca.data.masking import apply_raw_telemetry_mask
from easrca.data.schema import LogRecord, MetricSeries, TelemetryCase, TraceSpan
from easrca.graph.builder import REL_CALLS, REL_CALLED_BY, build_heterogeneous_evidence_graph
from easrca.graph.summary import build_textual_evidence_summaries
from easrca.graph.text_encoder import FrozenTextEncoder
from easrca.utils.reproducibility import stable_seed


def _make_sample_case() -> TelemetryCase:
    ts = np.array([90.0, 95.0, 100.0, 105.0, 110.0], dtype=np.float64)
    metrics = [
        MetricSeries("frontend", "latency-50", ts, np.array([10.0, 11.0, 45.0, 50.0, 55.0])),
        MetricSeries("cartservice", "cpu", ts, np.array([20.0, 21.0, 88.0, 92.0, 95.0])),
    ]
    logs = [
        LogRecord("l1", 95.0, "frontend", "INFO Request ok in 12 ms"),
        LogRecord("l2", 105.0, "cartservice", "ERROR Worker CPU throttle exceeded 95%"),
    ]
    traces = [
        # Matched parent-child in trace tr_1 -> frontend CALLS cartservice
        TraceSpan("tr_1", "s_root", "", "frontend", "GET /", 102.0, 150.0, 200),
        TraceSpan("tr_1", "s_child", "s_root", "cartservice", "GetCart", 102.0, 140.0, 500),
        # Unmatched parentSpanID in trace tr_2 -> MUST NOT derive any CALLS edge!
        TraceSpan("tr_2", "s_orphan", "missing_parent", "emailservice", "Send", 104.0, 20.0, 200),
    ]
    return TelemetryCase(
        case_id="re2-ob_case_0000001_r1",
        system="re2-ob",
        inject_time=100.0,
        pre_window_sec=20.0,
        post_window_sec=20.0,
        candidate_services=["cartservice", "emailservice", "frontend"],
        metrics=metrics,
        logs=logs,
        traces=traces,
        root_cause="cartservice",
        fault_type="cpu",
    )


def test_strict_calls_edges_do_not_hallucinate_orphan_spans() -> None:
    case = _make_sample_case()
    enc = FrozenTextEncoder(model_name="hash_64", embedding_dim=64)
    g = build_heterogeneous_evidence_graph(case, enc, top_k_templates=4)

    assert ("frontend", "cartservice") in g.call_stats
    assert ("frontend", "emailservice") not in g.call_stats
    assert ("cartservice", "emailservice") not in g.call_stats

    # Exactly 1 CALLS and 1 CALLED_BY edge
    assert int(np.sum(g.edge_type == REL_CALLS)) == 1
    assert int(np.sum(g.edge_type == REL_CALLED_BY)) == 1

    prompt = build_textual_evidence_summaries(case, g)
    # emailservice has no metrics -> explicitly marked UNOBSERVED
    email_idx = case.candidate_services.index("emailservice")
    assert "Metrics=UNOBSERVED" in prompt.service_blocks[email_idx]


def test_raw_masking_regenerates_clean_graph_without_zero_imputation() -> None:
    case = _make_sample_case()
    rng = np.random.default_rng(123)
    masked = apply_raw_telemetry_mask(case, "trace_tail_sampling", severity=1.0, rng=rng)
    assert len(masked.traces) == 0

    enc = FrozenTextEncoder(model_name="hash_64", embedding_dim=64)
    g = build_heterogeneous_evidence_graph(masked, enc, top_k_templates=4)
    assert len(g.call_stats) == 0
    assert int(np.sum(g.edge_type == REL_CALLS)) == 0


def test_stable_seed_and_raw_masking_are_reproducible() -> None:
    case = _make_sample_case()
    seed = stable_seed(2026, case.case_id, "trace_sampling_10pct")
    first = apply_raw_telemetry_mask(
        case, "metric_channel_drop", severity=0.5, rng=np.random.default_rng(seed)
    )
    second = apply_raw_telemetry_mask(
        case, "metric_channel_drop", severity=0.5, rng=np.random.default_rng(seed)
    )
    assert first.missingness.removed_metric_series == second.missingness.removed_metric_series
    assert [m.metric_name for m in first.metrics] == [m.metric_name for m in second.metrics]
    assert np.isclose(stable_seed(1, "case", "mask"), stable_seed(1, "case", "mask"))
    assert stable_seed(1, "case", "mask") != stable_seed(2, "case", "mask")
