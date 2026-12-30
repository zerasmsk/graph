"""Concise textual evidence summary generator strictly from visible records (Section 3.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from easrca.data.sanitizer import assert_no_leakage_in_text
from easrca.data.schema import TelemetryCase
from easrca.graph.builder import HeterogeneousEvidenceGraph


@dataclass
class SerializedCasePrompt:
    preamble: str
    service_blocks: List[str]   # 1-to-1 aligned with `case.candidate_services`
    epilogue: str


def build_textual_evidence_summaries(
    case: TelemetryCase,
    graph: HeterogeneousEvidenceGraph,
    max_service_chars: int = 320,
) -> SerializedCasePrompt:
    """Serialize visible telemetry & explicit availability status per candidate service.

    Crucially (Section 3.1): missing channels are explicitly flagged as `MISSING/UNOBSERVED`
    so the LLM never treats absence of telemetry as proof of error-free operation.
    """
    has_any_m = len(case.metrics) > 0
    has_any_l = len(case.logs) > 0
    has_any_t = len(case.traces) > 0

    preamble = (
        "Task: Selective microservice root cause diagnosis under potentially incomplete telemetry.\n"
        f"System candidate count: {len(case.candidate_services)} | "
        f"Instance modalities visible: Metrics={'YES' if has_any_m else 'MISSING'}, "
        f"Logs={'YES' if has_any_l else 'MISSING'}, "
        f"Traces={'YES' if has_any_t else 'MISSING'}.\n"
        "Note: Unobserved telemetry does NOT imply healthy operation.\n"
    )

    blocks: List[str] = []
    for idx, svc in enumerate(case.candidate_services):
        # 1. Metrics summary
        m_items = graph.metric_node_summaries.get(svc, [])
        obs_m = [(name, z) for name, z, mp in m_items if mp < 1.0]
        if not m_items or not obs_m:
            m_str = "Metrics=UNOBSERVED"
        else:
            top_m = sorted(obs_m, key=lambda x: abs(x[1]), reverse=True)[:3]
            m_str = "Metrics[" + ", ".join(f"{n}:{z:+.1f}z" for n, z in top_m) + "]"

        # 2. Logs summary
        tmpls = graph.selected_templates.get(svc, [])
        if not tmpls:
            l_str = "Logs=UNOBSERVED"
        else:
            top_t = tmpls[0]
            short_msg = top_t.template_text[:75]
            l_str = f"Logs[pre={top_t.count_pre},post={top_t.count_post}: {short_msg}]"

        # 3. Trace calls summary
        in_calls = [
            (u, st) for (u, v), st in graph.call_stats.items() if v == svc
        ]
        out_calls = [
            (v, st) for (u, v), st in graph.call_stats.items() if u == svc
        ]
        if not in_calls and not out_calls:
            t_str = "Traces=UNOBSERVED"
        else:
            in_desc = (
                f"in={len(in_calls)}(max_post={max(s['med_dur_post_ms'] for _, s in in_calls):.0f}ms,"
                f"err={max(s['err_rate_post'] for _, s in in_calls):.0%})"
                if in_calls
                else "in=0"
            )
            out_desc = f"out={len(out_calls)}"
            t_str = f"Calls[{in_desc},{out_desc}]"

        body = f"Svc#{idx} ({svc}): {m_str} | {l_str} | {t_str}"
        if len(body) > max_service_chars:
            body = body[: max_service_chars - 3] + "..."
        assert_no_leakage_in_text(body, context=f"service_summary[{svc}]")
        blocks.append(body)

    epilogue = (
        "Evaluate each candidate service's root-cause probability and estimate whether "
        "visible evidence is sufficient for a definitive diagnosis."
    )
    assert_no_leakage_in_text(preamble, context="preamble")
    return SerializedCasePrompt(preamble=preamble, service_blocks=blocks, epilogue=epilogue)
