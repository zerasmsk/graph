"""Core telemetry data structures for RCAEval RE2 instances and evidence views."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np


SUFFICIENT = "sufficient"
INSUFFICIENT = "insufficient"
UNDECIDED = "undecided"


@dataclass
class MetricSeries:
    service: str
    metric_name: str  # e.g. "cpu", "mem", "disk", "latency-50", "workload", "socket"
    timestamps: np.ndarray  # float64 unix seconds
    values: np.ndarray      # float64 (may contain NaN for missing samples; NEVER zero-filled)


@dataclass
class LogRecord:
    record_id: str
    timestamp: float
    service: str
    message: str


@dataclass
class TraceSpan:
    trace_id: str
    span_id: str
    parent_span_id: str
    service: str
    operation: str
    start_time: float
    duration_ms: float
    status_code: int = 200


@dataclass
class MissingnessProfile:
    # Natural missingness inherent to the raw dataset (e.g. RE2-SS lacking traces)
    natural_missing_metrics: bool = False
    natural_missing_logs: bool = False
    natural_missing_traces: bool = False
    services_naturally_without_traces: List[str] = field(default_factory=list)
    # Simulated missingness applied during experiments/views
    simulated_mechanism: str = "none"
    simulated_severity: float = 0.0
    removed_metric_series: int = 0
    removed_log_records: int = 0
    removed_trace_spans: int = 0


@dataclass
class TelemetryCase:
    """Represents a raw or masked telemetry view of an RCAEval RE2 failure instance.

    NOTE: Ground-truth fields (`root_cause`, `fault_type`, `group_id`) are stored
    strictly in `target_metadata` and NEVER accessed by feature/graph/prompt builders.
    """

    case_id: str
    system: str                    # "re2-ob", "re2-ss", "re2-tt"
    inject_time: float             # Alarm / fault injection timestamp t0
    pre_window_sec: float
    post_window_sec: float
    candidate_services: List[str]  # Sorted canonical application services
    metrics: List[MetricSeries]
    logs: List[LogRecord]
    traces: List[TraceSpan]
    missingness: MissingnessProfile = field(default_factory=MissingnessProfile)

    # View & supervision metadata (kept isolated from model inputs)
    view_type: str = "orig"        # "orig" | "preserved" | "critical_missing" | "random_pruned"
    view_id: str = ""
    sufficiency_label: str = SUFFICIENT  # "sufficient" | "insufficient" | "undecided"
    label_source: str = "silver_rule"    # "human_adjudicated" | "silver_rule"

    # Ground-truth labels (strictly isolated from input builders)
    root_cause: Optional[str] = None
    fault_type: Optional[str] = None
    repetition: int = 1
    group_id: str = ""             # "{system}::{root_cause}::{fault_type}"

    def __post_init__(self) -> None:
        if not self.view_id:
            self.view_id = f"{self.case_id}__{self.view_type}"
        if not self.group_id and self.root_cause and self.fault_type:
            self.group_id = f"{self.system}::{self.root_cause}::{self.fault_type}"

    @property
    def root_cause_index(self) -> int:
        if self.root_cause is None or self.root_cause not in self.candidate_services:
            return -1
        return self.candidate_services.index(self.root_cause)
