"""Computational cost profiler tracking latency, token consumption, and GPU peak VRAM."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List
import numpy as np


@dataclass
class InferenceCostRecord:
    case_id: str
    latency_ms: float
    prompt_tokens: int
    graph_tokens: int
    peak_gpu_mem_mb: float


@dataclass
class CostProfiler:
    records: List[InferenceCostRecord] = field(default_factory=list)
    _start_time: float = 0.0

    def start_case(self) -> None:
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
        except ImportError:
            pass
        self._start_time = time.perf_counter()

    def end_case(self, case_id: str, prompt_tokens: int, graph_tokens: int) -> InferenceCostRecord:
        peak_mb = 0.0
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                peak_mb = float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        except ImportError:
            pass
        elapsed_ms = (time.perf_counter() - self._start_time) * 1000.0
        rec = InferenceCostRecord(
            case_id=case_id,
            latency_ms=elapsed_ms,
            prompt_tokens=int(prompt_tokens),
            graph_tokens=int(graph_tokens),
            peak_gpu_mem_mb=peak_mb,
        )
        self.records.append(rec)
        return rec

    def summarize(self) -> Dict[str, float]:
        if not self.records:
            return {
                "mean_latency_ms": 0.0,
                "p95_latency_ms": 0.0,
                "mean_prompt_tokens": 0.0,
                "mean_graph_tokens": 0.0,
                "mean_total_tokens": 0.0,
                "max_gpu_mem_mb": 0.0,
            }
        lat = np.array([r.latency_ms for r in self.records], dtype=np.float64)
        ptok = np.array([r.prompt_tokens for r in self.records], dtype=np.float64)
        gtok = np.array([r.graph_tokens for r in self.records], dtype=np.float64)
        mem = np.array([r.peak_gpu_mem_mb for r in self.records], dtype=np.float64)
        return {
            "mean_latency_ms": float(np.mean(lat)),
            "p95_latency_ms": float(np.percentile(lat, 95)),
            "mean_prompt_tokens": float(np.mean(ptok)),
            "mean_graph_tokens": float(np.mean(gtok)),
            "mean_total_tokens": float(np.mean(ptok + gtok)),
            "max_gpu_mem_mb": float(np.max(mem)),
        }
