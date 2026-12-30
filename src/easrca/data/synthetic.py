"""Realistic 270-case RCAEval RE2 synthetic fixture generator for end-to-end verification.

Generates the exact RCAEval RE2 factorial design:
- 3 systems: Online Boutique (`re2-ob`), Sock Shop (`re2-ss`), Train Ticket (`re2-tt`)
- 5 target services x 6 fault types (`cpu`, `mem`, `disk`, `delay`, `loss`, `socket`) x 3 reps = 90 cases/system
- Mimics natural missingness: `re2-ss` naturally lacks distributed trace files, and some
  application services have sparse logs/traces.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np


SYSTEM_SPECS: Dict[str, Dict[str, object]] = {
    "re2ob": {
        "services": [
            "frontend",
            "checkoutservice",
            "cartservice",
            "productcatalogservice",
            "currencyservice",
            "paymentservice",
            "shippingservice",
            "emailservice",
            "recommendationservice",
            "adservice",
        ],
        "target_services": [
            "frontend",
            "checkoutservice",
            "cartservice",
            "productcatalogservice",
            "recommendationservice",
        ],
        "edges": [
            ("frontend", "checkoutservice"),
            ("frontend", "cartservice"),
            ("frontend", "productcatalogservice"),
            ("frontend", "recommendationservice"),
            ("frontend", "adservice"),
            ("checkoutservice", "paymentservice"),
            ("checkoutservice", "shippingservice"),
            ("checkoutservice", "emailservice"),
            ("checkoutservice", "currencyservice"),
            ("recommendationservice", "productcatalogservice"),
        ],
        "has_traces": True,
    },
    "re2ss": {
        "services": [
            "front-end",
            "orders",
            "carts",
            "catalogue",
            "user",
            "payment",
            "shipping",
            "queue-master",
        ],
        "target_services": ["front-end", "orders", "carts", "catalogue", "user"],
        "edges": [
            ("front-end", "orders"),
            ("front-end", "carts"),
            ("front-end", "catalogue"),
            ("front-end", "user"),
            ("orders", "carts"),
            ("orders", "payment"),
            ("orders", "shipping"),
            ("shipping", "queue-master"),
        ],
        "has_traces": False,  # Real RE2-SS naturally lacks distributed traces!
    },
    "re2tt": {
        "services": [
            "ts-preserve-service",
            "ts-order-service",
            "ts-travel-service",
            "ts-route-service",
            "ts-seat-service",
            "ts-security-service",
            "ts-contacts-service",
            "ts-user-service",
            "ts-payment-service",
            "ts-basic-service",
            "ts-station-service",
            "ts-price-service",
        ],
        "target_services": [
            "ts-preserve-service",
            "ts-order-service",
            "ts-travel-service",
            "ts-route-service",
            "ts-seat-service",
        ],
        "edges": [
            ("ts-preserve-service", "ts-order-service"),
            ("ts-preserve-service", "ts-travel-service"),
            ("ts-preserve-service", "ts-security-service"),
            ("ts-preserve-service", "ts-contacts-service"),
            ("ts-preserve-service", "ts-seat-service"),
            ("ts-travel-service", "ts-route-service"),
            ("ts-travel-service", "ts-basic-service"),
            ("ts-basic-service", "ts-station-service"),
            ("ts-basic-service", "ts-price-service"),
            ("ts-order-service", "ts-payment-service"),
            ("ts-order-service", "ts-user-service"),
        ],
        "has_traces": True,
    },
}

FAULT_TYPES = ["cpu", "mem", "disk", "delay", "loss", "socket"]
METRIC_CHANNELS = ["cpu", "mem", "disk", "latency-50", "latency-90", "workload", "socket"]


def _upstream_callers(edges: List[Tuple[str, str]], target: str) -> List[str]:
    return [src for src, dst in edges if dst == target]


def generate_synthetic_re2_dataset(
    output_dir: str | Path,
    duration_pre_sec: int = 90,
    duration_post_sec: int = 90,
    sample_step_sec: int = 5,
    seed: int = 2026,
) -> Path:
    """Write a complete 270-case miniature RE2 dataset in official directory/file layout."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    base_inject_time = 1_700_000_000

    for sys_prefix, spec in SYSTEM_SPECS.items():
        services: List[str] = list(spec["services"])  # type: ignore[arg-type]
        targets: List[str] = list(spec["target_services"])  # type: ignore[arg-type]
        edges: List[Tuple[str, str]] = list(spec["edges"])  # type: ignore[arg-type]
        has_traces: bool = bool(spec["has_traces"])

        for root_svc in targets:
            callers = _upstream_callers(edges, root_svc)
            for fault in FAULT_TYPES:
                for rep in (1, 2, 3):
                    case_dir = out_root / f"{sys_prefix}_{root_svc}_{fault}_{rep}"
                    case_dir.mkdir(parents=True, exist_ok=True)

                    t0 = base_inject_time + int(rng.integers(0, 100_000))
                    (case_dir / "inject_time.txt").write_text(f"{t0}\n", encoding="utf-8")

                    times = np.arange(
                        t0 - duration_pre_sec,
                        t0 + duration_post_sec + sample_step_sec,
                        sample_step_sec,
                        dtype=np.int64,
                    )
                    post_mask = times >= t0
                    n_steps = len(times)

                    # 1. Generate metrics.json (plus one infra metric to test infra filtering)
                    metrics_dict: Dict[str, List[float | None]] = {"time": times.tolist()}
                    for svc in services + [f"{services[0]}-db"]:
                        for ch in METRIC_CHANNELS:
                            base_lvl = float(rng.uniform(15.0, 45.0))
                            noise_sd = float(rng.uniform(1.0, 2.5))
                            vals = rng.normal(base_lvl, noise_sd, size=n_steps)

                            if svc == root_svc:
                                # Primary root-cause signature in matching fault channel + latency
                                if ch == fault or (fault in ("delay", "loss") and "latency" in ch):
                                    vals[post_mask] += float(rng.uniform(35.0, 55.0))
                                    vals[post_mask] += np.linspace(0.0, 12.0, int(np.sum(post_mask)))
                                elif "latency" in ch:
                                    vals[post_mask] += float(rng.uniform(18.0, 30.0))
                                elif ch == "workload" and fault == "loss":
                                    vals[post_mask] -= float(rng.uniform(10.0, 18.0))
                            elif svc in callers:
                                # Secondary backpressure propagation to upstream callers (weaker)
                                if "latency" in ch:
                                    vals[post_mask] += float(rng.uniform(10.0, 18.0))

                            metrics_dict[f"{svc}_{ch}"] = [round(float(v), 4) for v in vals]

                    with (case_dir / "metrics.json").open("w", encoding="utf-8") as mfh:
                        json.dump(metrics_dict, mfh)

                    # 2. Generate logs.csv
                    log_rows: List[Dict[str, object]] = []
                    for svc in services:
                        # Pre-event & post-event normal logs
                        for ts in times[::2]:
                            log_rows.append(
                                {
                                    "timestamp": int(ts),
                                    "service": svc,
                                    "message": f"INFO Request processed successfully in {int(rng.integers(8, 25))} ms",
                                }
                            )
                        if svc == root_svc:
                            post_times = times[post_mask]
                            for ts in post_times:
                                err_msg = {
                                    "cpu": "WARN Worker thread pool starvation CPU throttle exceeded 95%",
                                    "mem": "ERROR OutOfMemoryError GC overhead limit exceeded heap 98%",
                                    "disk": "ERROR IOException No space or high IOPS latency on volume /data",
                                    "delay": "ERROR Upstream socket timeout exceeded 2500 ms deadline",
                                    "loss": "ERROR Packet retransmission spike connection reset by peer",
                                    "socket": "ERROR Too many open files socket descriptor exhaustion",
                                }[fault]
                                log_rows.append(
                                    {
                                        "timestamp": int(ts),
                                        "service": svc,
                                        "message": err_msg,
                                    }
                                )
                        elif svc in callers:
                            for ts in times[post_mask][::2]:
                                log_rows.append(
                                    {
                                        "timestamp": int(ts),
                                        "service": svc,
                                        "message": "WARN Downstream RPC call slow response retrying request",
                                    }
                                )

                    with (case_dir / "logs.csv").open("w", encoding="utf-8", newline="") as lfh:
                        writer = csv.DictWriter(lfh, fieldnames=["timestamp", "service", "message"])
                        writer.writeheader()
                        writer.writerows(log_rows)

                    # 3. Generate traces.csv (if system supports traces)
                    if has_traces:
                        trace_rows: List[Dict[str, object]] = []
                        trace_counter = 0
                        for ts in times:
                            is_post = bool(ts >= t0)
                            trace_counter += 1
                            tid = f"tr_{sys_prefix}_{trace_counter:04d}"
                            # Create parent-child spans along all edges
                            svc_span_map: Dict[str, str] = {}
                            root_entry = edges[0][0]
                            root_span_id = f"sp_{trace_counter}_0"
                            svc_span_map[root_entry] = root_span_id
                            trace_rows.append(
                                {
                                    "traceID": tid,
                                    "spanID": root_span_id,
                                    "parentSpanID": "",
                                    "serviceName": root_entry,
                                    "operationName": "HTTP GET /entry",
                                    "startTime": int(ts),
                                    "duration_ms": round(
                                        float(rng.uniform(120, 260) if (is_post and (root_entry == root_svc or root_entry in callers)) else rng.uniform(15, 35)),
                                        2,
                                    ),
                                    "statusCode": 500 if (is_post and root_entry == root_svc) else 200,
                                }
                            )
                            for e_idx, (src, dst) in enumerate(edges, start=1):
                                parent_sid = svc_span_map.get(src, root_span_id)
                                child_sid = f"sp_{trace_counter}_{e_idx}"
                                svc_span_map.setdefault(dst, child_sid)
                                is_faulty_dst = is_post and (dst == root_svc)
                                dur = (
                                    float(rng.uniform(220.0, 480.0))
                                    if is_faulty_dst
                                    else float(rng.uniform(8.0, 28.0))
                                )
                                status = 500 if (is_faulty_dst and fault in ("loss", "socket", "mem", "disk")) else 200
                                trace_rows.append(
                                    {
                                        "traceID": tid,
                                        "spanID": child_sid,
                                        "parentSpanID": parent_sid,
                                        "serviceName": dst,
                                        "operationName": f"RPC {dst}",
                                        "startTime": int(ts),
                                        "duration_ms": round(dur, 2),
                                        "statusCode": status,
                                    }
                                )

                        with (case_dir / "traces.csv").open("w", encoding="utf-8", newline="") as tfh:
                            writer = csv.DictWriter(
                                tfh,
                                fieldnames=[
                                    "traceID",
                                    "spanID",
                                    "parentSpanID",
                                    "serviceName",
                                    "operationName",
                                    "startTime",
                                    "duration_ms",
                                    "statusCode",
                                ],
                            )
                            writer.writeheader()
                            writer.writerows(trace_rows)

    return out_root
