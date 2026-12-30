"""Tests for R-GCN + Graph-LLM architecture, zero-shot candidate count transfer, and 4-objective loss."""

from __future__ import annotations

import numpy as np
import torch

from easrca.config import load_config
from easrca.data.schema import INSUFFICIENT, LogRecord, MetricSeries, SUFFICIENT, TelemetryCase
from easrca.graph.builder import build_heterogeneous_evidence_graph
from easrca.graph.text_encoder import FrozenTextEncoder
from easrca.models.graph_llm import EvidenceAwareGraphLLM
from easrca.training.losses import compute_four_objective_triplet_loss


def _dummy_case(services: list[str], rc: str, suff: str) -> TelemetryCase:
    ts = np.array([90.0, 95.0, 100.0, 105.0], dtype=np.float64)
    metrics = [
        MetricSeries(s, "cpu", ts, np.array([20.0, 21.0, 80.0 if s == rc else 22.0, 85.0 if s == rc else 21.0]))
        for s in services
    ]
    logs = [LogRecord(f"l_{i}", 102.0, s, "ERROR spike" if s == rc else "INFO ok") for i, s in enumerate(services)]
    return TelemetryCase(
        case_id="dummy_case",
        system="re2-ob",
        inject_time=100.0,
        pre_window_sec=20.0,
        post_window_sec=20.0,
        candidate_services=sorted(services),
        metrics=metrics,
        logs=logs,
        traces=[],
        sufficiency_label=suff,
        root_cause=rc,
        fault_type="cpu",
    )


def test_graph_llm_zero_shot_variable_service_count_and_masked_rca_loss() -> None:
    cfg = load_config("configs/smoke_test.yaml")
    device = torch.device("cpu")
    model = EvidenceAwareGraphLLM(cfg=cfg, device=device)
    enc = FrozenTextEncoder(model_name=cfg.graph.text_encoder_name, embedding_dim=cfg.graph.text_embedding_dim)

    # Source case with 4 services vs External OOD case with 9 unseen services
    c_src = _dummy_case(["svc_a", "svc_b", "svc_c", "svc_d"], "svc_b", SUFFICIENT)
    c_ood = _dummy_case([f"tt_svc_{i}" for i in range(9)], "tt_svc_3", SUFFICIENT)

    g_src = build_heterogeneous_evidence_graph(c_src, enc, top_k_templates=3)
    g_ood = build_heterogeneous_evidence_graph(c_ood, enc, top_k_templates=3)

    out_src = model.forward_instance(c_src, g_src)
    out_ood = model.forward_instance(c_ood, g_ood)
    assert out_src.service_probs.shape == (4,)
    assert out_ood.service_probs.shape == (9,)
    assert torch.isclose(out_ood.service_probs.sum(), torch.tensor(1.0), atol=1e-5)

    # Verify root-cause cross-entropy is strictly ZERO when all views are INSUFFICIENT!
    c_insuff = _dummy_case(["svc_a", "svc_b", "svc_c"], "svc_a", INSUFFICIENT)
    g_insuff = build_heterogeneous_evidence_graph(c_insuff, enc, top_k_templates=3)
    o1 = model.forward_instance(c_insuff, g_insuff)
    o2 = model.forward_instance(c_insuff, g_insuff)
    o3 = model.forward_instance(c_insuff, g_insuff)

    loss_bd = compute_four_objective_triplet_loss(
        o1, INSUFFICIENT, o2, INSUFFICIENT, o3, INSUFFICIENT, root_cause_idx=0, tcfg=cfg.training
    )
    assert float(loss_bd.l_rca.item()) == 0.0
    loss_bd.total.backward()

    # Random-pruned augmentation views are not semantically paired; pair-specific
    # consistency/sensitivity losses must therefore be disabled explicitly.
    random_aug_loss = compute_four_objective_triplet_loss(
        o1,
        INSUFFICIENT,
        o2,
        INSUFFICIENT,
        o3,
        INSUFFICIENT,
        root_cause_idx=0,
        tcfg=cfg.training,
        enable_paired_objectives=False,
    )
    assert float(random_aug_loss.l_cons.item()) == 0.0
    assert float(random_aug_loss.l_sens.item()) == 0.0
