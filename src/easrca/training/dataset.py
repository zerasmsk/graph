"""Precomputed graph + textual prompt dataset cache for fast epoch iteration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple
import numpy as np

from easrca.config import ExperimentConfig
from easrca.data.schema import TelemetryCase
from easrca.graph.builder import HeterogeneousEvidenceGraph, build_heterogeneous_evidence_graph
from easrca.graph.summary import SerializedCasePrompt, build_textual_evidence_summaries
from easrca.graph.text_encoder import FrozenTextEncoder
from easrca.data.labels import load_sufficiency_annotations, require_human_label
from easrca.utils.reproducibility import stable_seed
from easrca.views.paired_views import generate_paired_views, verify_original_sufficiency


@dataclass
class PreparedViewItem:
    case: TelemetryCase
    graph: HeterogeneousEvidenceGraph
    prompt: SerializedCasePrompt


@dataclass
class PreparedTripletItem:
    orig: PreparedViewItem
    preserved: PreparedViewItem
    critical: PreparedViewItem
    # Random-pruned views are supervised augmentation views, not semantically
    # paired preserved/critical views. This flag prevents applying pair-specific
    # consistency or sensitivity targets to an invalid pair.
    paired_objectives_enabled: bool = True
    augmentation_strategy: str = "matched"


def prepare_single_view(
    case: TelemetryCase,
    text_encoder: FrozenTextEncoder,
    cfg: ExperimentConfig,
) -> PreparedViewItem:
    if case.label_source != "human_adjudicated" and case.view_type == "orig":
        case.sufficiency_label = verify_original_sufficiency(case)
    g = build_heterogeneous_evidence_graph(
        case=case,
        text_encoder=text_encoder,
        top_k_templates=cfg.data.top_k_log_templates,
    )
    p = build_textual_evidence_summaries(
        case=case,
        graph=g,
        max_service_chars=cfg.llm.max_service_summary_chars,
    )
    return PreparedViewItem(case=case, graph=g, prompt=p)


def build_training_triplets(
    train_cases: Sequence[TelemetryCase],
    text_encoder: FrozenTextEncoder,
    cfg: ExperimentConfig,
    seed: int,
) -> List[PreparedTripletItem]:
    """Generate paired 3-view triplets from raw training cases, regenerating graphs &
    textual summaries strictly from each masked view's visible records (Section 3.2 & 3.4).
    """
    annotations = None
    if cfg.data.sufficiency_label_source == "human_adjudicated":
        if not cfg.data.sufficiency_annotations_path:
            raise ValueError(
                "human_adjudicated supervision requires data.sufficiency_annotations_path."
            )
        annotations = load_sufficiency_annotations(cfg.data.sufficiency_annotations_path)
    triplets: List[PreparedTripletItem] = []
    for c in train_cases:
        rng = np.random.default_rng(stable_seed(seed, c.case_id, "training_views"))
        strategy = cfg.views.strategy
        if (
            strategy == "matched"
            and cfg.views.train_random_pruning_probability > 0.0
            and rng.random() < cfg.views.train_random_pruning_probability
        ):
            strategy = "random_pruning"
        v_orig, v_pres, v_crit = generate_paired_views(
            case=c,
            rng=rng,
            strategy=strategy,
            metric_drop_fraction=cfg.views.metric_drop_fraction,
            log_drop_fraction=cfg.views.log_drop_fraction,
            trace_drop_fraction=cfg.views.trace_drop_fraction,
            sufficiency_label_source=cfg.data.sufficiency_label_source,
            sufficiency_annotations=annotations,
        )
        triplets.append(
            PreparedTripletItem(
                orig=prepare_single_view(v_orig, text_encoder, cfg),
                preserved=prepare_single_view(v_pres, text_encoder, cfg),
                critical=prepare_single_view(v_crit, text_encoder, cfg),
                paired_objectives_enabled=(strategy == "matched"),
                augmentation_strategy=strategy,
            )
        )
    return triplets


def build_eval_views(
    cases: Sequence[TelemetryCase],
    text_encoder: FrozenTextEncoder,
    cfg: ExperimentConfig,
    include_paired_eval: bool = False,
    seed: int = 42,
) -> List[PreparedViewItem]:
    """Prepare evaluation views (either single visible view or full 3-view diagnostic set)."""
    annotations = None
    if cfg.data.sufficiency_label_source == "human_adjudicated":
        if not cfg.data.sufficiency_annotations_path:
            raise ValueError(
                "human_adjudicated supervision requires data.sufficiency_annotations_path."
            )
        annotations = load_sufficiency_annotations(cfg.data.sufficiency_annotations_path)
    items: List[PreparedViewItem] = []
    for c in cases:
        if include_paired_eval:
            rng = np.random.default_rng(stable_seed(seed, c.case_id, "evaluation_views"))
            v_orig, v_pres, v_crit = generate_paired_views(
                case=c,
                rng=rng,
                strategy="matched",
                metric_drop_fraction=cfg.views.metric_drop_fraction,
                log_drop_fraction=cfg.views.log_drop_fraction,
                trace_drop_fraction=cfg.views.trace_drop_fraction,
                sufficiency_label_source=cfg.data.sufficiency_label_source,
                sufficiency_annotations=annotations,
            )
            for v in (v_orig, v_pres, v_crit):
                items.append(prepare_single_view(v, text_encoder, cfg))
        else:
            if cfg.data.sufficiency_label_source == "human_adjudicated":
                c.sufficiency_label = require_human_label(
                    annotations or {}, c.view_id, c.case_id
                )
                c.label_source = "human_adjudicated"
            items.append(prepare_single_view(c, text_encoder, cfg))
    return items
