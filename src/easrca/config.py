"""Typed configuration loader with base_config inheritance for reproducible experiments."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Dict, List
import copy
import yaml


@dataclass
class DataConfig:
    data_root: str = "data/rcaeval_re2"
    source_systems: List[str] = field(default_factory=lambda: ["re2-ob", "re2-ss"])
    external_test_systems: List[str] = field(default_factory=lambda: ["re2-tt"])
    cv_pool_cases: int = 120         # 40 groups -> Group-Stratified K-Fold CV (96 train / 24 val per fold)
    calibration_cases: int = 30      # 10 groups -> Locked source calibration set
    internal_test_cases: int = 30    # 10 groups -> Locked Internal Held-Out Test set (OB + SS)
    cv_folds: int = 5
    run_cv: bool = True
    pre_window_sec: int = 300
    post_window_sec: int = 300
    top_k_log_templates: int = 8
    pilot_annotation_cases: int = 30
    # Evidence-sufficiency supervision. ``silver_rule`` preserves the current
    # reproducible rule-based labels; ``human_adjudicated`` requires a complete
    # view-id -> label JSON mapping and fails fast when a label is missing.
    sufficiency_label_source: str = "silver_rule"
    sufficiency_annotations_path: str = ""


@dataclass
class GraphConfig:
    rgcn_hidden_dim: int = 256
    rgcn_num_layers: int = 2
    rgcn_num_bases: int = 6
    rgcn_dropout: float = 0.15
    text_encoder_name: str = "BAAI/bge-small-en-v1.5"
    text_embedding_dim: int = 384


@dataclass
class LLMConfig:
    mode: str = "graph_llm"  # "graph_llm" | "llm_only" | "graph_only"
    backbone_name: str = "Qwen/Qwen2.5-7B-Instruct"
    use_qlora: bool = True
    load_in_4bit: bool = True
    bf16: bool = True
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )
    max_service_summary_chars: int = 320


@dataclass
class ViewConfig:
    strategy: str = "matched"  # "matched" | "random_pruning" | "none"
    metric_drop_fraction: float = 0.35
    log_drop_fraction: float = 0.40
    trace_drop_fraction: float = 0.40
    # Training-only robustness augmentation. It is never applied to dev,
    # calibration, internal test, or external OOD test cases.
    train_random_pruning_probability: float = 0.20


@dataclass
class TrainingConfig:
    epochs: int = 12
    batch_size: int = 2
    grad_accum_steps: int = 4
    lr_graph_and_heads: float = 3.0e-4
    lr_lora: float = 1.5e-4
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    patience: int = 4
    # Trainable checkpoints are large and are disabled by default. Enable only
    # when a later run explicitly needs model-state recovery.
    save_checkpoints: bool = False
    # A plateau must improve the dev composite by at least this amount to reset
    # patience. This prevents a coarse 24-case dev set stuck at 1.0 from being
    # treated as a new improvement on every epoch.
    early_stopping_min_delta: float = 1.0e-3
    lambda_rca: float = 1.0
    lambda_suff: float = 1.0
    lambda_cons: float = 0.5
    lambda_sens: float = 0.75
    paired_consistency_margin: float = 0.05
    sensitivity_margin: float = 0.35
    entropy_floor: float = 0.5
    entropy_weight: float = 0.15


@dataclass
class MissingnessSweepSpec:
    name: str = "complete_visible"
    mechanism: str = "none"
    severity: float = 0.0


@dataclass
class EvaluationConfig:
    target_coverage: float = 0.80
    bootstrap_samples: int = 1000
    confidence_level: float = 0.95
    # Inner splits used only inside each CV training fold. The outer validation
    # fold remains untouched for both calibration and evaluation.
    cv_calibration_fraction: float = 0.20
    cv_dev_fraction: float = 0.10
    missingness_test_sweeps: List[MissingnessSweepSpec] = field(
        default_factory=lambda: [MissingnessSweepSpec()]
    )


@dataclass
class ExperimentConfig:
    experiment_name: str = "easrca_experiment"
    output_dir: str = "outputs/default"
    split_seed: int = 2026  # Fixed seed locking Internal Held-Out Test, Calibration & CV Folds
    run_seeds: List[int] = field(default_factory=lambda: [42, 1337, 2026])  # 3 independent training seeds
    data: DataConfig = field(default_factory=DataConfig)
    graph: GraphConfig = field(default_factory=GraphConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    views: ViewConfig = field(default_factory=ViewConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)

    def validate(self) -> None:
        """Fail fast on settings that could invalidate the evaluation protocol."""
        if not self.run_seeds or len(set(self.run_seeds)) != len(self.run_seeds):
            raise ValueError("run_seeds must be non-empty and contain distinct seeds.")
        if set(self.data.source_systems) & set(self.data.external_test_systems):
            raise ValueError("source_systems and external_test_systems must be disjoint.")
        if self.views.strategy not in {"matched", "random_pruning", "none"}:
            raise ValueError(
                "views.strategy must be one of: matched, random_pruning, none."
            )
        for name, value in (
            ("metric_drop_fraction", self.views.metric_drop_fraction),
            ("log_drop_fraction", self.views.log_drop_fraction),
            ("trace_drop_fraction", self.views.trace_drop_fraction),
            (
                "train_random_pruning_probability",
                self.views.train_random_pruning_probability,
            ),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"views.{name} must be in [0, 1].")
        if not 0.0 < self.evaluation.target_coverage <= 1.0:
            raise ValueError("evaluation.target_coverage must be in (0, 1].")
        if self.evaluation.cv_dev_fraction + self.evaluation.cv_calibration_fraction >= 1.0:
            raise ValueError(
                "evaluation.cv_dev_fraction + cv_calibration_fraction must be < 1."
            )
        if self.training.paired_consistency_margin < 0.0:
            raise ValueError("training.paired_consistency_margin must be non-negative.")
        if self.training.patience < 1:
            raise ValueError("training.patience must be at least 1.")
        if self.training.early_stopping_min_delta < 0.0:
            raise ValueError("training.early_stopping_min_delta must be non-negative.")


def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = _deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def _dict_to_dataclass(cls: Any, data: Dict[str, Any]) -> Any:
    if not is_dataclass(cls):
        return data
    kwargs: Dict[str, Any] = {}
    field_map = {f.name: f for f in fields(cls)}
    # Backward compatibility: map `seeds` -> `run_seeds` if present
    if cls is ExperimentConfig and "run_seeds" not in data and "seeds" in data:
        data = dict(data)
        data["run_seeds"] = data.pop("seeds")
    for k, v in data.items():
        if k not in field_map:
            continue
        if k == "missingness_test_sweeps" and isinstance(v, list):
            kwargs[k] = [
                MissingnessSweepSpec(**item) if isinstance(item, dict) else item
                for item in v
            ]
        elif isinstance(v, dict):
            sub_cls = {
                "data": DataConfig,
                "graph": GraphConfig,
                "llm": LLMConfig,
                "views": ViewConfig,
                "training": TrainingConfig,
                "evaluation": EvaluationConfig,
            }.get(k)
            kwargs[k] = _dict_to_dataclass(sub_cls, v) if sub_cls else v
        else:
            kwargs[k] = v
    return cls(**kwargs)


def load_config(path: str | Path) -> ExperimentConfig:
    """Load YAML configuration supporting optional `base_config` inheritance."""
    cfg_path = Path(path).resolve()
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    if "base_config" in raw:
        base_rel = raw.pop("base_config")
        base_path = (cfg_path.parent / base_rel).resolve()
        with base_path.open("r", encoding="utf-8") as bfh:
            base_raw = yaml.safe_load(bfh) or {}
        raw = _deep_merge(base_raw, raw)

    cfg = _dict_to_dataclass(ExperimentConfig, raw)
    cfg.validate()
    return cfg
