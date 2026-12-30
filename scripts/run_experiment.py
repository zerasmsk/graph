#!/usr/bin/env python3
"""Full Q1 Experiment Runner:
1. Fixed `split_seed` locks Internal Held-Out Test (30), Calibration (30), K-Fold CV (120), & External OOD Test (90).
2. Group-Stratified K-Fold Cross-Validation (`k=5`) on the 120-case CV pool.
3. 3 Independent `run_seeds` (`[42, 1337, 2026]`) evaluated on BOTH Internal Held-Out Test and External OOD Test.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import sys
from dataclasses import asdict
from typing import Dict, List
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from easrca.baselines.baro import BAROBaseline
from easrca.config import ExperimentConfig, load_config
from easrca.data.loader import discover_and_load_re2_cases
from easrca.data.splits import (
    DatasetSplits,
    create_group_stratified_splits,
    split_group_train_dev_calibration,
)
from easrca.evaluation.evaluator import (
    fit_calibrator_on_source,
    predict_views,
    run_comprehensive_evaluation,
)
from easrca.evaluation.metrics import compute_selective_and_rca_metrics
from easrca.graph.text_encoder import FrozenTextEncoder
from easrca.models.graph_llm import EvidenceAwareGraphLLM
from easrca.training.dataset import build_eval_views, build_training_triplets
from easrca.training.trainer import train_model
from easrca.utils.reproducibility import set_global_seed


TRACKED_METRICS = [
    "top1_sufficient",
    "top3_sufficient",
    "mrr_sufficient",
    "joint_risk_at_80_cov",
    "aurc_joint",
    "fixed_tau_coverage",
    "fixed_tau_joint_risk",
    "false_sufficiency_rate_at_tau",
    "sufficiency_auroc",
    "sufficiency_ece",
]


def _aggregate_metric_dicts(dicts: List[Dict[str, object]]) -> Dict[str, Dict[str, float]]:
    agg: Dict[str, Dict[str, float]] = {}
    for mk in TRACKED_METRICS:
        vals = [float(d.get(mk, 0.0)) for d in dicts if d]
        agg[mk] = {
            "mean": float(np.mean(vals)) if vals else 0.0,
            "std": float(np.std(vals)) if vals else 0.0,
        }
    return agg


def _partition_manifest(cases: List[object]) -> Dict[str, object]:
    """Serialize only split provenance, never telemetry payloads or labels."""
    typed_cases = cases  # keep the helper readable without importing another alias
    return {
        "num_cases": len(typed_cases),
        "case_ids": [c.case_id for c in typed_cases],  # type: ignore[attr-defined]
        "group_ids": sorted({c.group_id for c in typed_cases}),  # type: ignore[attr-defined]
        "systems": sorted({c.system for c in typed_cases}),  # type: ignore[attr-defined]
    }


def _write_reproducibility_artifacts(
    out_dir: Path,
    cfg: ExperimentConfig,
    splits: DatasetSplits,
) -> None:
    """Write the exact configuration, split IDs, and runtime information."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config_used.json").write_text(
        json.dumps(asdict(cfg), indent=2), encoding="utf-8"
    )
    manifest = {
        "split_seed": cfg.split_seed,
        "run_seeds": cfg.run_seeds,
        "cv_pool": _partition_manifest(splits.cv_pool),
        "calibration": _partition_manifest(splits.calibration),
        "internal_test": _partition_manifest(splits.internal_test),
        "external_test": _partition_manifest(splits.external_test),
        "cv_folds": [
            {
                "train": _partition_manifest(f_train),
                "validation": _partition_manifest(f_val),
            }
            for f_train, f_val in splits.cv_folds
        ],
    }
    (out_dir / "split_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    runtime = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": getattr(torch, "__version__", "unknown"),
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_version": getattr(torch.version, "cuda", None),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }
    (out_dir / "environment.json").write_text(
        json.dumps(runtime, indent=2), encoding="utf-8"
    )


def _save_trainable_checkpoint(
    model: EvidenceAwareGraphLLM,
    history: object,
    out_dir: Path,
    run_seed: int,
) -> None:
    """Save trainable parameters only, avoiding a duplicate 7B base model copy."""
    run_dir = out_dir / "checkpoints" / f"run_{run_seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    trainable_state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    torch.save(trainable_state, run_dir / "trainable_state.pt")
    if hasattr(history, "__dict__"):
        (run_dir / "training_history.json").write_text(
            json.dumps(history.__dict__, indent=2), encoding="utf-8"
        )


def _run_kfold_cv(
    splits: DatasetSplits,
    text_encoder: FrozenTextEncoder,
    cfg: ExperimentConfig,
    device: torch.device,
) -> Dict[str, object]:
    """Run Group-Stratified K-Fold CV strictly inside `splits.cv_folds` (zero test/calibration touch!)."""
    fold_metrics: List[Dict[str, object]] = []
    base_cv_seed = cfg.run_seeds[0] if cfg.run_seeds else 42

    for fold_idx, (f_train, f_val) in enumerate(splits.cv_folds):
        fold_seed = base_cv_seed + fold_idx * 101
        set_global_seed(fold_seed)
        print(
            f"[CV Fold {fold_idx + 1}/{len(splits.cv_folds)}] "
            f"Train={len(f_train)}, Out-of-Fold Val={len(f_val)} (seed={fold_seed})"
        )
        inner_train, inner_dev, inner_cal = split_group_train_dev_calibration(
            f_train,
            dev_fraction=cfg.evaluation.cv_dev_fraction,
            calibration_fraction=cfg.evaluation.cv_calibration_fraction,
            seed=fold_seed,
        )
        tr_triplets = build_training_triplets(inner_train, text_encoder, cfg, seed=fold_seed)
        inner_dev_views = build_eval_views(
            inner_dev, text_encoder, cfg, include_paired_eval=True, seed=fold_seed
        )
        inner_cal_views = build_eval_views(
            inner_cal, text_encoder, cfg, include_paired_eval=True, seed=fold_seed
        )
        val_views = build_eval_views(
            f_val, text_encoder, cfg, include_paired_eval=True, seed=fold_seed
        )
        model = EvidenceAwareGraphLLM(cfg=cfg, device=device)
        history = train_model(model, tr_triplets, inner_dev_views, cfg, seed=fold_seed)

        # Nested calibration: the outer validation fold is untouched by both
        # model selection and calibration.
        oof_cal = fit_calibrator_on_source(
            model,
            inner_cal_views,
            target_coverage=cfg.evaluation.target_coverage,
            allowed_case_ids={c.case_id for c in inner_cal},
            allowed_systems=cfg.data.source_systems,
        )
        oof_recs = predict_views(model, val_views, oof_cal, profiler=None)
        m = compute_selective_and_rca_metrics(
            oof_recs,
            fixed_threshold_tau=oof_cal.threshold_tau,
            target_coverage=cfg.evaluation.target_coverage,
        )
        m["fold"] = fold_idx + 1
        m["best_epoch"] = history.best_epoch
        m["inner_train_cases"] = len(inner_train)
        m["inner_dev_cases"] = len(inner_dev)
        m["inner_calibration_cases"] = len(inner_cal)
        fold_metrics.append(m)

        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return {
        "num_folds": len(splits.cv_folds),
        "cv_pool_cases": len(splits.cv_pool),
        "outer_fold_train_cases": len(splits.cv_folds[0][0]) if splits.cv_folds else 0,
        "outer_fold_validation_cases": len(splits.cv_folds[0][1]) if splits.cv_folds else 0,
        "calibration_protocol": "nested_inner_calibration",
        "cv_aggregated": _aggregate_metric_dicts(fold_metrics),
        "folds": fold_metrics,
    }


def _format_markdown_summary(
    cfg: ExperimentConfig,
    cv_summary: Dict[str, object],
    agg_internal: Dict[str, Dict[str, float]],
    agg_external: Dict[str, Dict[str, float]],
    baro_internal: Dict[str, object],
    baro_external: Dict[str, object],
    case_level_internal: Dict[str, object] | None = None,
    case_level_external: Dict[str, object] | None = None,
) -> str:
    def _fmt(agg: Dict[str, Dict[str, float]], k: str) -> str:
        d = agg.get(k, {"mean": 0.0, "std": 0.0})
        return f"{d['mean']:.4f} ± {d['std']:.4f}"

    lines = [
        f"# Experiment Summary: `{cfg.experiment_name}`",
        "",
        f"- **Mode**: `{cfg.llm.mode}` | **Backbone**: `{cfg.llm.backbone_name}` | **View Strategy**: `{cfg.views.strategy}`",
        f"- **Locked Split Seed**: `{cfg.split_seed}` | **3 Independent Run Seeds**: `{cfg.run_seeds}`",
        "",
    ]

    if cv_summary:
        cv_agg = cv_summary["cv_aggregated"]  # type: ignore[index]
        lines.extend(
            [
                f"## 1. Group-Stratified {cv_summary['num_folds']}-Fold Cross-Validation (Source CV Pool: 120 Cases)",
                "",
                "| Split | Top-1 (Suff.) ↑ | MRR (Suff.) ↑ | Joint Risk @ 80% Cov ↓ | AURC (Joint) ↓ | Suff. AUROC ↑ |",
                "|---|---:|---:|---:|---:|---:|",
                f"| Out-of-Fold Mean ± Std | {_fmt(cv_agg, 'top1_sufficient')} | {_fmt(cv_agg, 'mrr_sufficient')} | "  # type: ignore[arg-type]
                f"{_fmt(cv_agg, 'joint_risk_at_80_cov')} | {_fmt(cv_agg, 'aurc_joint')} | {_fmt(cv_agg, 'sufficiency_auroc')} |",  # type: ignore[arg-type]
                "",
            ]
        )

    lines.extend(
        [
            "## 2. Internal Held-Out Test (`Online Boutique + Sock Shop`, 30 Locked Cases x 3 Views, 3 Run Seeds)",
            "",
            "| Method | Top-1 (Suff.) ↑ | MRR (Suff.) ↑ | Joint Risk @ 80% Cov ↓ | AURC (Joint) ↓ | Fixed-τ Cov | Fixed-τ Joint Risk ↓ | Suff. AUROC ↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if baro_internal:
        lines.append(
            f"| BARO Baseline | {baro_internal.get('top1_sufficient', 0.0):.4f} | "
            f"{baro_internal.get('mrr_sufficient', 0.0):.4f} | "
            f"{baro_internal.get('joint_risk_at_80_cov', 0.0):.4f} | "
            f"{baro_internal.get('aurc_joint', 0.0):.4f} | "
            f"{baro_internal.get('fixed_tau_coverage', 0.0):.4f} | "
            f"{baro_internal.get('fixed_tau_joint_risk', 0.0):.4f} | "
            f"{baro_internal.get('sufficiency_auroc', 0.0):.4f} |"
        )
    lines.append(
        f"| **Proposed ({cfg.experiment_name})** | {_fmt(agg_internal, 'top1_sufficient')} | "
        f"{_fmt(agg_internal, 'mrr_sufficient')} | {_fmt(agg_internal, 'joint_risk_at_80_cov')} | "
        f"{_fmt(agg_internal, 'aurc_joint')} | {_fmt(agg_internal, 'fixed_tau_coverage')} | "
        f"{_fmt(agg_internal, 'fixed_tau_joint_risk')} | {_fmt(agg_internal, 'sufficiency_auroc')} |"
    )
    if case_level_internal:
        lines.extend(
            [
                "",
                "Case-level original-view check (one view per source case): "
                f"n={case_level_internal.get('num_cases', 0)}, "
                f"Top-1={float(case_level_internal.get('top1_sufficient', 0.0)):.4f}, "
                f"Joint Risk@80={float(case_level_internal.get('joint_risk_at_80_cov', 0.0)):.4f}.",
            ]
        )

    lines.extend(
        [
            "",
            "## 3. External OOD Held-Out Test (`Train Ticket`, 90 Locked Cases x 3 Views, 3 Run Seeds)",
            "",
            "| Method | Top-1 (Suff.) ↑ | MRR (Suff.) ↑ | Joint Risk @ 80% Cov ↓ | AURC (Joint) ↓ | Fixed-τ Cov | Fixed-τ Joint Risk ↓ | Suff. AUROC ↑ |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    if baro_external:
        lines.append(
            f"| BARO Baseline | {baro_external.get('top1_sufficient', 0.0):.4f} | "
            f"{baro_external.get('mrr_sufficient', 0.0):.4f} | "
            f"{baro_external.get('joint_risk_at_80_cov', 0.0):.4f} | "
            f"{baro_external.get('aurc_joint', 0.0):.4f} | "
            f"{baro_external.get('fixed_tau_coverage', 0.0):.4f} | "
            f"{baro_external.get('fixed_tau_joint_risk', 0.0):.4f} | "
            f"{baro_external.get('sufficiency_auroc', 0.0):.4f} |"
        )
    lines.append(
        f"| **Proposed ({cfg.experiment_name})** | {_fmt(agg_external, 'top1_sufficient')} | "
        f"{_fmt(agg_external, 'mrr_sufficient')} | {_fmt(agg_external, 'joint_risk_at_80_cov')} | "
        f"{_fmt(agg_external, 'aurc_joint')} | {_fmt(agg_external, 'fixed_tau_coverage')} | "
        f"{_fmt(agg_external, 'fixed_tau_joint_risk')} | {_fmt(agg_external, 'sufficiency_auroc')} |"
    )
    if case_level_external:
        lines.extend(
            [
                "",
                "Case-level original-view check (one view per source case): "
                f"n={case_level_external.get('num_cases', 0)}, "
                f"Top-1={float(case_level_external.get('top1_sufficient', 0.0)):.4f}, "
                f"Joint Risk@80={float(case_level_external.get('joint_risk_at_80_cov', 0.0)):.4f}.",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def execute_experiment(cfg: ExperimentConfig) -> Dict[str, object]:
    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EASRCA] Running `{cfg.experiment_name}` on device={device}")

    source_cases = discover_and_load_re2_cases(
        cfg.data.data_root,
        systems=cfg.data.source_systems,
        pre_window_sec=cfg.data.pre_window_sec,
        post_window_sec=cfg.data.post_window_sec,
    )
    ext_test_cases = discover_and_load_re2_cases(
        cfg.data.data_root,
        systems=cfg.data.external_test_systems,
        pre_window_sec=cfg.data.pre_window_sec,
        post_window_sec=cfg.data.post_window_sec,
    )

    # Lock partitions once with `cfg.split_seed`!
    splits = create_group_stratified_splits(
        source_cases=source_cases,
        external_test_cases=ext_test_cases,
        cv_pool_target_cases=cfg.data.cv_pool_cases,
        cal_target_cases=cfg.data.calibration_cases,
        internal_test_target_cases=cfg.data.internal_test_cases,
        cv_folds=cfg.data.cv_folds,
        split_seed=cfg.split_seed,
    )
    print(
        f"[Locked Split (split_seed={cfg.split_seed})] "
        f"CV Pool: {len(splits.cv_pool)} ({len(splits.cv_folds)}-Fold: {len(splits.train)}/{len(splits.dev)}) | "
        f"Calibration: {len(splits.calibration)} | "
        f"Internal Held-Out Test: {len(splits.internal_test)} | "
        f"External OOD Test: {len(splits.external_test)}"
    )
    _write_reproducibility_artifacts(out_dir, cfg, splits)

    text_encoder = FrozenTextEncoder(
        model_name=cfg.graph.text_encoder_name,
        embedding_dim=cfg.graph.text_embedding_dim,
        device=str(device),
    )

    # Step A: Optional K-Fold Group-Stratified Cross-Validation on the 120-case CV pool
    cv_summary: Dict[str, object] = {}
    if cfg.data.run_cv:
        cv_summary = _run_kfold_cv(splits, text_encoder, cfg, device)

    # Step B: BARO Baseline on identical locked Calibration, Internal Held-Out Test, & External OOD Test
    baro = BAROBaseline()
    cal_paired_fixed = build_eval_views(
        splits.calibration, text_encoder, cfg, include_paired_eval=True, seed=cfg.split_seed
    )
    int_paired_fixed = build_eval_views(
        splits.internal_test, text_encoder, cfg, include_paired_eval=True, seed=cfg.split_seed
    )
    ext_paired_fixed = build_eval_views(
        splits.external_test, text_encoder, cfg, include_paired_eval=True, seed=cfg.split_seed
    )
    baro_cal_recs = baro.predict_batch([it.case for it in cal_paired_fixed])
    cal_scores_sorted = np.sort([r.decision_score for r in baro_cal_recs])[::-1]
    k_keep = max(1, int(np.ceil(cfg.evaluation.target_coverage * len(cal_scores_sorted))))
    baro_tau = float(cal_scores_sorted[min(k_keep - 1, len(cal_scores_sorted) - 1)])

    baro_internal_res = compute_selective_and_rca_metrics(
        baro.predict_batch([it.case for it in int_paired_fixed]),
        fixed_threshold_tau=baro_tau,
        target_coverage=cfg.evaluation.target_coverage,
    )
    baro_external_res = compute_selective_and_rca_metrics(
        baro.predict_batch([it.case for it in ext_paired_fixed]),
        fixed_threshold_tau=baro_tau,
        target_coverage=cfg.evaluation.target_coverage,
    )

    # Step C: 3 Independent Run Seeds (`[42, 1337, 2026]`) on locked splits!
    seed_runs: List[Dict[str, object]] = []
    for run_seed in cfg.run_seeds:
        set_global_seed(run_seed)
        print(f"[Run Seed {run_seed}] Training & Evaluating on Locked Internal + External Held-Out Tests...")

        train_triplets = build_training_triplets(splits.train, text_encoder, cfg, seed=run_seed)
        dev_views = build_eval_views(
            splits.dev, text_encoder, cfg, include_paired_eval=True, seed=cfg.split_seed
        )

        model = EvidenceAwareGraphLLM(cfg=cfg, device=device)
        history = train_model(model, train_triplets, dev_views, cfg, seed=run_seed)
        calibrator = fit_calibrator_on_source(
            model,
            cal_paired_fixed,
            target_coverage=cfg.evaluation.target_coverage,
            allowed_case_ids={c.case_id for c in splits.calibration},
            allowed_systems=cfg.data.source_systems,
        )
        eval_res = run_comprehensive_evaluation(
            model=model,
            calibrator=calibrator,
            internal_test_cases=splits.internal_test,
            external_test_cases=splits.external_test,
            text_encoder=text_encoder,
            cfg=cfg,
            seed=cfg.split_seed,
        )
        if cfg.training.save_checkpoints:
            _save_trainable_checkpoint(model, history, out_dir, run_seed)
        seed_runs.append(
            {
                "run_seed": run_seed,
                "best_epoch": history.best_epoch,
                "best_dev_composite": history.best_dev_composite,
                "evaluation": eval_res,
            }
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    int_dicts = [
        r["evaluation"]["internal_heldout_test"].get("paired_metrics", {})  # type: ignore[index]
        for r in seed_runs
    ]
    ext_dicts = [
        r["evaluation"]["external_ood_test"].get("paired_metrics", {})  # type: ignore[index]
        for r in seed_runs
    ]
    agg_internal = _aggregate_metric_dicts(int_dicts)
    agg_external = _aggregate_metric_dicts(ext_dicts)
    case_level_internal_runs = [
        r["evaluation"]["internal_heldout_test"].get("case_level_metrics", {})
        for r in seed_runs
    ]
    case_level_external_runs = [
        r["evaluation"]["external_ood_test"].get("case_level_metrics", {})
        for r in seed_runs
    ]
    case_level_internal_agg = _aggregate_metric_dicts(case_level_internal_runs)
    case_level_external_agg = _aggregate_metric_dicts(case_level_external_runs)
    case_level_internal_summary = {
        "num_cases": case_level_internal_runs[0].get("num_cases", 0)
        if case_level_internal_runs
        else 0,
        "top1_sufficient": case_level_internal_agg["top1_sufficient"]["mean"],
        "joint_risk_at_80_cov": case_level_internal_agg["joint_risk_at_80_cov"]["mean"],
    }
    case_level_external_summary = {
        "num_cases": case_level_external_runs[0].get("num_cases", 0)
        if case_level_external_runs
        else 0,
        "top1_sufficient": case_level_external_agg["top1_sufficient"]["mean"],
        "joint_risk_at_80_cov": case_level_external_agg["joint_risk_at_80_cov"]["mean"],
    }

    report = {
        "experiment_name": cfg.experiment_name,
        "split_seed": cfg.split_seed,
        "run_seeds": cfg.run_seeds,
        "cross_validation": cv_summary,
        "aggregated_internal_heldout_test": agg_internal,
        "aggregated_external_ood_test": agg_external,
        "case_level_internal_original_view": case_level_internal_runs,
        "case_level_external_original_view": case_level_external_runs,
        "aggregated_case_level_internal_original_view": case_level_internal_agg,
        "aggregated_case_level_external_original_view": case_level_external_agg,
        "aggregated_across_seeds": agg_external,  # Backward-compatible alias
        "baro_baseline": {
            "internal_heldout_test": baro_internal_res,
            "external_ood_test": baro_external_res,
        },
        "seed_runs": seed_runs,
    }

    (out_dir / "summary_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_text = _format_markdown_summary(
        cfg,
        cv_summary,
        agg_internal,
        agg_external,
        baro_internal_res,
        baro_external_res,
        case_level_internal_summary,
        case_level_external_summary,
    )
    (out_dir / "summary_table.md").write_text(md_text, encoding="utf-8")
    print(md_text)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EASRCA K-Fold CV + 3-seed training and evaluation.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--sufficiency-label-source",
        choices=["silver_rule", "human_adjudicated"],
        default=None,
        help="Override the configured evidence-sufficiency supervision source.",
    )
    parser.add_argument(
        "--sufficiency-annotations-path",
        type=str,
        default=None,
        help="JSON mapping of view/case IDs to sufficient/insufficient/undecided labels.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.sufficiency_label_source is not None:
        cfg.data.sufficiency_label_source = args.sufficiency_label_source
    if args.sufficiency_annotations_path is not None:
        cfg.data.sufficiency_annotations_path = args.sufficiency_annotations_path
    execute_experiment(cfg)


if __name__ == "__main__":
    main()
