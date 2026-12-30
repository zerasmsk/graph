#!/usr/bin/env python3
"""Run full proposed model + all planned Q1 ablations across 3 run seeds on locked Internal & External Held-Out Tests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from easrca.config import load_config
from run_experiment import execute_experiment


DEFAULT_SUITE = [
    "configs/default.yaml",
    "configs/ablations/no_paired_loss.yaml",
    "configs/ablations/random_pruning.yaml",
    "configs/ablations/graph_only.yaml",
    "configs/ablations/llm_only.yaml",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Q1 ablation suite.")
    parser.add_argument("--configs", nargs="+", default=DEFAULT_SUITE)
    parser.add_argument("--output-file", type=str, default="outputs/ablation_comparison.md")
    args = parser.parse_args()

    int_rows = [
        "# Q1 Ablation Comparison (3 Independent Run Seeds: `[42, 1337, 2026]`, Locked Split Seed: `2026`)",
        "",
        "## A. Internal Held-Out Test (`Online Boutique + Sock Shop`, 30 Locked Cases x 3 Views)",
        "",
        "| Variant | Top-1 (Suff.) ↑ | MRR (Suff.) ↑ | Joint Risk @ 80% Cov ↓ | AURC (Joint) ↓ | Suff. AUROC ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    ext_rows = [
        "",
        "## B. External OOD Held-Out Test (`Train Ticket`, 90 Locked Cases x 3 Views)",
        "",
        "| Variant | Top-1 (Suff.) ↑ | MRR (Suff.) ↑ | Joint Risk @ 80% Cov ↓ | AURC (Joint) ↓ | Suff. AUROC ↑ |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    all_reports = {}
    for cpath in args.configs:
        cfg = load_config(cpath)
        rep = execute_experiment(cfg)
        all_reports[cfg.experiment_name] = rep

        agg_int = rep["aggregated_internal_heldout_test"]
        int_rows.append(
            f"| `{cfg.experiment_name}` | "
            f"{agg_int['top1_sufficient']['mean']:.4f} ± {agg_int['top1_sufficient']['std']:.4f} | "
            f"{agg_int['mrr_sufficient']['mean']:.4f} ± {agg_int['mrr_sufficient']['std']:.4f} | "
            f"{agg_int['joint_risk_at_80_cov']['mean']:.4f} ± {agg_int['joint_risk_at_80_cov']['std']:.4f} | "
            f"{agg_int['aurc_joint']['mean']:.4f} ± {agg_int['aurc_joint']['std']:.4f} | "
            f"{agg_int['sufficiency_auroc']['mean']:.4f} ± {agg_int['sufficiency_auroc']['std']:.4f} |"
        )

        agg_ext = rep["aggregated_external_ood_test"]
        ext_rows.append(
            f"| `{cfg.experiment_name}` | "
            f"{agg_ext['top1_sufficient']['mean']:.4f} ± {agg_ext['top1_sufficient']['std']:.4f} | "
            f"{agg_ext['mrr_sufficient']['mean']:.4f} ± {agg_ext['mrr_sufficient']['std']:.4f} | "
            f"{agg_ext['joint_risk_at_80_cov']['mean']:.4f} ± {agg_ext['joint_risk_at_80_cov']['std']:.4f} | "
            f"{agg_ext['aurc_joint']['mean']:.4f} ± {agg_ext['aurc_joint']['std']:.4f} | "
            f"{agg_ext['sufficiency_auroc']['mean']:.4f} ± {agg_ext['sufficiency_auroc']['std']:.4f} |"
        )

    full_md = "\n".join(int_rows + ext_rows) + "\n"
    out_path = Path(args.output_file)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(full_md, encoding="utf-8")
    (out_path.with_suffix(".json")).write_text(json.dumps(all_reports, indent=2), encoding="utf-8")
    print(full_md)


if __name__ == "__main__":
    main()
