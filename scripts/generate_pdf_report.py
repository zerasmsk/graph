#!/usr/bin/env python3
"""Generate publication-ready Q1 PDF & HTML report with 300-DPI figures from all experiment outputs."""

from __future__ import annotations

import base64
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_easrca")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "outputs"
FIG_DIR = OUT_DIR / "report_figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MODEL_DISPLAY = {
    "easrca_qwen25_7b_re2": "Proposed (R-GCN + Qwen2.5-7B + Paired 4-Obj)",
    "ablation_no_paired_loss": "w/o Paired Objectives (λ_cons=0, λ_sens=0)",
    "ablation_random_pruning": "w/ Random Record Pruning (Unmatched Views)",
    "ablation_graph_only": "Graph-Only (2-Layer R-GCN, No LLM)",
    "ablation_llm_only": "LLM-Only (Qwen2.5-7B QLoRA, No R-GCN)",
}

MODEL_ORDER = [
    "easrca_qwen25_7b_re2",
    "ablation_no_paired_loss",
    "ablation_random_pruning",
    "ablation_graph_only",
    "ablation_llm_only",
]


def _load_all_reports() -> Dict[str, Any]:
    ablation_json = OUT_DIR / "ablation_comparison.json"
    if ablation_json.exists():
        return json.loads(ablation_json.read_text(encoding="utf-8"))
    reports = {}
    for key in MODEL_ORDER:
        p = OUT_DIR / key / "summary_report.json"
        if p.exists():
            reports[key] = json.loads(p.read_text(encoding="utf-8"))
    return reports


def _img_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _mean_std_across_seeds(
    seed_runs: List[Dict[str, Any]], partition_key: str, metric_key: str
) -> tuple[float, float]:
    vals = [
        float(sr["evaluation"][partition_key]["paired_metrics"].get(metric_key, 0.0))
        for sr in seed_runs
    ]
    return float(np.mean(vals)), float(np.std(vals))


def _sweep_mean_std_across_seeds(
    seed_runs: List[Dict[str, Any]], partition_key: str, sweep_name: str, metric_key: str
) -> tuple[float, float]:
    vals = [
        float(
            sr["evaluation"][partition_key]["simulated_missingness_sweeps"]
            .get(sweep_name, {})
            .get(metric_key, 0.0)
        )
        for sr in seed_runs
    ]
    return float(np.mean(vals)), float(np.std(vals))


def _generate_figures(reports: Dict[str, Any]) -> Dict[str, str]:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 8.5,
            "figure.titlesize": 12,
        }
    )

    colors = {
        "easrca_qwen25_7b_re2": "#0f766e",
        "ablation_no_paired_loss": "#2563eb",
        "ablation_random_pruning": "#d97706",
        "ablation_graph_only": "#7c3aed",
        "ablation_llm_only": "#dc2626",
        "BARO": "#475569",
    }

    # Figure 1: Risk-Coverage Curves (Internal Held-Out vs External OOD)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=220)
    for ax_idx, (part_key, title) in enumerate(
        [
            ("internal_heldout_test", "A. Internal Held-Out Test (OB + SS)"),
            ("external_ood_test", "B. External OOD Held-Out Test (Train Ticket)"),
        ]
    ):
        ax = axes[ax_idx]
        # Plot BARO
        main_rep = reports["easrca_qwen25_7b_re2"]
        baro_curve = main_rep["baro_baseline"][part_key].get("risk_coverage_curve", [])
        if baro_curve:
            covs = [pt["coverage"] for pt in baro_curve]
            risks = [pt["joint_risk"] for pt in baro_curve]
            ax.plot(
                covs,
                risks,
                label="BARO Baseline (FSE'24)",
                color=colors["BARO"],
                linestyle="--",
                linewidth=1.8,
            )

        for mkey in MODEL_ORDER:
            if mkey not in reports:
                continue
            sruns = reports[mkey]["seed_runs"]
            curves = [sr["evaluation"][part_key]["paired_metrics"]["risk_coverage_curve"] for sr in sruns]
            covs = [pt["coverage"] for pt in curves[0]]
            mean_risk = np.mean([[pt["joint_risk"] for pt in c] for c in curves], axis=0)
            lw = 2.6 if mkey == "easrca_qwen25_7b_re2" else 1.5
            ax.plot(
                covs,
                mean_risk,
                label=MODEL_DISPLAY[mkey],
                color=colors[mkey],
                linewidth=lw,
            )

        ax.axvline(0.80, color="#64748b", linestyle=":", linewidth=1.2, label="80% Target Coverage")
        ax.set_title(title, fontweight="bold")
        ax.set_xlabel("Coverage (Kapsam Oranı)")
        ax.set_ylabel("Joint Selective Risk (Birleşik Seçici Risk ↓)")
        ax.set_xlim(0.05, 1.0)
        ax.set_ylim(0.0, 0.95)
        ax.grid(True, linestyle="--", alpha=0.35)
        if ax_idx == 0:
            ax.legend(loc="upper left", frameon=True)

    fig.tight_layout()
    f1_path = FIG_DIR / "fig1_risk_coverage.png"
    fig.savefig(f1_path, dpi=300)
    plt.close(fig)

    # Figure 2: Ablation Comparison Bar Chart (Internal vs External)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=220)
    metrics_to_plot = [
        ("top1_sufficient", "Top-1 Acc ↑"),
        ("mrr_sufficient", "MRR ↑"),
        ("joint_risk_at_80_cov", "Joint Risk@80% ↓"),
        ("aurc_joint", "AURC (Joint) ↓"),
    ]
    x = np.arange(len(metrics_to_plot))
    width = 0.14

    for ax_idx, (part_key, title) in enumerate(
        [
            ("aggregated_internal_heldout_test", "A. Internal Held-Out Test (3-Seed Mean ± Std)"),
            ("aggregated_external_ood_test", "B. External OOD Test - Train Ticket (3-Seed Mean ± Std)"),
        ]
    ):
        ax = axes[ax_idx]
        baro_part = "internal_heldout_test" if "internal" in part_key else "external_ood_test"
        baro_d = reports["easrca_qwen25_7b_re2"]["baro_baseline"][baro_part]
        baro_vals = [float(baro_d.get(m, 0.0)) for m, _ in metrics_to_plot]
        ax.bar(x - 2.5 * width, baro_vals, width, label="BARO Baseline", color=colors["BARO"], alpha=0.85)

        for idx, mkey in enumerate(MODEL_ORDER):
            agg = reports[mkey][part_key]
            means = [float(agg[m]["mean"]) for m, _ in metrics_to_plot]
            stds = [float(agg[m]["std"]) for m, _ in metrics_to_plot]
            offset = (idx - 1.5) * width
            ax.bar(
                x + offset,
                means,
                width,
                yerr=stds,
                capsize=2.5,
                label=MODEL_DISPLAY[mkey],
                color=colors[mkey],
            )

        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels([lbl for _, lbl in metrics_to_plot])
        ax.set_ylim(0.0, 1.08)
        ax.grid(True, axis="y", linestyle="--", alpha=0.35)
        if ax_idx == 0:
            ax.legend(loc="upper right", frameon=True, fontsize=7.8)

    fig.tight_layout()
    f2_path = FIG_DIR / "fig2_ablation_bars.png"
    fig.savefig(f2_path, dpi=300)
    plt.close(fig)

    # Figure 3: Simulated Missingness Sweeps on External OOD Test & Internal Held-Out Test
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.8), dpi=220)
    sweeps = [
        ("complete_visible", "Complete"),
        ("trace_sampling_10pct", "90% Trace\nDrop"),
        ("metric_channel_drop_40pct", "40% Metric\nDrop"),
        ("service_blackout_30pct", "30% Service\nBlackout"),
        ("temporal_gap_50pct", "50% Temporal\nGap"),
    ]
    sx = np.arange(len(sweeps))
    sruns_main = reports["easrca_qwen25_7b_re2"]["seed_runs"]

    for ax_idx, (part_key, title) in enumerate(
        [
            ("internal_heldout_test", "A. Internal Held-Out Test Missingness Robustness"),
            ("external_ood_test", "B. External OOD (Train Ticket) Missingness Robustness"),
        ]
    ):
        ax = axes[ax_idx]
        for metric_k, m_label, m_color, marker in [
            ("top1_sufficient", "Top-1 Accuracy (Suff.) ↑", "#0f766e", "o"),
            ("mrr_sufficient", "MRR (Suff.) ↑", "#2563eb", "s"),
            ("joint_risk_at_80_cov", "Joint Risk @ 80% Cov ↓", "#dc2626", "^"),
            ("aurc_joint", "AURC (Joint) ↓", "#d97706", "d"),
        ]:
            means, stds = [], []
            for sw_key, _ in sweeps:
                mu, sd = _sweep_mean_std_across_seeds(sruns_main, part_key, sw_key, metric_k)
                means.append(mu)
                stds.append(sd)
            ax.errorbar(
                sx,
                means,
                yerr=stds,
                label=m_label,
                color=m_color,
                marker=marker,
                linewidth=2.0,
                capsize=3.5,
            )
        ax.set_title(title, fontweight="bold")
        ax.set_xticks(sx)
        ax.set_xticklabels([lbl for _, lbl in sweeps])
        ax.set_ylim(0.0, 1.05)
        ax.grid(True, linestyle="--", alpha=0.35)
        if ax_idx == 0:
            ax.legend(loc="best", frameon=True)

    fig.tight_layout()
    f3_path = FIG_DIR / "fig3_missingness_sweeps.png"
    fig.savefig(f3_path, dpi=300)
    plt.close(fig)

    return {
        "fig1": _img_to_b64(f1_path),
        "fig2": _img_to_b64(f2_path),
        "fig3": _img_to_b64(f3_path),
    }


def build_html_report(reports: Dict[str, Any], figs: Dict[str, str]) -> str:
    main = reports["easrca_qwen25_7b_re2"]
    cv = main["cross_validation"]
    cv_agg = cv["cv_aggregated"]
    baro_int = main["baro_baseline"]["internal_heldout_test"]
    baro_ext = main["baro_baseline"]["external_ood_test"]
    sruns_main = main["seed_runs"]

    # Format helpers
    def f_ms(mu: float, sd: float) -> str:
        return f"{mu:.4f} ± {sd:.4f}"

    def f_d(d: Dict[str, float]) -> str:
        return f"{d['mean']:.4f} ± {d['std']:.4f}"

    def agg_value(report: Dict[str, Any], partition: str, metric: str) -> float:
        return float(report[partition][metric]["mean"])

    def agg_display(report: Dict[str, Any], partition: str, metric: str) -> str:
        return f_d(report[partition][metric])

    main_int_agg = main["aggregated_internal_heldout_test"]
    main_ext_agg = main["aggregated_external_ood_test"]
    cv_num_cases = int(cv.get("cv_pool_cases", 120))
    calibration_protocol = cv.get("calibration_protocol", "not recorded in this legacy report")
    case_int = main.get("aggregated_case_level_internal_original_view", {})
    case_ext = main.get("aggregated_case_level_external_original_view", {})
    case_int_summary = (
        f" Case-level original-view check: Top-1 {agg_display(main, 'aggregated_case_level_internal_original_view', 'top1_sufficient')}."
        if case_int and "top1_sufficient" in case_int
        else ""
    )
    case_ext_summary = (
        f" Case-level original-view check: Top-1 {agg_display(main, 'aggregated_case_level_external_original_view', 'top1_sufficient')}."
        if case_ext and "top1_sufficient" in case_ext
        else ""
    )

    # Keep the narrative synchronized with the JSON reports. Hard-coded result
    # claims are especially risky after a new seed, split, or calibration run.
    discussion_html = ""
    if all(k in reports for k in ("ablation_graph_only", "ablation_llm_only", "ablation_no_paired_loss", "ablation_random_pruning")):
        prop_top1 = agg_value(main, "aggregated_external_ood_test", "top1_sufficient")
        graph_top1 = agg_value(reports["ablation_graph_only"], "aggregated_external_ood_test", "top1_sufficient")
        llm_top1 = agg_value(reports["ablation_llm_only"], "aggregated_external_ood_test", "top1_sufficient")
        no_pair_top1 = agg_value(reports["ablation_no_paired_loss"], "aggregated_external_ood_test", "top1_sufficient")
        no_pair_risk = agg_value(reports["ablation_no_paired_loss"], "aggregated_external_ood_test", "joint_risk_at_80_cov")
        prop_risk = agg_value(main, "aggregated_external_ood_test", "joint_risk_at_80_cov")
        rand_int_auroc = agg_value(reports["ablation_random_pruning"], "aggregated_internal_heldout_test", "sufficiency_auroc")
        rand_ext_auroc = agg_value(reports["ablation_random_pruning"], "aggregated_external_ood_test", "sufficiency_auroc")
        prop_int_auroc = agg_value(main, "aggregated_internal_heldout_test", "sufficiency_auroc")
        prop_ext_auroc = agg_value(main, "aggregated_external_ood_test", "sufficiency_auroc")
        discussion_html = f"""
<div class="box">
  <ol>
    <li><strong>Hibrit Graf–LLM sinerjisi:</strong> Dış OOD testinde graph-only Top-1 <strong>{graph_top1:.2%}</strong>, LLM-only Top-1 <strong>{llm_top1:.2%}</strong>, önerilen model Top-1 <strong>{prop_top1:.2%}</strong> elde etmiştir.</li>
    <li><strong>Eşleştirilmiş amaçların katkısı:</strong> Paired objectives kaldırıldığında dış test Top-1 <strong>{no_pair_top1:.2%}</strong>'e, Joint Risk@80 <strong>{no_pair_risk:.2%}</strong>'e değişmiştir; önerilen modelde bu değerler sırasıyla <strong>{prop_top1:.2%}</strong> ve <strong>{prop_risk:.2%}</strong>'dir.</li>
    <li><strong>Rastgele budama kontrolü:</strong> Sufficiency AUROC önerilen modelde iç/dış testte <strong>{prop_int_auroc:.4f}/{prop_ext_auroc:.4f}</strong>, random-pruning varyantında <strong>{rand_int_auroc:.4f}/{rand_ext_auroc:.4f}</strong> olarak ölçülmüştür.</li>
  </ol>
</div>
"""

    # 1. CV Fold rows
    cv_fold_rows = []
    for fd in cv["folds"]:
        cv_fold_rows.append(
            f"<tr><td>Fold {fd['fold']} (Best Epoch: {fd['best_epoch']})</td>"
            f"<td>{fd['top1_sufficient']:.4f}</td>"
            f"<td>{fd['top3_sufficient']:.4f}</td>"
            f"<td>{fd['mrr_sufficient']:.4f}</td>"
            f"<td>{fd['joint_risk_at_80_cov']:.4f}</td>"
            f"<td>{fd['aurc_joint']:.4f}</td>"
            f"<td>{fd['sufficiency_auroc']:.4f}</td>"
            f"<td>{fd['sufficiency_ece']:.4f}</td></tr>"
        )
    cv_fold_rows.append(
        f"<tr class='highlight'><td><strong>5-Fold Out-of-Fold Mean ± Std</strong></td>"
        f"<td><strong>{f_d(cv_agg['top1_sufficient'])}</strong></td>"
        f"<td><strong>{f_d(cv_agg['top3_sufficient'])}</strong></td>"
        f"<td><strong>{f_d(cv_agg['mrr_sufficient'])}</strong></td>"
        f"<td><strong>{f_d(cv_agg['joint_risk_at_80_cov'])}</strong></td>"
        f"<td><strong>{f_d(cv_agg['aurc_joint'])}</strong></td>"
        f"<td><strong>{f_d(cv_agg['sufficiency_auroc'])}</strong></td>"
        f"<td><strong>{f_d(cv_agg['sufficiency_ece'])}</strong></td></tr>"
    )

    # 2. Main + Ablation comparison table builder
    def build_comparison_rows(part_agg_key: str, part_raw_key: str, baro_dict: Dict[str, Any]) -> str:
        rows = [
            f"<tr><td>BARO Baseline (Pham et al., FSE'24)</td>"
            f"<td>{baro_dict['top1_sufficient']:.4f}</td>"
            f"<td>{baro_dict['top3_sufficient']:.4f}</td>"
            f"<td>{baro_dict['mrr_sufficient']:.4f}</td>"
            f"<td>{baro_dict['joint_risk_at_80_cov']:.4f}</td>"
            f"<td>{baro_dict['aurc_joint']:.4f}</td>"
            f"<td>{baro_dict['fixed_tau_coverage']:.4f}</td>"
            f"<td>{baro_dict['fixed_tau_joint_risk']:.4f}</td>"
            f"<td>{baro_dict['sufficiency_auroc']:.4f}</td></tr>"
        ]
        for mkey in MODEL_ORDER:
            rep = reports[mkey]
            agg = rep[part_agg_key]
            cls = " class='highlight'" if mkey == "easrca_qwen25_7b_re2" else ""
            rows.append(
                f"<tr{cls}><td><strong>{MODEL_DISPLAY[mkey]}</strong></td>"
                f"<td>{f_d(agg['top1_sufficient'])}</td>"
                f"<td>{f_d(agg['top3_sufficient'])}</td>"
                f"<td>{f_d(agg['mrr_sufficient'])}</td>"
                f"<td>{f_d(agg['joint_risk_at_80_cov'])}</td>"
                f"<td>{f_d(agg['aurc_joint'])}</td>"
                f"<td>{f_d(agg['fixed_tau_coverage'])}</td>"
                f"<td>{f_d(agg['fixed_tau_joint_risk'])}</td>"
                f"<td>{f_d(agg['sufficiency_auroc'])}</td></tr>"
            )
        return "\n".join(rows)

    int_comp_rows = build_comparison_rows(
        "aggregated_internal_heldout_test", "internal_heldout_test", baro_int
    )
    ext_comp_rows = build_comparison_rows(
        "aggregated_external_ood_test", "external_ood_test", baro_ext
    )

    # 3. Per-Seed & Group-Bootstrap 95% CI table for Main Proposed Model
    seed_rows = []
    for sr in sruns_main:
        s = sr["run_seed"]
        ep = sr["best_epoch"]
        cal_p = sr["evaluation"]["calibration_params"]
        int_m = sr["evaluation"]["internal_heldout_test"]["paired_metrics"]
        int_ci = sr["evaluation"]["internal_heldout_test"]["bootstrap_ci"]
        ext_m = sr["evaluation"]["external_ood_test"]["paired_metrics"]
        ext_ci = sr["evaluation"]["external_ood_test"]["bootstrap_ci"]

        seed_rows.append(
            f"<tr><td>Seed {s} (Epoch {ep})</td>"
            f"<td>T_s={cal_p['temp_service']:.2f}, T_q={cal_p['temp_sufficiency']:.2f}, α={cal_p['alpha']:.2f}, τ*={cal_p['fixed_threshold_tau']:.3f}</td>"
            f"<td>{int_m['top1_sufficient']:.4f} [{int_ci['top1_sufficient']['ci_low']:.3f}, {int_ci['top1_sufficient']['ci_high']:.3f}]</td>"
            f"<td>{int_m['joint_risk_at_80_cov']:.4f} [{int_ci['joint_risk_at_80_cov']['ci_low']:.3f}, {int_ci['joint_risk_at_80_cov']['ci_high']:.3f}]</td>"
            f"<td>{ext_m['top1_sufficient']:.4f} [{ext_ci['top1_sufficient']['ci_low']:.3f}, {ext_ci['top1_sufficient']['ci_high']:.3f}]</td>"
            f"<td>{ext_m['mrr_sufficient']:.4f} [{ext_ci['mrr_sufficient']['ci_low']:.3f}, {ext_ci['mrr_sufficient']['ci_high']:.3f}]</td>"
            f"<td>{ext_m['joint_risk_at_80_cov']:.4f} [{ext_ci['joint_risk_at_80_cov']['ci_low']:.3f}, {ext_ci['joint_risk_at_80_cov']['ci_high']:.3f}]</td>"
            f"<td>{ext_m['aurc_joint']:.4f} [{ext_ci['aurc_joint']['ci_low']:.3f}, {ext_ci['aurc_joint']['ci_high']:.3f}]</td></tr>"
        )

    # 4. Simulated Missingness Sweeps Table (3-seed Mean ± Std)
    sweep_labels = [
        ("complete_visible", "Tam Görünür Veri (No Simulated Mask)"),
        ("trace_sampling_10pct", "Trace Tail Sampling (%90 İz Kaybı / %10 Koruma)"),
        ("metric_channel_drop_40pct", "Metric Channel Drop (%40 Metrik Kanalı Kaybı)"),
        ("service_blackout_30pct", "Service Blackout (%30 Servis Ajan Çökmesi)"),
        ("temporal_gap_50pct", "Temporal Gap (%50 Tanı Penceresi Kesintisi)"),
    ]
    sweep_int_rows, sweep_ext_rows = [], []
    for sw_key, sw_desc in sweep_labels:
        for target_list, part_key in [
            (sweep_int_rows, "internal_heldout_test"),
            (sweep_ext_rows, "external_ood_test"),
        ]:
            t1_m, t1_s = _sweep_mean_std_across_seeds(sruns_main, part_key, sw_key, "top1_sufficient")
            t3_m, t3_s = _sweep_mean_std_across_seeds(sruns_main, part_key, sw_key, "top3_sufficient")
            mr_m, mr_s = _sweep_mean_std_across_seeds(sruns_main, part_key, sw_key, "mrr_sufficient")
            jr_m, jr_s = _sweep_mean_std_across_seeds(sruns_main, part_key, sw_key, "joint_risk_at_80_cov")
            au_m, au_s = _sweep_mean_std_across_seeds(sruns_main, part_key, sw_key, "aurc_joint")
            fc_m, fc_s = _sweep_mean_std_across_seeds(sruns_main, part_key, sw_key, "fixed_tau_coverage")
            fj_m, fj_s = _sweep_mean_std_across_seeds(sruns_main, part_key, sw_key, "fixed_tau_joint_risk")
            target_list.append(
                f"<tr><td>{sw_desc}</td>"
                f"<td>{f_ms(t1_m, t1_s)}</td>"
                f"<td>{f_ms(t3_m, t3_s)}</td>"
                f"<td>{f_ms(mr_m, mr_s)}</td>"
                f"<td>{f_ms(jr_m, jr_s)}</td>"
                f"<td>{f_ms(au_m, au_s)}</td>"
                f"<td>{f_ms(fc_m, fc_s)}</td>"
                f"<td>{f_ms(fj_m, fj_s)}</td></tr>"
            )

    # 5. Computational Cost Table across Variants (RTX 5090)
    cost_rows = []
    for mkey in MODEL_ORDER:
        c_list = [sr["evaluation"]["computational_cost"] for sr in reports[mkey]["seed_runs"]]
        lat_mean = float(np.mean([c["mean_latency_ms"] for c in c_list]))
        lat_p95 = float(np.mean([c["p95_latency_ms"] for c in c_list]))
        ptok = float(np.mean([c["mean_prompt_tokens"] for c in c_list]))
        gtok = float(np.mean([c["mean_graph_tokens"] for c in c_list]))
        ttok = float(np.mean([c["mean_total_tokens"] for c in c_list]))
        vram = float(np.max([c["max_gpu_mem_mb"] for c in c_list]))
        cost_rows.append(
            f"<tr><td>{MODEL_DISPLAY[mkey]}</td>"
            f"<td>{lat_mean:.2f} ms</td>"
            f"<td>{lat_p95:.2f} ms</td>"
            f"<td>{ptok:.1f}</td>"
            f"<td>{gtok:.1f}</td>"
            f"<td>{ttok:.1f}</td>"
            f"<td>{vram:.1f} MB</td></tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8"/>
<title>EASRCA Q1 Deney Sonuçları Raporu</title>
<style>
  @page {{ size: A4 landscape; margin: 12mm 14mm; }}
  body {{ font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; color: #0f172a; font-size: 9.5pt; line-height: 1.42; }}
  h1 {{ font-size: 16pt; color: #0f172a; margin-bottom: 3px; border-bottom: 2.5px solid #0f766e; padding-bottom: 5px; }}
  h2 {{ font-size: 12pt; color: #0f766e; margin-top: 14px; margin-bottom: 6px; border-left: 4px solid #0f766e; padding-left: 8px; }}
  h3 {{ font-size: 10.5pt; color: #1e293b; margin-top: 10px; margin-bottom: 4px; }}
  .subtitle {{ font-size: 9.5pt; color: #334155; margin-bottom: 10px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 6px 0 12px 0; font-size: 8.5pt; }}
  th {{ background-color: #0f172a; color: #ffffff; font-weight: bold; text-align: center; padding: 5px 6px; border: 1px solid #334155; }}
  td {{ padding: 4.5px 6px; border: 1px solid #cbd5e1; text-align: center; }}
  td:first-child {{ text-align: left; }}
  tr:nth-child(even) {{ background-color: #f8fafc; }}
  tr.highlight {{ background-color: #ccfbf1 !important; font-weight: bold; }}
  .box {{ background-color: #f1f5f9; border: 1px solid #94a3b8; border-left: 4px solid #0f766e; padding: 8px 10px; margin: 8px 0; border-radius: 4px; }}
  .fig-box {{ text-align: center; margin: 10px 0; page-break-inside: avoid; }}
  .fig-box img {{ max-width: 98%; height: auto; border: 1px solid #cbd5e1; }}
  .caption {{ font-size: 8.5pt; color: #475569; font-style: italic; margin-top: 3px; }}
  .page-break {{ page-break-before: always; }}
</style>
</head>
<body>

<h1>Evidence-Aware Selective Root Cause Analysis for Microservices with a Graph–LLM Architecture</h1>
<div class="subtitle">
  <strong>Q1 Dergi Seviyesi Tam Deneysel Sonuç Raporu</strong> |
  Yazarlar: Zehra Şimşek, Hilal Öztemel, Kazım Yıldız |
  Donanım: NVIDIA GeForce RTX 5090 (32 GB VRAM) | Veri Seti: RCAEval RE2 (270 Gerçek Arıza Vakası)
</div>

<div class="box">
  <strong>Temel Deneysel Bulguların Özeti:</strong>
  <ul>
    <li><strong>5-Katlı Grup Çapraz Doğrulama (5-Fold Group CV, {cv_num_cases} Kaynak Vaka):</strong> Önerilen <code>R-GCN + Qwen2.5-7B-Instruct (QLoRA)</code> mimarisi out-of-fold doğrulamada <strong>Top-1 = {f_d(cv_agg['top1_sufficient'])}</strong>, <strong>Top-3 = {f_d(cv_agg['top3_sufficient'])}</strong>, <strong>MRR = {f_d(cv_agg['mrr_sufficient'])}</strong> ve <strong>Sufficiency AUROC = {f_d(cv_agg['sufficiency_auroc'])}</strong> elde etmiştir.</li>
    <li><strong>Kilitli İç Test Seti (Internal Held-Out Test — Online Boutique + Sock Shop):</strong> Önerilen model <strong>Top-1 = {f_d(main_int_agg['top1_sufficient'])}</strong>, <strong>MRR = {f_d(main_int_agg['mrr_sufficient'])}</strong>, <strong>Joint Risk @ 80% Cov = {f_d(main_int_agg['joint_risk_at_80_cov'])}</strong> ve <strong>AURC = {f_d(main_int_agg['aurc_joint'])}</strong> elde etmiştir.{case_int_summary}</li>
    <li><strong>Kilitli Dış OOD Test Seti (External OOD Test — Train Ticket):</strong> Önerilen model <strong>Top-1 = {f_d(main_ext_agg['top1_sufficient'])}</strong>, <strong>MRR = {f_d(main_ext_agg['mrr_sufficient'])}</strong>, <strong>Joint Risk @ 80% Cov = {f_d(main_ext_agg['joint_risk_at_80_cov'])}</strong> ve <strong>AURC = {f_d(main_ext_agg['aurc_joint'])}</strong> elde etmiştir.{case_ext_summary}</li>
  </ul>
</div>

<h2>1. Sıfır-Sızıntılı (Zero-Leakage) Veri Bölünmesi ve Gerçek Heterojen Kanıt Grafı Topolojisi</h2>
<p>
  Tüm deneylerde veri bölünmesi <code>split_seed = 2026</code> ile <code>service–fault group</code> düzeyinde sabitlenmiş; aynı arıza grubunun 3 tekrarı ve türetilen 3 görünümü (<code>orig</code>, <code>preserved</code>, <code>critical_missing</code>) her zaman aynı bölmede tutulmuştur. Model eğitimi, QLoRA adaptör başlangıcı ve eşleştirilmiş görünüm örneklemesi ise <strong>3 bağımsız tohum (<code>run_seeds = [42, 1337, 2026]</code>)</strong> ile tekrarlanmıştır. CV kalibrasyon protokolü: <code>{calibration_protocol}</code>.
</p>

<table>
  <thead>
    <tr>
      <th>RCAEval RE2 Sistemi</th>
      <th>Deneysel Rolü ve Bölünmesi</th>
      <th>Vaka Sayısı (Grup × Tekrar)</th>
      <th>Aday Servis Düğümü</th>
      <th>Metrik Düğümü (Ort.)</th>
      <th>Log Şablon Düğümü (Ort.)</th>
      <th>İleri <code>CALLS</code> Kenarı (<code>orig / pres / crit</code>)</th>
      <th>Toplam Yönlü İlişkisel Kenar (6 Tip)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>RE2-OB</strong> (Online Boutique)</td>
      <td>Kaynak: 5-Fold CV (60) + Cal (15) + İç Held-Out Test (15)</td>
      <td>90 (30 × 3)</td>
      <td>10.0</td>
      <td>66.4</td>
      <td>39.0</td>
      <td>9.0 / 9.0 / 6.4</td>
      <td>~228.8</td>
    </tr>
    <tr>
      <td><strong>RE2-SS</strong> (Sock Shop)</td>
      <td>Kaynak: 5-Fold CV (60) + Cal (15) + İç Held-Out Test (15)</td>
      <td>90 (30 × 3)</td>
      <td>8.0</td>
      <td>49.4</td>
      <td>48.0</td>
      <td>0.0 / 0.0 / 0.0 <em>(Doğal İz Eksikliği)</em></td>
      <td>~194.8</td>
    </tr>
    <tr class="highlight">
      <td><strong>RE2-TT</strong> (Train Ticket)</td>
      <td><strong>Kilitli Dış OOD Test Seti (Sıfır-Atış Transfer)</strong></td>
      <td>90 (30 × 3)</td>
      <td>44.0</td>
      <td>251.6</td>
      <td>87.6</td>
      <td>50.0 / 42.2 / 39.8</td>
      <td>~778.4</td>
    </tr>
  </tbody>
</table>

<h2>2. Kaynak Sistemlerde 5-Katlı Grup Çapraz Doğrulama (5-Fold Group-Stratified CV, 120 Vaka)</h2>
<table>
  <thead>
    <tr>
      <th>CV Katı (96 Train / 24 Out-of-Fold Val)</th>
      <th>Top-1 (Suff.) ↑</th>
      <th>Top-3 (Suff.) ↑</th>
      <th>MRR (Suff.) ↑</th>
      <th>Joint Risk @ 80% Cov ↓</th>
      <th>AURC (Joint) ↓</th>
      <th>Sufficiency AUROC ↑</th>
      <th>Sufficiency ECE ↓</th>
    </tr>
  </thead>
  <tbody>
    {"".join(cv_fold_rows)}
  </tbody>
</table>

<div class="page-break"></div>

<h2>3. Ana Model, BARO Baseline ve 4 Ablasyonun Kilitli Test Setleri Üzerinde Karşılaştırması (3 Run Seed: 42, 1337, 2026)</h2>

<h3>Tablo 3A: Internal Held-Out Test (Online Boutique + Sock Shop, 30 Kilitli Vaka × 3 Görünüm = 90 Test Görünümü)</h3>
<table>
  <thead>
    <tr>
      <th>Yöntem / Ablasyon Varyantı</th>
      <th>Top-1 (Suff.) ↑</th>
      <th>Top-3 (Suff.) ↑</th>
      <th>MRR (Suff.) ↑</th>
      <th>Joint Risk @ 80% Cov ↓</th>
      <th>AURC (Joint) ↓</th>
      <th>Fixed-τ* Cov</th>
      <th>Fixed-τ* Joint Risk ↓</th>
      <th>Sufficiency AUROC ↑</th>
    </tr>
  </thead>
  <tbody>
    {int_comp_rows}
  </tbody>
</table>

<h3>Tablo 3B: External OOD Held-Out Test (Train Ticket, 90 Kilitli Vaka × 3 Görünüm = 270 Test Görünümü, 44 Aday Servis)</h3>
<table>
  <thead>
    <tr>
      <th>Yöntem / Ablasyon Varyantı</th>
      <th>Top-1 (Suff.) ↑</th>
      <th>Top-3 (Suff.) ↑</th>
      <th>MRR (Suff.) ↑</th>
      <th>Joint Risk @ 80% Cov ↓</th>
      <th>AURC (Joint) ↓</th>
      <th>Fixed-τ* Cov</th>
      <th>Fixed-τ* Joint Risk ↓</th>
      <th>Sufficiency AUROC ↑</th>
    </tr>
  </thead>
  <tbody>
    {ext_comp_rows}
  </tbody>
</table>

<div class="fig-box">
  <img src="data:image/png;base64,{figs['fig1']}" width="650" alt="Risk Coverage Curves"/>
  <div class="caption">Şekil 1: Internal Held-Out Test (sol) ve External OOD Train Ticket (sağ) üzerinde Birleşik Seçici Risk–Kapsam (Joint Risk–Coverage) eğrileri.</div>
</div>

<div class="fig-box">
  <img src="data:image/png;base64,{figs['fig2']}" width="650" alt="Ablation Comparison"/>
  <div class="caption">Şekil 2: 3 bağımsız run seed üzerinden önerilen model, BARO temel modeli ve 4 ablasyon varyantının karşılaştırması.</div>
</div>

<div class="page-break"></div>

<h2>4. Önerilen Modelin Tohum Bazlı (Seed 42, 1337, 2026) Kalibrasyon ve Grup-Bootstrap %95 Güven Aralıkları</h2>
<table>
  <thead>
    <tr>
      <th>Run Seed</th>
      <th>Kaynak Kalibrasyon Parametreleri (30 Vaka)</th>
      <th>Internal Top-1 [95% Bootstrap CI]</th>
      <th>Internal Joint Risk@80% [95% CI]</th>
      <th>External OOD Top-1 [95% Bootstrap CI]</th>
      <th>External OOD MRR [95% Bootstrap CI]</th>
      <th>External Joint Risk@80% [95% CI]</th>
      <th>External AURC [95% Bootstrap CI]</th>
    </tr>
  </thead>
  <tbody>
    {"".join(seed_rows)}
  </tbody>
</table>

<h2>5. Eksik Gözlem Taramaları (Simulated Missingness Sweeps — Ham Kayıtlara Maske Uygulandıktan Sonra Graf/Metin Yeniden Üretimi)</h2>

<h3>Tablo 5A: Internal Held-Out Test (OB + SS) Eksik Veri Dayanıklılığı (3 Run Seed Mean ± Std)</h3>
<table>
  <thead>
    <tr>
      <th>Eksiklik Mekanizması ve Şiddeti</th>
      <th>Top-1 (Suff.) ↑</th>
      <th>Top-3 (Suff.) ↑</th>
      <th>MRR (Suff.) ↑</th>
      <th>Joint Risk @ 80% Cov ↓</th>
      <th>AURC (Joint) ↓</th>
      <th>Fixed-τ* Cov</th>
      <th>Fixed-τ* Joint Risk ↓</th>
    </tr>
  </thead>
  <tbody>
    {"".join(sweep_int_rows)}
  </tbody>
</table>

<h3>Tablo 5B: External OOD Test (Train Ticket) Eksik Veri Dayanıklılığı (3 Run Seed Mean ± Std)</h3>
<table>
  <thead>
    <tr>
      <th>Eksiklik Mekanizması ve Şiddeti</th>
      <th>Top-1 (Suff.) ↑</th>
      <th>Top-3 (Suff.) ↑</th>
      <th>MRR (Suff.) ↑</th>
      <th>Joint Risk @ 80% Cov ↓</th>
      <th>AURC (Joint) ↓</th>
      <th>Fixed-τ* Cov</th>
      <th>Fixed-τ* Joint Risk ↓</th>
    </tr>
  </thead>
  <tbody>
    {"".join(sweep_ext_rows)}
  </tbody>
</table>

<div class="fig-box">
  <img src="data:image/png;base64,{figs['fig3']}" width="650" alt="Missingness Sweeps"/>
  <div class="caption">Şekil 3: Dört farklı ham telemetri kaybı mekanizması altında önerilen Graph–LLM mimarisinin kök neden ve seçici risk dayanıklılığı.</div>
</div>

<h2>6. RTX 5090 Üzerinde Hesaplama Maliyeti ve Kaynak Tüketimi (Inference Latency, Token & GPU VRAM)</h2>
<table>
  <thead>
    <tr>
      <th>Model Varyantı</th>
      <th>Ort. Çıkarım Süresi (ms / vaka)</th>
      <th>P95 Çıkarım Süresi (ms / vaka)</th>
      <th>Ort. Metin Prompt Token</th>
      <th>Ort. Enjekte Graf Token</th>
      <th>Ort. Toplam Token</th>
      <th>Tepe GPU VRAM Kullanımı</th>
    </tr>
  </thead>
  <tbody>
    {"".join(cost_rows)}
  </tbody>
</table>

<h2>7. Q1 Makale Tartışma (Discussion) Bölümü İçin Bilimsel Çıkarımlar</h2>
{discussion_html}

</body>
</html>
"""


def main() -> None:
    reports = _load_all_reports()
    figs = _generate_figures(reports)
    html_str = build_html_report(reports, figs)

    html_path = OUT_DIR / "EASRCA_Q1_Tum_Deney_Sonuclari_Raporu.html"
    html_path.write_text(html_str, encoding="utf-8")

    # Convert HTML -> PDF via headless LibreOffice
    env = dict(os.environ)
    env["HOME"] = "/tmp"
    subprocess.run(
        [
            "libreoffice",
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(OUT_DIR),
            str(html_path),
        ],
        env=env,
        check=True,
    )
    pdf_out = OUT_DIR / "EASRCA_Q1_Tum_Deney_Sonuclari_Raporu.pdf"
    root_pdf = ROOT / "EASRCA_Q1_Tum_Deney_Sonuclari_Raporu.pdf"
    if pdf_out.exists():
        root_pdf.write_bytes(pdf_out.read_bytes())
        print(f"PDF Report created successfully:\n - {root_pdf}\n - {pdf_out}")
    else:
        raise RuntimeError("PDF conversion failed.")


if __name__ == "__main__":
    main()
