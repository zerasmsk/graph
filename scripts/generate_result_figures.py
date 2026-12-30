#!/usr/bin/env python3
"""Generate publication-ready figures from the completed EASRCA experiment."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PALETTE = {
    "internal_baro": "#9aa6b2",
    "internal_proposed": "#1f77b4",
    "external_baro": "#c7cdd3",
    "external_proposed": "#d95f02",
}


def metric(summary: dict, split: str, key: str, source: str = "aggregated") -> tuple[float, float]:
    name = f"aggregated_{split}"
    obj = summary[name][key] if source == "aggregated" else summary[source][split][key]
    if isinstance(obj, dict):
        return float(obj["mean"]), float(obj.get("std", 0.0))
    return float(obj), 0.0


def save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def main_metrics(summary: dict, out_dir: Path) -> None:
    positive = [
        ("Top-1", "top1_sufficient"),
        ("MRR", "mrr_sufficient"),
        ("Sufficiency AUROC", "sufficiency_auroc"),
    ]
    risk = [
        ("Joint Risk @ 80%", "joint_risk_at_80_cov"),
        ("AURC", "aurc_joint"),
        ("Fixed-τ Joint Risk", "fixed_tau_joint_risk"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, metrics, title in zip(
        axes,
        [positive, risk],
        ["Ranking and sufficiency performance", "Selective-risk metrics (lower is better)"],
    ):
        x = np.arange(len(metrics))
        width = 0.19
        series = [
            ("Internal BARO", "internal_baro", "internal_heldout_test", "baro_baseline"),
            ("Internal EASRCA", "internal_proposed", "internal_heldout_test", "aggregated"),
            ("External BARO", "external_baro", "external_ood_test", "baro_baseline"),
            ("External EASRCA", "external_proposed", "external_ood_test", "aggregated"),
        ]
        for idx, (label, color_key, split, source) in enumerate(series):
            vals = []
            errs = []
            for _, key in metrics:
                if source == "baro_baseline":
                    val = float(summary[source][split][key])
                    err = 0.0
                else:
                    val, err = metric(summary, split, key)
                vals.append(val)
                errs.append(err)
            ax.bar(
                x + (idx - 1.5) * width,
                vals,
                width,
                yerr=errs,
                capsize=3,
                label=label,
                color=PALETTE[color_key],
                edgecolor="#263238",
                linewidth=0.5,
            )
        ax.set_title(title, fontsize=11, pad=10)
        ax.set_xticks(x, [label for label, _ in metrics], rotation=18, ha="right")
        ax.set_ylim(0, 1.05)
        ax.set_ylabel("Score")
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(loc="upper right", fontsize=8, frameon=False)
    fig.suptitle("EASRCA versus BARO on locked internal and external tests", fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, out_dir, "figure1_main_metrics")


def curve_on_grid(curve: list[dict], grid: np.ndarray) -> np.ndarray:
    ordered = sorted(curve, key=lambda row: row["coverage"])
    x = np.asarray([row["coverage"] for row in ordered], dtype=float)
    y = np.asarray([row["joint_risk"] for row in ordered], dtype=float)
    return np.interp(grid, x, y)


def risk_coverage(summary: dict, out_dir: Path) -> None:
    grid = np.linspace(0.01, 1.0, 100)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), sharey=True)
    for ax, split, title in zip(
        axes,
        ["internal_heldout_test", "external_ood_test"],
        ["Internal held-out", "External OOD"],
    ):
        curves = []
        for run in summary["seed_runs"]:
            curve = run["evaluation"][split]["paired_metrics"]["risk_coverage_curve"]
            values = curve_on_grid(curve, grid)
            curves.append(values)
            ax.plot(grid, values, color="#1f77b4" if split.startswith("internal") else "#d95f02", alpha=0.22, linewidth=1)
        proposed = np.vstack(curves)
        mean = proposed.mean(axis=0)
        std = proposed.std(axis=0)
        color = "#1f77b4" if split.startswith("internal") else "#d95f02"
        ax.plot(grid, mean, color=color, linewidth=2.4, label="EASRCA mean ± SD")
        ax.fill_between(grid, np.maximum(0, mean - std), np.minimum(1, mean + std), color=color, alpha=0.14)

        baseline = curve_on_grid(summary["baro_baseline"][split]["risk_coverage_curve"], grid)
        ax.plot(grid, baseline, color="#59636e", linewidth=2, linestyle="--", label="BARO")
        ax.axvline(0.8, color="#333333", linewidth=1, linestyle=":")
        ax.text(0.805, 0.97, "80% coverage", fontsize=8, va="top")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Coverage")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Joint risk")
    axes[1].legend(loc="upper left", fontsize=8, frameon=False)
    fig.suptitle("Risk–coverage behavior on locked test sets", fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, out_dir, "figure2_risk_coverage")


def parse_training_log(log_path: Path) -> dict[int, list[tuple[int, float, float]]]:
    run_re = re.compile(r"\[Run Seed (\d+)\]")
    epoch_re = re.compile(
        r"Epoch\s+(\d+)/\d+.*?train_top1=([0-9.]+).*?dev_top1=([0-9.]+)"
    )
    result: dict[int, list[tuple[int, float, float]]] = {}
    current: int | None = None
    for line in log_path.read_text(encoding="utf-8").splitlines():
        run_match = run_re.search(line)
        if run_match:
            current = int(run_match.group(1))
            result.setdefault(current, [])
            continue
        if current is None:
            continue
        match = epoch_re.search(line)
        if match:
            result[current].append((int(match.group(1)), float(match.group(2)), float(match.group(3))))
    return result


def training_behavior(log_path: Path, out_dir: Path) -> None:
    runs = parse_training_log(log_path)
    fig, axes = plt.subplots(1, len(runs), figsize=(11.5, 3.8), sharey=True)
    if len(runs) == 1:
        axes = [axes]
    for ax, seed in zip(axes, sorted(runs)):
        rows = runs[seed]
        epochs = [row[0] for row in rows]
        train = [row[1] for row in rows]
        dev = [row[2] for row in rows]
        best_idx = int(np.argmax(dev))
        ax.plot(epochs, train, marker="o", color="#59636e", label="Train Top-1")
        ax.plot(epochs, dev, marker="o", color="#d95f02", label="Dev Top-1")
        ax.axvline(epochs[best_idx], color="#1f77b4", linestyle=":", linewidth=1.5)
        ax.text(
            0.04,
            0.06,
            f"selected epoch {epochs[best_idx]}",
            transform=ax.transAxes,
            fontsize=8,
            color="#1f77b4",
            va="bottom",
        )
        ax.set_title(f"Run seed {seed}")
        ax.set_xlabel("Epoch")
        ax.set_xticks(epochs)
        ax.set_ylim(0.6, 1.03)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Top-1 accuracy")
    axes[-1].legend(loc="lower right", fontsize=8, frameon=False)
    fig.suptitle("Training versus development performance", fontsize=13, y=1.02)
    fig.tight_layout()
    save_fig(fig, out_dir, "figure3_training_vs_dev")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, default=Path("outputs/easrca_qwen25_7b_re2_v2/summary_report.json"))
    parser.add_argument("--log", type=Path, default=Path("outputs/easrca_qwen25_7b_re2_v2/run_fixed.log"))
    parser.add_argument("--output-dir", type=Path, default=Path("paper/figures"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads(args.summary.read_text(encoding="utf-8"))
    main_metrics(summary, args.output_dir)
    risk_coverage(summary, args.output_dir)
    training_behavior(args.log, args.output_dir)
    print(f"Wrote figures to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
