# EASRCA Main Experiment: Test Results and Figures

Source: `outputs/easrca_qwen25_7b_re2_v2/summary_report.json`  
Locked split seed: `2026`  
Independent run seeds: `42`, `1337`, `2026`

## Dataset protocol

| Partition | Systems | Cases | Views | Role |
|---|---|---:|---:|---|
| Source CV pool | Online Boutique + Sock Shop | 120 | — | Group-stratified 5-fold CV |
| Calibration | Online Boutique + Sock Shop | 30 | — | Source-only threshold calibration |
| Internal held-out | Online Boutique + Sock Shop | 30 | 3 per case | Locked test |
| External OOD | Train Ticket | 90 | 3 per case | Locked unseen-system test |

## Cross-validation

| Metric | Mean ± SD |
|---|---:|
| Top-1 (sufficient view) | 0.9125 ± 0.0651 |
| MRR (sufficient view) | 0.9510 ± 0.0394 |
| Joint Risk @ 80% Coverage | 0.2448 ± 0.0539 |
| AURC (Joint) | 0.1209 ± 0.0459 |
| Sufficiency AUROC | 0.9974 ± 0.0052 |

## Internal held-out test

| Method | Top-1 | Top-3 | MRR | Joint Risk @ 80% | AURC | Fixed-τ Coverage | Fixed-τ Joint Risk | Sufficiency AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BARO | 0.5667 | 0.9000 | 0.7547 | 0.5694 | 0.5130 | 0.9556 | 0.6163 | 0.7903 |
| EASRCA | 0.8667 ± 0.0471 | 0.9167 ± 0.0236 | 0.9069 ± 0.0246 | 0.2778 ± 0.0393 | 0.1158 ± 0.0162 | 0.8259 ± 0.0554 | 0.2977 ± 0.0569 | 0.9946 ± 0.0076 |

Case-level original-view check: Top-1 `0.8667`; Joint Risk @ 80% `0.0278`.

## External OOD test

| Method | Top-1 | Top-3 | MRR | Joint Risk @ 80% | AURC | Fixed-τ Coverage | Fixed-τ Joint Risk | Sufficiency AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BARO | 0.2167 | 0.7000 | 0.4696 | 0.8611 | 0.8218 | 0.5037 | 0.8456 | 0.7492 |
| EASRCA | 0.4648 ± 0.0703 | 0.7000 ± 0.0283 | 0.6099 ± 0.0493 | 0.6204 ± 0.0684 | 0.5661 ± 0.1674 | 0.6938 ± 0.0463 | 0.5698 ± 0.0942 | 0.9951 ± 0.0064 |

Case-level original-view check: Top-1 `0.4852`; Joint Risk @ 80% `0.4444`.

## Figures

### Figure 1 — Main metric comparison

![EASRCA versus BARO on locked internal and external tests](figures/figure1_main_metrics.png)

The proposed method improves ranking and sufficiency discrimination on both test settings. Risk metrics are lower for EASRCA than for BARO, although the external OOD risk remains substantially higher than the internal risk.

### Figure 2 — Risk–coverage curves

![Risk–coverage behavior on locked test sets](figures/figure2_risk_coverage.png)

The internal curve shows a strong low-risk region at lower coverage. On the external system, EASRCA remains below the BARO curve for most coverage levels but has a wider seed-to-seed spread.

### Figure 3 — Training and development behavior

![Training versus development performance](figures/figure3_training_vs_dev.png)

The selected epochs are 4, 2, and 3 for run seeds 42, 1337, and 2026, respectively. Training Top-1 approaches 1.0 while development performance is lower, so the paper should describe early stopping as a mitigation rather than claim that overfitting is absent.

## Reproducible figure generation

```bash
python scripts/generate_result_figures.py
```

The script reads the completed summary and training log; it does not retrain the model.

