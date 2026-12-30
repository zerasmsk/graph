# EASRCA Held-Out Test Results and Figures

This document contains the locked held-out test results only. Training and development epoch logs are intentionally excluded from the result tables below.

Source data: [summary_report.json](../outputs/easrca_qwen25_7b_re2_v2/summary_report.json)
Original complete experiment log: [run_fixed.log](../outputs/easrca_qwen25_7b_re2_v2/run_fixed.log)
Test-only log: [test_results_only.log](test_results_only.log)

## Test protocol

| Partition | Dataset | Cases | Views | Role |
|---|---|---:|---:|---|
| Internal held-out | Online Boutique + Sock Shop | 30 | 3 per case | Locked test |
| External OOD | Train Ticket | 90 | 3 per case | Locked unseen-system test |

The reported EASRCA values are the mean ± standard deviation over independent run seeds 42, 1337, and 2026. Risk and AURC are lower-is-better metrics; Top-1, Top-3, MRR, coverage, and Sufficiency AUROC are higher-is-better metrics.

## Internal held-out test

| Method | Top-1 | Top-3 | MRR | Joint Risk @ 80% | AURC | Fixed-τ Coverage | Fixed-τ Joint Risk | Sufficiency AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BARO | 0.5667 | 0.9000 | 0.7547 | 0.5694 | 0.5130 | 0.9556 | 0.6163 | 0.7903 |
| EASRCA | 0.8667 ± 0.0471 | 0.9167 ± 0.0236 | 0.9069 ± 0.0246 | 0.2778 ± 0.0393 | 0.1158 ± 0.0162 | 0.8259 ± 0.0554 | 0.2977 ± 0.0569 | 0.9946 ± 0.0076 |

Case-level original-view check: n=30, Top-1=0.8667, Joint Risk@80=0.0278.

## External OOD held-out test

| Method | Top-1 | Top-3 | MRR | Joint Risk @ 80% | AURC | Fixed-τ Coverage | Fixed-τ Joint Risk | Sufficiency AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BARO | 0.2167 | 0.7000 | 0.4696 | 0.8611 | 0.8218 | 0.5037 | 0.8456 | 0.7492 |
| EASRCA | 0.4648 ± 0.0703 | 0.7000 ± 0.0283 | 0.6099 ± 0.0493 | 0.6204 ± 0.0684 | 0.5661 ± 0.1674 | 0.6938 ± 0.0463 | 0.5698 ± 0.0942 | 0.9951 ± 0.0064 |

Case-level original-view check: n=90, Top-1=0.4852, Joint Risk@80=0.4444.

## Raw test log

The complete test-only output is preserved in [test_results_only.log](test_results_only.log). It contains no train/dev epoch metrics.

~~~text
[INTERNAL HELD-OUT TEST]
dataset=Online Boutique + Sock Shop
num_cases=30
num_evaluated_views=90

[seed=42]
top1_sufficient=0.900000
top3_sufficient=0.900000
mrr_sufficient=0.921825
joint_risk_at_80_cov=0.250000
aurc_joint=0.096620
fixed_tau_coverage=0.900000
fixed_tau_joint_risk=0.333333
sufficiency_auroc=1.000000

[seed=1337]
top1_sufficient=0.900000
top3_sufficient=0.950000
mrr_sufficient=0.926667
joint_risk_at_80_cov=0.250000
aurc_joint=0.114753
fixed_tau_coverage=0.766667
fixed_tau_joint_risk=0.217391
sufficiency_auroc=0.983889

[seed=2026]
top1_sufficient=0.800000
top3_sufficient=0.900000
mrr_sufficient=0.872222
joint_risk_at_80_cov=0.333333
aurc_joint=0.136160
fixed_tau_coverage=0.811111
fixed_tau_joint_risk=0.342466
sufficiency_auroc=1.000000

[aggregated_internal_heldout_test_mean_std]
top1_sufficient=0.866667 +/- 0.047140
top3_sufficient=0.916667 +/- 0.023570
mrr_sufficient=0.906905 +/- 0.024604
joint_risk_at_80_cov=0.277778 +/- 0.039284
aurc_joint=0.115844 +/- 0.016160
fixed_tau_coverage=0.825926 +/- 0.055432
fixed_tau_joint_risk=0.297730 +/- 0.056930
sufficiency_auroc=0.994630 +/- 0.007595

[EXTERNAL OOD HELD-OUT TEST]
dataset=Train Ticket
num_cases=90
num_evaluated_views=270

[seed=42]
top1_sufficient=0.466667
top3_sufficient=0.711111
mrr_sufficient=0.612288
joint_risk_at_80_cov=0.611111
aurc_joint=0.623651
fixed_tau_coverage=0.759259
fixed_tau_joint_risk=0.595122
sufficiency_auroc=0.986111

[seed=1337]
top1_sufficient=0.550000
top3_sufficient=0.727778
mrr_sufficient=0.669087
joint_risk_at_80_cov=0.541667
aurc_joint=0.338532
fixed_tau_coverage=0.659259
fixed_tau_joint_risk=0.443820
sufficiency_auroc=0.999938

[seed=2026]
top1_sufficient=0.377778
top3_sufficient=0.661111
mrr_sufficient=0.548314
joint_risk_at_80_cov=0.708333
aurc_joint=0.736261
fixed_tau_coverage=0.662963
fixed_tau_joint_risk=0.670391
sufficiency_auroc=0.999259

[aggregated_external_ood_test_mean_std]
top1_sufficient=0.464815 +/- 0.070322
top3_sufficient=0.700000 +/- 0.028328
mrr_sufficient=0.609896 +/- 0.049334
joint_risk_at_80_cov=0.620370 +/- 0.068356
aurc_joint=0.566148 +/- 0.167386
fixed_tau_coverage=0.693827 +/- 0.046292
fixed_tau_joint_risk=0.569778 +/- 0.094217
sufficiency_auroc=0.995103 +/- 0.006364
~~~

## Figures

### Figure 1 — Main test metric comparison

![EASRCA versus BARO on locked internal and external held-out tests](figures/figure1_main_metrics.png)

This figure compares EASRCA with BARO on ranking, selective-risk, and sufficiency metrics for both test settings.

### Figure 2 — Test risk–coverage curves

![Risk–coverage behavior on locked internal and external held-out tests](figures/figure2_risk_coverage.png)

This figure shows the test-only risk–coverage behavior. The internal test has substantially lower risk; the external OOD test shows reduced transfer performance and wider seed variation.

PDF versions are also available: [figure1_main_metrics.pdf](figures/figure1_main_metrics.pdf) and [figure2_risk_coverage.pdf](figures/figure2_risk_coverage.pdf).

## Scope note

This document is a test-results artifact. It intentionally does not use train/dev epoch pairs as test evidence. The training-versus-development diagnostic remains available separately as [figure3_training_vs_dev.png](figures/figure3_training_vs_dev.png), but it is not part of the test-result figures above.
