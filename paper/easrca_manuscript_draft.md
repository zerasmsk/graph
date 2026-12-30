# Evidence-Aware Selective Root Cause Analysis for Microservices with a Graph–LLM Architecture

## Abstract

Root cause analysis (RCA) in microservice systems must identify the faulty service while also determining whether the available telemetry is sufficient to support a reliable decision. This paper presents EASRCA, an evidence-aware selective RCA framework that combines a heterogeneous relational graph convolutional network (R-GCN) with Qwen2.5-7B-Instruct adapted using QLoRA. The graph encoder represents service, metric, and log evidence using typed relations, while a service-pointer head produces candidate-specific RCA scores and an evidence-sufficiency head estimates whether the observation is adequate for an actionable prediction. EASRCA is trained with a multi-objective loss covering RCA supervision, sufficiency prediction, invariance to harmless evidence removal, and sensitivity to critical evidence removal. We evaluate the method under a locked, group-stratified, leakage-safe protocol using 120 cases for source cross-validation, 30 cases for calibration, 30 cases for internal held-out testing, and 90 cases from an unseen system for external out-of-distribution (OOD) testing. Across three independent run seeds, EASRCA obtains an out-of-fold Top-1 accuracy of 0.9125 ± 0.0651. On the internal held-out systems, it reaches 0.8667 ± 0.0471 Top-1 accuracy and a joint risk of 0.2778 at 80% coverage, compared with 0.5667 and 0.5694 for the BARO baseline. On the external OOD system, performance decreases to 0.4648 ± 0.0703 Top-1 accuracy and 0.6204 joint risk at 80% coverage, while remaining above the baseline Top-1 accuracy of 0.2167. These results indicate strong in-distribution performance and improved selective behavior, but also expose a substantial cross-system generalization gap. We therefore treat external transfer and the absence of full human-adjudicated sufficiency labels as central limitations rather than making unrestricted generalization claims.

**Keywords:** microservice root cause analysis; evidence sufficiency; selective prediction; heterogeneous graphs; relational graph convolutional networks; large language models; QLoRA; out-of-distribution evaluation

## 1. Introduction

Modern microservice applications generate heterogeneous telemetry, including distributed traces, time-series metrics, and logs. When a failure occurs, the operational objective is not merely to rank a service that may be associated with the incident. An RCA system should also indicate whether the available evidence is sufficient for a trustworthy decision and should abstain or reduce confidence when critical evidence is missing. This requirement becomes more difficult under partial observability, because telemetry loss may be caused by sampling, service blackout, metric-channel drop, temporal gaps, or the failure itself.

Existing RCA approaches often treat the observation as a complete feature vector or optimize only the root-cause ranking objective. Such formulations can produce a confident answer from an incomplete observation and may fail when the target system, service topology, or fault distribution changes. The problem is particularly important for zero-shot transfer, where the model must score candidate services in a system that was not used for training.

We propose Evidence-Aware Selective Root Cause Analysis (EASRCA), a graph–LLM architecture designed around three principles. First, telemetry is converted into a heterogeneous evidence graph while preserving modality availability and missingness information. Second, a relational graph encoder produces system-agnostic service representations that are projected into a Qwen2.5-7B-Instruct language model through graph tokens and compact evidence summaries. Third, RCA confidence is coupled with an evidence-sufficiency estimate, enabling selective prediction and risk–coverage evaluation.

The main contributions are:

1. A heterogeneous, raw-first evidence representation that models services, metrics, and logs with typed directed relations and explicit missingness indicators.
2. A graph–LLM RCA architecture with a candidate-set service pointer head and an evidence-sufficiency head, trained using paired harmless-removal and critical-removal views.
3. A locked, group-stratified evaluation protocol that separates source cross-validation, source calibration, internal held-out testing, and external OOD testing without using target-system labels for training or threshold selection.
4. An empirical analysis showing strong source and internal performance, improvement over the BARO baseline, and a measurable limitation in transfer to the unseen Train Ticket system.

## 2. Related Work

### 2.1 Root cause analysis in microservice systems

Microservice RCA methods use traces, logs, metrics, service dependency graphs, or combinations of these modalities. Trace-based methods exploit request paths and latency propagation, while metric- and log-based methods identify anomalous services or fault signatures. A recurring limitation is that the evidence modalities are either processed independently or aggregated without explicitly modelling the reliability of the observation. Relevant RCA studies and benchmark descriptions should be cited here after bibliographic verification [R1–R4].

### 2.2 Graph-based representation learning for distributed systems

Graph neural networks are suitable for microservice environments because service dependencies and telemetry provenance are relational rather than purely Euclidean. Relational GCNs extend message passing to typed edges and are therefore appropriate when calls, measurements, and log emissions have different semantics [R5]. EASRCA uses this relational structure while retaining explicit modality availability and temporal summary features.

### 2.3 LLMs and parameter-efficient adaptation for operational data

Large language models can integrate structured representations with textual evidence summaries. However, full fine-tuning is expensive and can overfit small operational datasets. QLoRA provides a memory-efficient parameter-efficient adaptation strategy by quantizing the base model and training low-rank updates [R6]. In EASRCA, QLoRA is restricted to selected attention projections and is combined with early stopping and weight decay.

### 2.4 Selective prediction and uncertainty-aware RCA

Selective prediction evaluates whether a model can reduce its error by abstaining on uncertain instances. Risk–coverage curves, AURC, and fixed-threshold risk are useful when an RCA system is expected to defer unsupported decisions [R7]. EASRCA extends this perspective by learning an evidence-sufficiency score and reporting joint risk at a specified coverage level.

## 3. Materials and Methods

### 3.1 Problem formulation

Let an incident observation be represented by a set of telemetry records $X$, a candidate service set $V$, and a root-cause label $y \in V$. The model produces a candidate score $p(v \mid X)$ for each $v \in V$, together with an evidence-sufficiency score $q(X) \in (0,1)$. The final selective decision is based on the predicted root cause and a calibrated combination of sufficiency and the top-two candidate margin:

\[
s(X) = f\left(q(X), p_{(1)}(X)-p_{(2)}(X)\right),
\]

where $p_{(1)}$ and $p_{(2)}$ are the largest and second-largest candidate scores. The calibration parameters are learned only on the locked source calibration split.

### 3.2 Heterogeneous evidence graph

EASRCA constructs a heterogeneous graph with service, metric, and log nodes. Metric nodes contain robust reference statistics, magnitude of change, peak deviation, trend, and missingness indicators. Log nodes contain frozen text embeddings and inter-period variation features extracted from Drain-parsed templates. Service nodes aggregate service-level evidence.

The graph contains six directed relation types: `CALLS`, `MEASURED_AT`, and `EMITTED_BY`, together with their message-passing inverses `CALLED_BY`, `HAS_METRIC`, and `EMITS_LOG`. Call edges are matched using parent–child spans within the same trace identifier. Missing observations are not zero-imputed. Instead, modality availability and temporal-gap indicators are retained as explicit features.

### 3.3 Raw-first paired views

For each case, the experiment constructs budget-matched evidence views: an original view, a preserved-evidence view, and a critical-missing view. Masking is applied directly to raw telemetry records before graph construction and textual summarization. The training objective therefore cannot rely on a post-hoc mask applied only to derived features.

Harmless evidence removal is used to encourage prediction invariance, whereas critical evidence removal is used to encourage a reduction in sufficiency. The default experiment uses deterministic `silver_rule` sufficiency labels. No expert-adjudicated labels are used in the reported run, which is explicitly treated as a limitation.

### 3.4 Graph–LLM architecture

The graph encoder is a two-layer heterogeneous R-GCN with 256-dimensional hidden representations. Candidate service representations are projected into graph tokens and interleaved with concise textual evidence summaries supplied to Qwen2.5-7B-Instruct. The language model is adapted using 4-bit NF4 QLoRA. To reduce over-parameterization, the reported configuration uses LoRA rank 4, alpha 8, dropout 0.10, and updates only the `q_proj` and `v_proj` modules.

The service-pointer head scores arbitrary candidate sets, making the output space independent of fixed system-specific class identifiers. The sufficiency head predicts the adequacy of the available evidence. This design is intended to support transfer to a previously unseen service system.

### 3.5 Training objective and regularization

The total loss is a weighted combination of four objectives:

\[
\mathcal{L} = \mathcal{L}_{RCA} + \mathcal{L}_{suff} + \mathcal{L}_{cons} + \mathcal{L}_{sens}.
\]

The RCA term is evaluated on sufficient views, the sufficiency term supervises $q(X)$, the consistency term penalizes changes under harmless evidence removal, and the sensitivity term encourages a sufficiency decrease after critical evidence removal. The reported configuration uses graph dropout 0.25, AdamW weight decay 0.05, graph/head learning rate $10^{-4}$, LoRA learning rate $5\times10^{-5}$, at most eight epochs, and patience two for early stopping. Checkpoint persistence was disabled because of storage constraints; the best state was retained in memory during each run.

## 4. Experimental Design

### 4.1 Data and locked partitions

The source systems are Online Boutique and Sock Shop, containing 180 cases. The source cases are partitioned by service–fault group into a 120-case cross-validation pool, a 30-case calibration split, and a 30-case internal held-out test. The external OOD system is Train Ticket with 90 cases. The external cases are isolated from training, model selection, and threshold calibration.

The evaluation uses a group-stratified five-fold cross-validation protocol and three independent run seeds: 42, 1337, and 2026. Runtime assertions verify duplicate case/view isolation, cross-partition separation, and the absence of target-system information in the source-only calibration procedure.

### 4.2 Evaluation metrics

We report sufficient-view Top-1 accuracy, reciprocal rank (MRR), sufficiency AUROC, joint risk at 80% coverage, AURC, fixed-threshold coverage, and fixed-threshold joint risk. Lower risk and AURC are better. Results are reported as mean ± standard deviation across independent run seeds where applicable.

### 4.3 Baseline

We compare EASRCA with the BARO baseline under the same locked evaluation partitions. The comparison is made separately for the internal held-out systems and the external Train Ticket OOD system.

## 5. Experimental Results

### 5.1 Cross-validation

The group-stratified out-of-fold results are:

| Metric | EASRCA |
|---|---:|
| Top-1 (sufficient view) | 0.9125 ± 0.0651 |
| MRR (sufficient view) | 0.9510 ± 0.0394 |
| Joint risk at 80% coverage | 0.2448 ± 0.0539 |
| AURC (joint) | 0.1209 ± 0.0459 |
| Sufficiency AUROC | 0.9974 ± 0.0052 |

The fold-level variation is non-negligible, particularly in the fourth fold, which indicates that source cross-validation performance should not be interpreted as a single deterministic estimate.

### 5.2 Internal held-out evaluation

On the locked Online Boutique and Sock Shop held-out cases, EASRCA improves over BARO on ranking and selective-risk metrics:

| Method | Top-1 | MRR | Joint Risk @ 80% | AURC | Fixed-τ Coverage | Fixed-τ Joint Risk | Sufficiency AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| BARO | 0.5667 | 0.7547 | 0.5694 | 0.5130 | 0.9556 | 0.6163 | 0.7903 |
| EASRCA | 0.8667 ± 0.0471 | 0.9069 ± 0.0246 | 0.2778 ± 0.0393 | 0.1158 ± 0.0162 | 0.8259 ± 0.0554 | 0.2977 ± 0.0569 | 0.9946 ± 0.0076 |

The case-level original-view check gives Top-1 accuracy of 0.8667 on 30 cases. These results support the claim that the proposed evidence-aware design is useful on the source-system distribution.

### 5.3 External OOD evaluation

On Train Ticket, performance decreases relative to the internal held-out evaluation:

| Method | Top-1 | MRR | Joint Risk @ 80% | AURC | Fixed-τ Coverage | Fixed-τ Joint Risk | Sufficiency AUROC |
|---|---:|---:|---:|---:|---:|---:|---:|
| BARO | 0.2167 | 0.4696 | 0.8611 | 0.8218 | 0.5037 | 0.8456 | 0.7492 |
| EASRCA | 0.4648 ± 0.0703 | 0.6099 ± 0.0493 | 0.6204 ± 0.0684 | 0.5661 ± 0.1674 | 0.6938 ± 0.0463 | 0.5698 ± 0.0942 | 0.9951 ± 0.0064 |

EASRCA remains better than BARO on every reported OOD metric, but the absolute performance is substantially lower than on the internal held-out systems. The case-level original-view Top-1 accuracy is 0.4852 on 90 cases. This result demonstrates partial transfer rather than solved zero-shot RCA.

### 5.4 Training behavior and overfitting analysis

The reduced-capacity QLoRA configuration and early stopping limit the use of late training epochs, but they do not eliminate the train–development gap. Across the three run seeds, the selected best epochs were 4, 2, and 3. In the first seed, training Top-1 reached 1.0000 while development Top-1 decreased to 0.8750 after the selected epoch. Accordingly, the reported test results use the validation-selected model rather than the final training epoch.

This behavior is important for interpretation. The internal results are not presented as evidence that overfitting has disappeared. Instead, the protocol reduces its impact through capacity control, locked validation, and early stopping. The external OOD gap is consistent with both residual overfitting and system/domain shift; the current experiment cannot identify their contributions separately.

## 6. Discussion

The results support three conclusions. First, representing service dependencies and heterogeneous telemetry as a typed graph is compatible with LLM-based evidence integration. Second, the sufficiency head is highly discriminative on the current benchmark, as reflected by sufficiency AUROC values near 0.995 on both internal and external tests. Third, selective RCA must be evaluated on an unseen system: source cross-validation alone would overstate the practical reliability of the method.

The external result also changes the appropriate claim of the paper. EASRCA should be described as a leakage-safe, evidence-aware RCA framework with improved internal performance and partial OOD transfer, not as a system that fully resolves cross-system generalization. This more conservative claim is better aligned with the measured results and makes the remaining research problem explicit.

## 7. Limitations and Threats to Validity

1. **Silver sufficiency labels.** The reported experiment uses deterministic silver-rule labels rather than a complete human-adjudicated annotation set. The sufficiency AUROC therefore measures agreement with the operational rule, not necessarily with expert judgment.
2. **External generalization gap.** OOD Top-1 accuracy falls to 0.4648 ± 0.0703. The method is better than BARO but is not yet robust across systems.
3. **Small locked internal test.** The internal held-out split contains 30 cases, so uncertainty estimates are important and should be supplemented with group-clustered bootstrap intervals in the final version.
4. **Incomplete ablation evidence.** The current summary reports the main experiment. Graph-only, LLM-only, no-paired-loss, and random-pruning ablations must be executed and included before making causal claims about individual components.
5. **Benchmark scope.** The evaluation covers three microservice systems and one external OOD system. Broader fault types and additional production-like environments are needed to assess wider applicability.

## 8. Conclusion and Future Work

This paper introduced EASRCA, an evidence-aware selective RCA framework that combines a heterogeneous R-GCN with a QLoRA-adapted Qwen2.5-7B-Instruct model. Under a locked leakage-safe protocol, EASRCA achieved 0.9125 out-of-fold Top-1 accuracy, 0.8667 internal held-out Top-1 accuracy, and 0.4648 external OOD Top-1 accuracy. It substantially outperformed the BARO baseline on both internal and external evaluations, while the external degradation demonstrated that cross-system transfer remains an open problem.

Future work should prioritize complete human-adjudicated sufficiency labels, group-clustered confidence intervals, component ablations, calibration stress tests, and adaptation methods that improve transfer without using target-system labels. A larger multi-system evaluation is also necessary before claiming broad production readiness.

## References

The following entries are placeholders and must be replaced with verified bibliographic records before submission:

- [R1] Representative microservice root cause analysis method and benchmark.
- [R2] Distributed-trace-based root cause analysis study.
- [R3] Log- and metric-based microservice RCA study.
- [R4] RCAEval or the exact benchmark source used in this study.
- [R5] Relational graph convolutional networks.
- [R6] QLoRA: efficient finetuning of quantized large language models.
- [R7] Selective prediction, risk–coverage, and AURC foundations.
