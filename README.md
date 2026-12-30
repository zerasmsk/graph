# Evidence-Aware Selective Root Cause Analysis for Microservices with a Graph–LLM Architecture (`easrca`)

Reference research codebase implementing the doctoral & Q1 journal study:
> **"Evidence-Aware Selective Root Cause Analysis for Microservices with a Graph–LLM Architecture"**
> Zehra Şimşek, Hilal Öztemel, Kazım Yıldız

---

## Key Architectural & Methodological Guarantees

1. **Zero-Leakage Multi-System Protocol (Section 3.2 & 3.5)**
   - **Source Systems** (`Online Boutique` + `Sock Shop` = 180 cases, 60 service–fault groups): Partitioned strictly by `service–fault group` into a **120-case CV pool**, **30-case calibration split**, and **30-case internal held-out test**. Each CV fold is group-disjoint; nested inner train/dev/calibration partitions are used for out-of-fold calibration.
   - **External OOD Test** (`Train Ticket` = 90 cases): Completely isolated; zero target-system labels are ever used for training, hyperparameter selection, or decision threshold calibration.
   - **Strict Input Sanitizer**: Folder names, fault types, and chaos-injection logs (`stress-ng`, `chaos-mesh`, `pumba`, `tc qdisc`, etc.) are scrubbed and verified by runtime leakage assertions.

2. **Raw-First Masking & Heterogeneous Evidence Graph (Section 3.1 & 3.2)**
   - Missing records are **never zero-imputed**; explicit modality availability flags prevent treating absent telemetry as healthy operation.
   - Masks (`trace_tail_sampling`, `metric_channel_drop`, `service_blackout`, `temporal_gap`) are applied **directly to raw telemetry records before** regenerating both the graph and textual summaries.
   - **Nodes**: `service`, `metric` (robust median/IQR reference, magnitude of change, peak deviation, trend, missingness), `log` (Drain parser + inter-period variation Top-$K$ + frozen text embeddings).
   - **6 Directed Relations**: `CALLS` (strictly matched parent–child spans within the same `traceID`), `MEASURED_AT`, `EMITTED_BY`, plus their 3 message-passing inverses (`CALLED_BY`, `HAS_METRIC`, `EMITS_LOG`).

3. **R-GCN + Qwen2.5-7B-Instruct (QLoRA) with System-Agnostic Heads (Section 3.3 & 3.4)**
   - 2-layer, 256-dim Heterogeneous R-GCN encodes relational telemetry; candidate service representations are projected into service-level graph tokens interleaved with concise textual summaries inside `Qwen/Qwen2.5-7B-Instruct` (4-bit NF4 QLoRA).
   - **Contrastive Service Pointer Head** scores arbitrary candidate sets $p(v)$, enabling zero-shot transfer to `Train Ticket`.
   - **Evidence Sufficiency Head** predicts adequacy $q \in (0, 1)$, fused with top-2 margin $\Delta p = p_{(1)} - p_{(2)}$ on the 30-case Source Calibration split.

4. **Paired Evidence Views, Blind Dual-Assessor Pilot & 4-Objective Loss (Section 3.4 & 3.5)**
   - Budget-matched `(orig, preserved, critical_missing)` views + blind web annotation UI computing **Cohen's $\kappa$** and **Gwet's AC1**. The default experiment uses explicitly marked `silver_rule` labels; human labels are opt-in and fail fast if the complete mapping is absent.
   - Optimizes $\mathcal{L}_{\text{RCA}}$ (masked strictly to `sufficient` views), $\mathcal{L}_{\text{suff}}$, $\mathcal{L}_{\text{cons}}$ (KL invariance under harmless record removal), and $\mathcal{L}_{\text{sens}}$ (sufficiency drop under matched critical loss).
   - Reports **Joint Risk @ 80% Coverage**, **AURC**, **Fixed-$\tau^*$ Coverage & Joint Risk**, **Natural vs. Simulated Missingness**, **Group-Clustered Bootstrap 95% CIs**, and **Latency / Token / GPU VRAM profiles**.

---

## Quick Start

```bash
# 1. Activate virtual environment & install dependencies (RTX 5090 / CUDA 12.8+)
source .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cu128 torch
pip install -e ".[dev]"

# 2. Run unit & anti-leakage test suite
pytest

# 3. Option A: Smoke verification on 270-case miniature synthetic RE2 benchmark
python scripts/generate_synthetic_re2.py --output-dir data/synthetic_re2
python scripts/run_experiment.py --config configs/smoke_test.yaml

# 4. Option B: Download real RCAEval RE2 (RE2-OB, RE2-SS, RE2-TT) & run full Qwen2.5-7B-Instruct
python scripts/download_rcaeval.py --output-dir data/rcaeval_re2 --source huggingface
python scripts/launch_annotation_ui.py --data-root data/rcaeval_re2 --build --serve
python scripts/run_experiment.py --config configs/default.yaml
python scripts/run_ablations.py
```

## Human-adjudicated sufficiency labels

For a publishable human-label analysis, annotate the complete set of cases/views used by the selected experiment. The pilot command exports a blind item file and sealed provenance key. The 30-case source pilot is useful for agreement validation:

```bash
python scripts/launch_annotation_ui.py \
  --data-root data/rcaeval_re2 --pilot-size 30 --build --serve
```

For full-protocol human supervision, include all three systems and all 270 cases (810 views):

```bash
python scripts/launch_annotation_ui.py \
  --data-root data/rcaeval_re2 --systems re2-ob re2-ss re2-tt \
  --pilot-size 270 --build --serve
```

After both assessors finish, compute agreement and export `view_id -> label` annotations:

```bash
python scripts/launch_annotation_ui.py \
  --pilot-dir outputs/annotation_pilot \
  --evaluate-agreement --export-adjudicated-labels
```

Then run with strict human supervision:

```bash
python scripts/run_experiment.py --config configs/default.yaml \
  --sufficiency-label-source human_adjudicated \
  --sufficiency-annotations-path outputs/annotation_pilot/adjudicated_sufficiency_annotations.json
```

The exported file is intentionally view-level. A 30-case pilot is not sufficient to label every case in the 270-case full protocol; use the 270-case command before reporting human-adjudicated full-test results.
