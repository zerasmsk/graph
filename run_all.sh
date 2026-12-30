#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

mkdir -p outputs
LOG_FILE="outputs/full_pipeline_$(date +%Y%m%d_%H%M%S).log"

{
  echo "=================================================================="
  echo "[1/6] Ortam ve RTX 5090 (CUDA 12.8+) Paket Kurulumu Kontrolü..."
  echo "=================================================================="
  if [ ! -d ".venv" ]; then
    python3 -m venv .venv --system-site-packages
  fi
  source .venv/bin/activate

  if python -c "import torch, easrca, pytest, peft, bitsandbytes, transformers, pandas, drain3" >/dev/null 2>&1; then
    echo "[Skip] Tüm paketler .venv içinde zaten kurulu."
  else
    python -m pip install --upgrade pip
    python -m pip install --extra-index-url https://download.pytorch.org/whl/cu128 torch
    python -m pip install -e ".[dev]"
  fi

  python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

  echo "=================================================================="
  echo "[2/6] Birim Testleri ve Sızıntı (Anti-Leakage) Kontrolleri..."
  echo "=================================================================="
  pytest -v

  echo "=================================================================="
  echo "[3/6] 270 Vakalık Sentetik RE2 Üretimi ve Hızlı Smoke Doğrulaması..."
  echo "=================================================================="
  if [ -f "outputs/smoke_verification/summary_report.json" ]; then
    echo "[Skip] Sentetik smoke doğrulaması zaten tamamlanmış (outputs/smoke_verification/summary_report.json)."
  else
    python scripts/generate_synthetic_re2.py --output-dir data/synthetic_re2
    python scripts/run_experiment.py --config configs/smoke_test.yaml
  fi

  echo "=================================================================="
  echo "[4/6] Gerçek RCAEval RE2 Veri Seti İndirme ve Doğrulama (OB, SS, TT)..."
  echo "=================================================================="
  python scripts/download_rcaeval.py --output-dir data/rcaeval_re2 --source auto

  echo "=================================================================="
  echo "[5/6] 30 Vakalık Kör (Blind) Çift Hakemli Pilot Paketi Üretimi..."
  echo "=================================================================="
  python scripts/launch_annotation_ui.py --data-root data/rcaeval_re2 --pilot-dir outputs/annotation_pilot --build

  echo "=================================================================="
  echo "[6/6] Tam Q1 Deney Paketi (Ana Model + 4 Ablasyon + BARO + 3 Seed)..."
  echo "=================================================================="
  python scripts/run_ablations.py --output-file outputs/ablation_comparison.md

  echo "=================================================================="
  echo "TÜM AŞAMALAR BAŞARIYLA TAMAMLANDI!"
  echo "- Konsolide Q1 Ablasyon Tablosu : outputs/ablation_comparison.md"
  echo "- Ana Model Detaylı Raporu      : outputs/easrca_qwen25_7b_re2/summary_report.json"
  echo "- Kör Hakem Pilot Paketi        : outputs/annotation_pilot/blind_items_for_assessors.json"
  echo "- Tam Çalışma Logu              : $LOG_FILE"
  echo "=================================================================="
} 2>&1 | tee "$LOG_FILE"
