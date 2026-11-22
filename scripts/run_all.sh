#!/usr/bin/env bash
# Reprodução completa do experimento: preparação dos dados, baselines,
# fine-tuning, fidelidade das explicações e amostra qualitativa.
#
# Uso: bash scripts/run_all.sh [limiar_de_concordancia]   (padrão: 1)
set -euo pipefail
cd "$(dirname "$0")/.."

THRESHOLD="${1:-1}"
echo "Limiar de concordância entre anotadores: >= ${THRESHOLD}"

echo; echo "[1/6] Tabela descritiva do corpus"
python -m hatespeech.data --report

echo; echo "[2/6] Partição estratificada 80/10/10"
python -m hatespeech.data --agreement-threshold "${THRESHOLD}" --split-seed 42

echo; echo "[3/6] Baselines (TF-IDF + SVM, TF-IDF + LogReg, BiLSTM)"
python -m hatespeech.baselines --model all

echo; echo "[4/6] Fine-tuning do BERTimbau"
python -m hatespeech.train --agreement-threshold "${THRESHOLD}" --epochs 5 --batch-size 32

echo; echo "[5/6] Fidelidade das explicações SHAP"
python -m hatespeech.faithfulness --n 120

echo; echo "[6/6] Amostra qualitativa de explicações"
python -m hatespeech.explain --sample 30

echo; echo "Concluído. Relatórios em artifacts/reports/. Para abrir o protótipo: python app.py"
