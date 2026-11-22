#!/usr/bin/env bash
# Ablações, estudo de estabilidade por semente, ensembles e testes de significância.
#
# Todas as execuções usam a mesma partição (split_seed 42, limiar >= 1); a opção
# --seed varia só a inicialização e o embaralhamento. Cada execução tem um
# run_name próprio e grava seu checkpoint em artifacts/runs/<run_name>/, sem
# tocar em artifacts/model/. A análise de sensibilidade ao limiar de
# concordância, que exige outra partição, roda por último e restaura a
# partição principal ao final.
#
# Uso: bash scripts/ablacao.sh [--sem-limiar2]
# Tempo estimado (RTX 3060, modo determinístico): cerca de 2h20.
set -euo pipefail
cd "$(dirname "$0")/.."

SKIP_THRESHOLD2=0
[[ "${1:-}" == "--sem-limiar2" ]] && SKIP_THRESHOLD2=1

MAIN_RUN=bertimbau_multi-label
BINARY_RUNS=("$MAIN_RUN" bertimbau_seed7 bertimbau_seed2024)
SOFT_RUNS=(ablacao_soft ablacao_soft_seed7 ablacao_soft_seed2024)

echo "== partição principal (split_seed 42, limiar >= 1) =="
python -m hatespeech.data --agreement-threshold 1 --split-seed 42

echo "== 1/8 pos_weight desligado =="
python -m hatespeech.train --run-name ablacao_pw_none --pos-weight-mode none --epochs 5

echo "== 2/8 pos_weight raiz quadrada =="
python -m hatespeech.train --run-name ablacao_pw_sqrt --pos-weight-mode sqrt --epochs 5

echo "== 3/8 binário, semente 7 =="
python -m hatespeech.train --run-name bertimbau_seed7 --seed 7 --epochs 5

echo "== 4/8 binário, semente 2024 =="
python -m hatespeech.train --run-name bertimbau_seed2024 --seed 2024 --epochs 5

echo "== 5/8 rótulos suaves, semente 42 =="
python -m hatespeech.train --run-name ablacao_soft --soft-labels true --epochs 5

echo "== 6/8 rótulos suaves, semente 7 =="
python -m hatespeech.train --run-name ablacao_soft_seed7 --soft-labels true --seed 7 --epochs 5

echo "== 7/8 rótulos suaves, semente 2024 =="
python -m hatespeech.train --run-name ablacao_soft_seed2024 --soft-labels true --seed 2024 --epochs 5

echo "== 8/8 configuração principal (binário, semente 42 -> artifacts/model/) =="
python -m hatespeech.train --run-name "$MAIN_RUN" --epochs 5

echo "== ensembles (média de probabilidades, limiar calibrado na validação) =="
python -m hatespeech.ensemble --tag bin --runs "${BINARY_RUNS[@]}"
python -m hatespeech.ensemble --tag soft --runs "${SOFT_RUNS[@]}"

echo "== significância contra o TF-IDF + SVM =="
for run in "${BINARY_RUNS[@]}" ensemble_bin ensemble_soft; do
  python -m hatespeech.significance --run "$run"
done

if [[ "$SKIP_THRESHOLD2" -eq 0 ]]; then
  echo "== sensibilidade: limiar de concordância >= 2 (outra partição) =="
  python -m hatespeech.data --agreement-threshold 2 --split-seed 42
  python -m hatespeech.train --run-name ablacao_limiar2 --agreement-threshold 2 --epochs 5
  echo "== restaurando a partição principal =="
  python -m hatespeech.data --agreement-threshold 1 --split-seed 42
fi

echo "== consolidação e figuras =="
python -m hatespeech.consolidate
python -m hatespeech.figures
