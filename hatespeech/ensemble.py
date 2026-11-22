"""Ensemble por média de probabilidades de várias execuções do modelo proposto.

Cada execução de `hatespeech.train` salva as probabilidades de validação e de
teste do seu melhor checkpoint. O ensemble faz a média aritmética dessas
probabilidades, calibra os limiares na validação (nunca no teste) e avalia com
o mesmo protocolo dos modelos individuais, gerando relatórios com prefixo
`ensemble_<tag>`. Combinar sementes reduz a variância de treinamento sem custo
extra de GPU e é o tratamento clássico para a instabilidade das classes raras.

Uso:
    python -m hatespeech.ensemble --tag bin \
        --runs bertimbau_multi-label bertimbau_seed7 bertimbau_seed2024
    python -m hatespeech.ensemble --tag soft \
        --runs ablacao_soft ablacao_soft_seed7 ablacao_soft_seed2024
"""

import argparse
import json
import logging

import numpy as np

from hatespeech.config import LABELS, REPORT_DIR, setup_logging, slugify
from hatespeech.data import load_splits, split_hash
from hatespeech.evaluate import full_evaluation, tune_thresholds

log = logging.getLogger(__name__)


def load_run_probabilities(run_name: str, test_hash: str) -> tuple[np.ndarray, np.ndarray]:
    """Probabilidades de validação e teste de uma execução, conferindo a partição."""
    slug = slugify(run_name)
    val_file = REPORT_DIR / f"val_probs_{slug}.npy"
    test_file = REPORT_DIR / f"test_probs_{slug}.npy"
    thresholds_file = REPORT_DIR / f"thresholds_{slug}.json"
    for path in (val_file, test_file, thresholds_file):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} ausente: a execução '{run_name}' precisa ser treinada com "
                "hatespeech.train, que grava as probabilidades de validação e teste."
            )
    meta = json.loads(thresholds_file.read_text(encoding="utf-8"))
    if meta.get("test_hash") != test_hash:
        raise RuntimeError(
            f"'{run_name}' foi avaliada na partição {meta.get('test_hash')}, diferente da "
            f"partição em disco ({test_hash}). Ensemble entre testes distintos não é válido."
        )
    return np.load(val_file), np.load(test_file)


def run(tag: str, runs: list[str]) -> dict:
    splits = load_splits()
    val_df, test_df = splits["val"], splits["test"]
    test_hash = split_hash(test_df)
    y_val = val_df[LABELS].values.astype(int)
    y_test = test_df[LABELS].values.astype(int)

    val_probs, test_probs = [], []
    for run_name in runs:
        val_prob, test_prob = load_run_probabilities(run_name, test_hash)
        val_probs.append(val_prob)
        test_probs.append(test_prob)
        log.info("%s: ok (test_hash=%s)", run_name, test_hash)

    val_mean = np.mean(val_probs, axis=0)
    test_mean = np.mean(test_probs, axis=0)
    thresholds = tune_thresholds(y_val, val_mean)

    name = f"ensemble_{tag}"
    np.save(REPORT_DIR / f"val_probs_{name}.npy", val_mean)
    np.save(REPORT_DIR / f"test_probs_{name}.npy", test_mean)
    (REPORT_DIR / f"thresholds_{name}.json").write_text(
        json.dumps({"thresholds": thresholds.tolist(), "labels": LABELS,
                    "test_hash": test_hash, "runs": runs}, indent=2),
        encoding="utf-8",
    )

    result = full_evaluation(
        y_test, test_mean, thresholds, name=name,
        extra={"test_hash": test_hash, "runs": runs, "n_modelos": len(runs)},
    )
    log.info("\nLimiares calibrados na validação: %s",
             ", ".join(f"{label}={t:.2f}" for label, t in zip(LABELS, thresholds, strict=True)))
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Combina execuções por média de probabilidades.")
    parser.add_argument("--tag", required=True, help="sufixo do ensemble (ex.: bin, soft)")
    parser.add_argument("--runs", nargs="+", required=True, help="nomes das execuções a combinar")
    args = parser.parse_args(argv)
    setup_logging()
    run(args.tag, args.runs)


if __name__ == "__main__":
    main()
