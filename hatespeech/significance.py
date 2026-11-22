"""Teste de significância entre o modelo proposto e um baseline TF-IDF.

Bootstrap pareado sobre o conjunto de teste: as mesmas instâncias reamostradas
avaliam os dois modelos, e a distribuição da diferença de F1-macro fornece o
intervalo de confiança e o valor-p unilateral (proporção de reamostragens em
que o baseline não perde). Reamostrar separadamente ignoraria a correlação
entre os erros dos dois modelos nas mesmas instâncias.

As probabilidades do baseline vêm do cache gravado por `hatespeech.baselines`;
se não existirem, o baseline é reajustado com os mesmos hiperparâmetros.

Uso:
    python -m hatespeech.significance                    # principal vs TF-IDF + SVM
    python -m hatespeech.significance --run ensemble_bin
    python -m hatespeech.significance --clf logreg
"""

import argparse
import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from hatespeech.baselines import TFIDF_NAMES, fit_tfidf
from hatespeech.config import LABELS, LABELS_PT, MAIN_RUN_NAME, REPORT_DIR, setup_logging, slugify
from hatespeech.data import load_splits, split_hash
from hatespeech.evaluate import tune_thresholds

log = logging.getLogger(__name__)


def baseline_probabilities(kind: str, splits: dict) -> tuple[np.ndarray, np.ndarray]:
    val_file = REPORT_DIR / f"val_probs_tfidf_{kind}.npy"
    test_file = REPORT_DIR / f"test_probs_tfidf_{kind}.npy"
    if val_file.exists() and test_file.exists():
        log.info("Probabilidades do baseline lidas do cache (%s)", test_file.name)
        return np.load(val_file), np.load(test_file)

    val_prob, test_prob = fit_tfidf(kind, splits["train"], splits["val"], splits["test"])
    np.save(val_file, val_prob)
    np.save(test_file, test_prob)
    return val_prob, test_prob


def load_run_predictions(run_name: str, test_df: pd.DataFrame) -> np.ndarray:
    """Predições binárias de uma execução, com os limiares que ela calibrou."""
    slug = slugify(run_name)
    probs_file = REPORT_DIR / f"test_probs_{slug}.npy"
    thresholds_file = REPORT_DIR / f"thresholds_{slug}.json"
    for path in (probs_file, thresholds_file):
        if not path.exists():
            raise FileNotFoundError(
                f"{path} não encontrado; rode hatespeech.train ou "
                f"'python -m hatespeech.evaluate --run {run_name}'"
            )
    meta = json.loads(thresholds_file.read_text(encoding="utf-8"))
    current_hash = split_hash(test_df)
    if meta.get("test_hash", current_hash) != current_hash:
        raise RuntimeError(
            f"A execução '{run_name}' foi avaliada na partição {meta['test_hash']}, "
            f"mas a partição em disco é {current_hash}. Regere a partição correta."
        )
    log.info("Limiares lidos de %s", thresholds_file)
    return (np.load(probs_file) >= np.array(meta["thresholds"])).astype(int)


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return f1_score(y_true, y_pred, average="macro", zero_division=0)


def run(clf: str = "svm", run_name: str = MAIN_RUN_NAME, n_boot: int = 2000,
        seed: int = 42) -> dict:
    splits = load_splits()
    val_df, test_df = splits["val"], splits["test"]
    y_true = test_df[LABELS].values.astype(int)

    model_pred = load_run_predictions(run_name, test_df)
    val_prob, base_prob = baseline_probabilities(clf, splits)
    base_thresholds = tune_thresholds(val_df[LABELS].values.astype(int), val_prob)
    base_pred = (base_prob >= base_thresholds).astype(int)

    observed_model = macro_f1(y_true, model_pred)
    observed_base = macro_f1(y_true, base_pred)
    observed_diff = observed_model - observed_base

    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[b] = macro_f1(y_true[idx], model_pred[idx]) - macro_f1(y_true[idx], base_pred[idx])
    low, high = np.percentile(diffs, [2.5, 97.5])
    p_value = float((diffs <= 0).mean())

    baseline_name = TFIDF_NAMES[clf]
    log.info("\n=== Bootstrap pareado (F1-macro no teste) ===")
    log.info("  BERTimbau: %.4f   %s: %.4f", observed_model, baseline_name, observed_base)
    log.info("  diferença observada: %+.4f", observed_diff)
    log.info("  IC 95%% da diferença: [%+.4f; %+.4f]  (%d reamostragens)", low, high, n_boot)
    log.info("  valor-p unilateral (H0: diferença <= 0): %.4f", p_value)
    if low > 0:
        log.info("  o IC exclui zero: a superioridade é estatisticamente significativa")
    else:
        log.info("  o IC inclui zero: a diferença agregada não é conclusiva neste teste")

    # Diferença por categoria, informativa e sem correção para múltiplas comparações.
    rows = []
    for j, label in enumerate(LABELS):
        d = np.empty(n_boot)
        for b in range(n_boot):
            idx = rng.integers(0, n, n)
            d[b] = (f1_score(y_true[idx, j], model_pred[idx, j], zero_division=0)
                    - f1_score(y_true[idx, j], base_pred[idx, j], zero_division=0))
        rows.append({
            "categoria": LABELS_PT[label],
            "f1_bertimbau": round(f1_score(y_true[:, j], model_pred[:, j], zero_division=0), 4),
            f"f1_{clf}": round(f1_score(y_true[:, j], base_pred[:, j], zero_division=0), 4),
            "dif": round(float(np.mean(d)), 4),
            "ic95_inf": round(float(np.percentile(d, 2.5)), 4),
            "ic95_sup": round(float(np.percentile(d, 97.5)), 4),
        })
    table = pd.DataFrame(rows)
    log.info("\n=== Diferença de F1 por categoria (BERTimbau - baseline) ===\n%s",
             table.to_string(index=False))

    # A execução principal mantém o nome de arquivo curto; as demais ganham sufixo.
    suffix = "" if run_name == MAIN_RUN_NAME else f"_{run_name}"
    summary = {
        "run": run_name,
        "f1_macro_bertimbau": observed_model,
        "f1_macro_baseline": observed_base,
        "diferenca": observed_diff,
        "ic95": [float(low), float(high)],
        "p_unilateral": p_value,
        "n_boot": n_boot,
        "baseline": baseline_name,
    }
    out = REPORT_DIR / f"significancia_vs_{clf}{suffix}.csv"
    table.to_csv(out, index=False)
    (REPORT_DIR / f"significancia_vs_{clf}{suffix}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    log.info("\nResultados salvos em %s", out)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Bootstrap pareado contra um baseline TF-IDF.")
    parser.add_argument("--clf", choices=list(TFIDF_NAMES), default="svm")
    parser.add_argument("--run", default=MAIN_RUN_NAME, help="execução do modelo proposto")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    setup_logging()
    run(args.clf, args.run, args.n_boot, args.seed)


if __name__ == "__main__":
    main()
