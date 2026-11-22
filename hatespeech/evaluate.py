"""Métricas por categoria e agregadas, calibração de limiar e intervalos de confiança.

Os intervalos por bootstrap são indispensáveis neste corpus: categorias como
racismo têm poucas dezenas de positivos no teste, e um F1 pontual sem
intervalo não distingue ganho real de ruído.

Uso:
    python -m hatespeech.evaluate --run bertimbau_multi-label
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from hatespeech.config import (
    LABELS,
    LABELS_PT,
    MAIN_RUN_NAME,
    MODEL_DIR,
    REPORT_DIR,
    RUNS_DIR,
    Config,
    setup_logging,
    slugify,
)

log = logging.getLogger(__name__)

THRESHOLD_GRID = np.arange(0.05, 0.96, 0.01)
MIN_RELIABLE_SUPPORT = 30


def _roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUC-ROC, ou NaN quando só há uma classe (caso em que a métrica é indefinida)."""
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def _pr_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(average_precision_score(y_true, y_score))


def _default_thresholds(thresholds: np.ndarray | None) -> np.ndarray:
    return np.full(len(LABELS), 0.5) if thresholds is None else thresholds


def tune_thresholds(
    y_true: np.ndarray, y_prob: np.ndarray, grid: np.ndarray = THRESHOLD_GRID
) -> np.ndarray:
    """Escolhe, por rótulo, o limiar da grade que maximiza o F1 na validação.

    Sob desbalanceamento severo o limiar padrão de 0,5 é quase sempre
    subótimo: a rede aprende a produzir probabilidades baixas para as classes
    raras e nenhuma predição positiva passa de 0,5. Rótulos sem positivos
    ficam em 0,5.
    """
    thresholds = np.full(len(LABELS), 0.5, dtype=np.float32)
    for j in range(y_true.shape[1]):
        if y_true[:, j].sum() == 0:
            continue
        scores = [
            f1_score(y_true[:, j], (y_prob[:, j] >= t).astype(int), zero_division=0)
            for t in grid
        ]
        thresholds[j] = float(grid[int(np.argmax(scores))])
    return thresholds


def per_class_report(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray | None = None
) -> pd.DataFrame:
    th = _default_thresholds(thresholds)
    y_pred = (y_prob >= th).astype(int)

    rows = []
    for j, label in enumerate(LABELS):
        true, pred, prob = y_true[:, j], y_pred[:, j], y_prob[:, j]
        rows.append({
            "categoria": LABELS_PT[label],
            "limiar": round(float(th[j]), 3),
            "suporte": int(true.sum()),
            "precisao": round(float(precision_score(true, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(true, pred, zero_division=0)), 4),
            "f1": round(float(f1_score(true, pred, zero_division=0)), 4),
            "roc_auc": round(_roc_auc(true, prob), 4),
            "pr_auc": round(_pr_auc(true, prob), 4),
        })
    return pd.DataFrame(rows)


def aggregate_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray | None = None
) -> dict:
    th = _default_thresholds(thresholds)
    y_pred = (y_prob >= th).astype(int)
    # As médias de AUC ignoram rótulos sem positivos, para os quais a área é indefinida.
    valid = [j for j in range(y_true.shape[1]) if y_true[:, j].sum() > 0]

    def mean_over_valid(metric) -> float:
        if not valid:
            return float("nan")
        return float(np.mean([metric(y_true[:, j], y_prob[:, j]) for j in valid]))

    return {
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc_macro": mean_over_valid(_roc_auc),
        "pr_auc_macro": mean_over_valid(_pr_auc),
        "subset_accuracy": float((y_pred == y_true).all(axis=1).mean()),
        "hamming_loss": float((y_pred != y_true).mean()),
    }


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Intervalo de confiança percentil para o F1 de cada categoria."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    y_pred = (y_prob >= thresholds).astype(int)

    rows = []
    for j, label in enumerate(LABELS):
        samples = []
        for _ in range(n_boot):
            idx = rng.integers(0, n, n)
            if y_true[idx, j].sum() == 0:
                continue
            samples.append(f1_score(y_true[idx, j], y_pred[idx, j], zero_division=0))
        if samples:
            low, high = np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)])
        else:
            low = high = float("nan")
        rows.append({
            "categoria": LABELS_PT[label],
            "suporte_teste": int(y_true[:, j].sum()),
            "f1": round(float(f1_score(y_true[:, j], y_pred[:, j], zero_division=0)), 4),
            "ic95_inf": round(float(low), 4),
            "ic95_sup": round(float(high), 4),
            "largura_ic": round(float(high - low), 4),
        })
    return pd.DataFrame(rows)


def full_evaluation(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray,
    name: str = "modelo",
    save: bool = True,
    n_boot: int = 1000,
    extra: dict | None = None,
) -> dict:
    """Relatório completo de um modelo no teste, gravado com o prefixo `slugify(name)`.

    `extra` carrega metadados (semente, hash da partição, melhor época) que vão
    para o JSON de métricas agregadas.
    """
    per_class = per_class_report(y_true, y_prob, thresholds)
    aggregate = aggregate_metrics(y_true, y_prob, thresholds)
    ci = bootstrap_ci(y_true, y_prob, thresholds, n_boot=n_boot)

    log.info("\n=== %s: desempenho por categoria ===\n%s", name, per_class.to_string(index=False))
    log.info("\n=== %s: métricas agregadas ===", name)
    for key, value in aggregate.items():
        log.info("  %-18s %.4f", key, value)
    log.info("\n=== %s: intervalos de confiança (bootstrap 95%%) ===\n%s",
             name, ci.to_string(index=False))

    fragile = ci[ci["suporte_teste"] < MIN_RELIABLE_SUPPORT]
    if len(fragile):
        log.info(
            "\nAviso: %s têm menos de %d positivos no teste; o F1 pontual dessas "
            "categorias tem variância alta e deve ser lido junto com o intervalo.",
            ", ".join(fragile["categoria"]), MIN_RELIABLE_SUPPORT,
        )

    if save:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        slug = slugify(name)
        per_class.to_csv(REPORT_DIR / f"{slug}_por_categoria.csv", index=False)
        ci.to_csv(REPORT_DIR / f"{slug}_ic_bootstrap.csv", index=False)
        (REPORT_DIR / f"{slug}_agregado.json").write_text(
            json.dumps(aggregate | (extra or {}), indent=2), encoding="utf-8"
        )
        log.info("\nRelatórios salvos em %s", REPORT_DIR)

    return {
        "per_class": per_class,
        "aggregate": aggregate,
        "ci": ci,
        "thresholds": thresholds.tolist(),
    }


def checkpoint_dir(run_name: str) -> Path:
    """Localiza o checkpoint de uma execução, seja o principal ou um de artifacts/runs/."""
    candidates = [RUNS_DIR / slugify(run_name), MODEL_DIR]
    if run_name == MAIN_RUN_NAME:
        candidates.reverse()
    for directory in candidates:
        config_file = directory / "config.json"
        if config_file.exists():
            saved = json.loads(config_file.read_text(encoding="utf-8"))
            if saved.get("run_name") == run_name:
                return directory
    raise FileNotFoundError(f"Nenhum checkpoint encontrado para a execução {run_name!r}")


def evaluate_run(run_name: str) -> dict:
    """Reavalia o melhor checkpoint de uma execução no teste e regrava seus relatórios.

    Produz os mesmos arquivos que o fim do treinamento: probabilidades do teste,
    limiares e os três relatórios, com os metadados lidos do checkpoint e do
    histórico de treinamento.
    """
    # Importados aqui para que o resto do módulo (métricas puras) não dependa do PyTorch.
    from transformers import AutoTokenizer

    from hatespeech.data import load_splits, split_hash
    from hatespeech.model import BertimbauMultiLabel, get_device, make_loader, predict_probs

    directory = checkpoint_dir(run_name)
    saved = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    cfg = Config.from_dict(saved)
    slug = cfg.slug

    test_df = load_splits()["test"]
    test_hash = split_hash(test_df)
    if saved.get("test_hash") not in (None, test_hash):
        raise RuntimeError(
            f"O checkpoint foi treinado com a partição {saved['test_hash']}, mas a "
            f"partição em disco é {test_hash}. Regere a partição correta antes de avaliar."
        )

    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(directory)
    model = BertimbauMultiLabel.load(directory, cfg, map_location=device).to(device)
    probs, y_true = predict_probs(model, make_loader(test_df, tokenizer, cfg), device)
    thresholds = np.array(
        json.loads((directory / "thresholds.json").read_text(encoding="utf-8"))["thresholds"]
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(REPORT_DIR / f"test_probs_{slug}.npy", probs)
    np.save(REPORT_DIR / "test_true.npy", y_true)
    (REPORT_DIR / f"thresholds_{slug}.json").write_text(
        json.dumps({"thresholds": thresholds.tolist(), "labels": LABELS, "test_hash": test_hash},
                   indent=2),
        encoding="utf-8",
    )

    extra = {
        "test_hash": test_hash,
        "seed": cfg.seed,
        "split_seed": cfg.split_seed,
        "best_epoch": saved.get("best_epoch"),
    }
    history_file = REPORT_DIR / f"historico_{slug}.csv"
    if history_file.exists() and extra["best_epoch"] is not None:
        best = pd.read_csv(history_file).set_index("epoca").loc[extra["best_epoch"]]
        extra["f1_macro_val"] = round(float(best["f1_macro_val_calibrado"]), 4)
        extra["pr_auc_macro_val"] = float(best["pr_auc_macro_val"])

    return full_evaluation(y_true, probs, thresholds, name=run_name, extra=extra)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Reavalia um checkpoint no conjunto de teste.")
    parser.add_argument("--run", default=MAIN_RUN_NAME, help="nome da execução (run_name)")
    args = parser.parse_args(argv)
    setup_logging()
    evaluate_run(args.run)


if __name__ == "__main__":
    main()
