"""Léxico global aprendido: valores SHAP agregados por palavra e categoria.

As explicações do SHAP são locais, por texto. Somando as contribuições das
mesmas palavras sobre muitos exemplos positivos obtém-se uma visão global do
vocabulário que o modelo associa a cada categoria, útil para a análise
qualitativa e para a inspeção de vieses: palavra neutra ou identitária com
contribuição sistematicamente alta é indício de viés herdado do corpus, não de
ofensa na palavra.

Uso:
    python -m hatespeech.lexicon --per-category 20
"""

import argparse
import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from hatespeech.config import LABELS, LABELS_PT, REPORT_DIR, setup_logging
from hatespeech.data import load_splits
from hatespeech.explain import HateSpeechExplainer

log = logging.getLogger(__name__)

PUNCTUATION = ".,!?;:\"'()[]"
MIN_OCCURRENCES = 2


def clean_word(token: str) -> str:
    return str(token).strip().lower().strip(PUNCTUATION)


def run(per_category: int = 20, top: int = 15, max_evals: int = 300, seed: int = 42,
        save: bool = True) -> pd.DataFrame:
    explainer = HateSpeechExplainer()
    test = load_splits()["test"]

    contributions: dict[str, dict[str, list[float]]] = {
        label: defaultdict(list) for label in LABELS
    }
    total = 0
    for label in LABELS:
        pool = test[test[label] == 1]
        if pool.empty:
            continue
        sample = pool.sample(min(per_category, len(pool)), random_state=seed)
        j = LABELS.index(label)
        for _, row in sample.iterrows():
            explanation = explainer.explain(row["text"], max_evals=max_evals)
            column = explanation["values"][:, j]
            for token, value in zip(explanation["tokens"], column, strict=True):
                word = clean_word(token)
                if len(word) >= 2:
                    contributions[label][word].append(float(value))
            total += 1
        log.info("%s: %d textos explicados", LABELS_PT[label], len(sample))

    rows = []
    for label in LABELS:
        stats = [(word, np.mean(values), len(values))
                 for word, values in contributions[label].items()
                 if len(values) >= MIN_OCCURRENCES]
        stats.sort(key=lambda item: -item[1])
        for rank, (word, mean, count) in enumerate(stats[:top], start=1):
            rows.append({"categoria": LABELS_PT[label], "posicao": rank, "palavra": word,
                         "contribuicao_media": round(mean, 4), "ocorrencias": count})
    table = pd.DataFrame(rows)

    if save:
        out = REPORT_DIR / "lexico_global_shap.csv"
        table.to_csv(out, index=False)
        log.info("\n%d explicações agregadas; top %d palavras por categoria salvas em %s",
                 total, top, out)
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Agrega valores SHAP por palavra e categoria.")
    parser.add_argument("--per-category", type=int, default=20,
                        help="textos positivos explicados por categoria")
    parser.add_argument("--top", type=int, default=15, help="palavras listadas por categoria")
    parser.add_argument("--max-evals", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    setup_logging()
    run(args.per_category, args.top, args.max_evals, args.seed)


if __name__ == "__main__":
    main()
