"""Fidelidade das explicações por remoção e re-predição.

Segue o protocolo de Carvalho, Gonçalo Oliveira e Silva (2026), medido por
comprehensiveness e sufficiency (DeYoung et al., 2020) e pela área sob a curva
de perturbação (AOPC). Se os tokens apontados pelo SHAP sustentam a decisão,
removê-los deve derrubar a probabilidade mais do que remover tokens ao acaso.
É essa comparação com o baseline aleatório que separa uma explicação fiel de
uma apenas plausível, distinção que Salles, Vargas e Benevenuto (2025) apontam
como não garantida em métodos pós-hoc.

comprehensiveness   p(original) - p(texto sem os k% tokens mais importantes)
sufficiency         p(original) - p(texto só com esses tokens)
AOPC                média da comprehensiveness sobre os valores de k

Uso:
    python -m hatespeech.faithfulness --n 120
"""

import argparse
import logging

import numpy as np
import pandas as pd

from hatespeech.config import LABELS, LABELS_PT, REPORT_DIR, setup_logging
from hatespeech.data import load_splits
from hatespeech.explain import HateSpeechExplainer

log = logging.getLogger(__name__)

DEFAULT_FRACTIONS = (0.05, 0.10, 0.20, 0.50)
METRICS = ["comprehensiveness", "sufficiency", "comprehensiveness_aleatorio"]


def _keep_tokens(tokens, keep: set[int]) -> str:
    return "".join(token for i, token in enumerate(tokens) if i in keep).strip()


def _top_indices(values: np.ndarray, fraction: float) -> set[int]:
    k = max(1, int(round(fraction * len(values))))
    return set(np.argsort(-values)[:k].tolist())


def evaluate_example(explainer: HateSpeechExplainer, text: str, label: str,
                     fractions=DEFAULT_FRACTIONS, rng: np.random.Generator | None = None,
                     max_evals: int = 300) -> list[dict]:
    """Fidelidade da explicação de um texto para uma categoria, em cada fração k."""
    rng = rng or np.random.default_rng(42)
    j = LABELS.index(label)

    explanation = explainer.explain(text, max_evals=max_evals)
    tokens, values = explanation["tokens"], explanation["values"][:, j]
    if len(tokens) < 3:
        return []

    p_original = float(explainer.predict_proba(text)[0, j])
    everything = set(range(len(tokens)))
    rows = []
    for fraction in fractions:
        top = _top_indices(values, fraction)
        random_pick = set(rng.choice(len(tokens), size=len(top), replace=False).tolist())
        variants = [
            _keep_tokens(tokens, everything - top),          # sem os tokens do SHAP
            _keep_tokens(tokens, top),                       # só os tokens do SHAP
            _keep_tokens(tokens, everything - random_pick),  # sem tokens aleatórios
        ]
        probs = explainer.predict_proba([v or "[UNK]" for v in variants])[:, j]
        rows.append({
            "categoria": LABELS_PT[label],
            "k": fraction,
            "n_tokens": len(tokens),
            "p_original": p_original,
            "comprehensiveness": p_original - float(probs[0]),
            "sufficiency": p_original - float(probs[1]),
            "comprehensiveness_aleatorio": p_original - float(probs[2]),
            "texto": text,
        })
    return rows


def sample_pairs(test: pd.DataFrame, n: int, seed: int) -> list[tuple[str, str]]:
    """Até n/6 exemplos positivos por categoria, para que as classes raras apareçam."""
    per_label = max(1, n // len(LABELS))
    pairs = []
    for label in LABELS:
        pool = test[test[label] == 1]
        if pool.empty:
            log.info("%s: sem positivos no teste, ignorada", LABELS_PT[label])
            continue
        chosen = pool.sample(min(per_label, len(pool)), random_state=seed)
        pairs.extend((row["text"], label) for _, row in chosen.iterrows())
    return pairs


def summarize(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    by_category_k = results.groupby(["categoria", "k"])[METRICS].mean().round(4).reset_index()
    by_k = results.groupby("k")[METRICS].mean().round(4)
    by_category = results.groupby("categoria")
    aopc = pd.DataFrame({
        "AOPC_SHAP": by_category["comprehensiveness"].mean().round(4),
        "AOPC_aleatorio": by_category["comprehensiveness_aleatorio"].mean().round(4),
    })
    aopc["ganho"] = (aopc["AOPC_SHAP"] - aopc["AOPC_aleatorio"]).round(4)
    return by_category_k, by_k, aopc


def run(n: int = 100, max_evals: int = 300, seed: int = 42, save: bool = True) -> pd.DataFrame:
    explainer = HateSpeechExplainer()
    pairs = sample_pairs(load_splits()["test"], n, seed)
    rng = np.random.default_rng(seed)

    log.info("Avaliando %d pares (texto, categoria)", len(pairs))
    rows = []
    for i, (text, label) in enumerate(pairs, start=1):
        try:
            rows.extend(evaluate_example(explainer, text, label, rng=rng, max_evals=max_evals))
        except Exception as error:  # noqa: BLE001 - um exemplo com problema não deve derrubar a rodada
            log.warning("Falha no exemplo %d: %s", i, error)
        if i % 10 == 0:
            log.info("  %d/%d", i, len(pairs))

    results = pd.DataFrame(rows)
    if results.empty:
        log.info("Nenhum resultado gerado")
        return results

    by_category_k, by_k, aopc = summarize(results)
    log.info("\n=== Fidelidade por categoria e fração de tokens removidos ===\n%s",
             by_category_k.to_string(index=False))
    log.info("\n=== Média global por k ===\n%s", by_k.to_string())
    log.info("\n=== AOPC (média sobre k): SHAP vs remoção aleatória ===\n%s", aopc.to_string())

    unfaithful = aopc.index[aopc["ganho"] <= 0].tolist()
    if unfaithful:
        log.info(
            "\nAviso: em %s a remoção guiada pelo SHAP não degradou a predição mais do que "
            "a remoção aleatória, o que indica explicação pouco fiel.", ", ".join(unfaithful),
        )

    if save:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        results.to_csv(REPORT_DIR / "fidelidade_bruto.csv", index=False)
        by_category_k.to_csv(REPORT_DIR / "fidelidade_resumo.csv", index=False)
        aopc.to_csv(REPORT_DIR / "fidelidade_aopc.csv")
        log.info("\nResultados salvos em %s", REPORT_DIR)
    return results


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Mede a fidelidade das explicações SHAP.")
    parser.add_argument("--n", type=int, default=100, help="total de pares (texto, categoria)")
    parser.add_argument("--max-evals", type=int, default=300, help="orçamento do SHAP por texto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    setup_logging()
    run(n=args.n, max_evals=args.max_evals, seed=args.seed)


if __name__ == "__main__":
    main()
