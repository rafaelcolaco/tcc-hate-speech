"""Explicações por token via SHAP para o modelo treinado.

Os valores de Shapley são calculados sobre o log-odds de cada categoria, não
sobre a probabilidade: a aditividade garantida por Lundberg e Lee (2017) vale
no espaço linear da saída do modelo, e a saturação da sigmoide comprimiria as
contribuições das evidências mais fortes.

Uso:
    python -m hatespeech.explain --text "texto a explicar"
    python -m hatespeech.explain --sample 20      # amostra positiva do teste
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
from transformers import AutoTokenizer

from hatespeech.config import (
    LABELS,
    LABELS_PT,
    MODEL_DIR,
    REPORT_DIR,
    Config,
    label_index,
    setup_logging,
)
from hatespeech.data import normalize_text
from hatespeech.model import BertimbauMultiLabel

log = logging.getLogger(__name__)

EPS = 1e-6


def merge_subwords(tokens, values) -> tuple[list[str], np.ndarray]:
    """Agrega subpalavras (WordPiece) em palavras, somando as contribuições.

    Os segmentos do masker de texto do SHAP carregam o espaço ao fim da
    palavra, então a fronteira de palavra é o token terminado em espaço ou
    quebra de linha.
    """
    groups, current = [], []
    for i, token in enumerate(tokens):
        current.append(i)
        if str(token).endswith((" ", "\n")):
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    values = np.asarray(values)
    words = ["".join(str(tokens[i]) for i in group) for group in groups]
    merged = np.stack([values[group].sum(axis=0) for group in groups])
    return words, merged


def normalize_for_display(scores) -> list[float]:
    """Reescala contribuições para [-1, 1] preservando o sinal."""
    arr = np.asarray(scores, dtype=float)
    peak = np.abs(arr).max()
    return (arr / peak).tolist() if peak > 0 else arr.tolist()


class HateSpeechExplainer:
    """Modelo treinado com predição e explicação SHAP num só objeto."""

    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None):
        model_dir = Path(model_dir)
        self.cfg = Config.from_dict(
            json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        )
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = BertimbauMultiLabel.load(
            model_dir, self.cfg, map_location=self.device
        ).to(self.device)

        thresholds_file = model_dir / "thresholds.json"
        if thresholds_file.exists():
            self.thresholds = np.array(
                json.loads(thresholds_file.read_text(encoding="utf-8"))["thresholds"]
            )
        else:
            self.thresholds = np.full(len(LABELS), 0.5)

        self._explainer = None

    @torch.no_grad()
    def predict_proba(self, texts) -> np.ndarray:
        if isinstance(texts, str):
            texts = [texts]
        texts = [normalize_text(t, self.cfg.remove_mentions) for t in texts]
        batch_size = self.cfg.shap_batch_size
        out = []
        for start in range(0, len(texts), batch_size):
            encoded = self.tokenizer(
                texts[start:start + batch_size], truncation=True, padding=True,
                max_length=self.cfg.max_length, return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            logits = self.model(**encoded)["logits"]
            out.append(torch.sigmoid(logits).float().cpu().numpy())
        return np.concatenate(out, axis=0)

    def _log_odds(self, texts) -> np.ndarray:
        """Função-alvo do SHAP: saída do modelo em log-odds."""
        p = np.clip(self.predict_proba(list(texts)), EPS, 1 - EPS)
        return np.log(p / (1 - p))

    def classify(self, text: str) -> dict:
        probs = self.predict_proba(text)[0]
        detected = [label for j, label in enumerate(LABELS) if probs[j] >= self.thresholds[j]]
        return {
            "probabilities": {LABELS_PT[label]: float(probs[j]) for j, label in enumerate(LABELS)},
            "detected": [LABELS_PT[label] for label in detected],
            "detected_keys": detected,
        }

    @property
    def explainer(self) -> shap.Explainer:
        if self._explainer is None:
            masker = shap.maskers.Text(
                self.tokenizer, mask_token=self.tokenizer.mask_token, collapse_mask_token=True
            )
            self._explainer = shap.Explainer(
                self._log_odds, masker,
                output_names=[LABELS_PT[label] for label in LABELS], silent=True,
            )
        return self._explainer

    def explain(self, text: str, max_evals: int | None = None, merge_words: bool = True) -> dict:
        """Valores SHAP por token para todas as categorias.

        Devolve os tokens, uma matriz [n_tokens, n_categorias] de contribuições
        e os valores-base. Com `merge_words`, subpalavras viram palavras.
        """
        text = normalize_text(text, self.cfg.remove_mentions)
        explanation = self.explainer(
            [text], max_evals=max_evals or self.cfg.shap_max_evals,
            batch_size=self.cfg.shap_batch_size,
        )
        tokens = list(explanation.data[0])
        values = np.asarray(explanation.values[0])
        if merge_words:
            tokens, values = merge_subwords(tokens, values)
        return {"tokens": tokens, "values": values,
                "base_values": np.asarray(explanation.base_values[0])}

    def explain_label(self, text: str, label: str, max_evals: int | None = None) -> list[tuple]:
        """Pares (token, contribuição) para uma única categoria."""
        j = label_index(label)
        explanation = self.explain(text, max_evals)
        return list(zip(explanation["tokens"], explanation["values"][:, j].tolist(), strict=True))

    def analyze(self, text: str, max_evals: int | None = None) -> dict:
        """Classificação mais explicação das categorias detectadas."""
        result = self.classify(text)
        result["explanations"] = {}
        if not result["detected_keys"]:
            return result
        explanation = self.explain(text, max_evals)
        for label in result["detected_keys"]:
            column = explanation["values"][:, LABELS.index(label)].tolist()
            result["explanations"][LABELS_PT[label]] = list(
                zip(explanation["tokens"], column, strict=True)
            )
        result["tokens"] = explanation["tokens"]
        return result


def _print_analysis(result: dict) -> None:
    log.info("\nProbabilidades:")
    for name, prob in sorted(result["probabilities"].items(), key=lambda item: -item[1]):
        log.info("  %-14s %.4f", name, prob)
    log.info("\nCategorias detectadas: %s", result["detected"] or "nenhuma")
    for name, pairs in result["explanations"].items():
        log.info("\n  Tokens de maior contribuição para %s:", name)
        for token, value in sorted(pairs, key=lambda pair: -pair[1])[:8]:
            log.info("    %-20r %+.4f", token, value)


def explain_sample(explainer: HateSpeechExplainer, n: int, max_evals: int,
                   seed: int = 42) -> pd.DataFrame:
    """Explica n exemplos positivos do teste e devolve os 5 tokens de maior valor por categoria."""
    from hatespeech.data import load_splits

    test = load_splits()["test"]
    positives = test[test[LABELS].sum(axis=1) > 0]
    sample = positives.sample(min(n, len(positives)), random_state=seed)
    rows = []
    for _, row in sample.iterrows():
        result = explainer.analyze(row["text"], max_evals)
        for name, pairs in result["explanations"].items():
            top = sorted(pairs, key=lambda pair: -pair[1])[:5]
            rows.append({
                "texto": row["text"],
                "categoria": name,
                "tokens_top": " | ".join(f"{token.strip()}({value:+.2f})" for token, value in top),
            })
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Explica predições do modelo com SHAP.")
    parser.add_argument("--text", help="texto a classificar e explicar")
    parser.add_argument("--sample", type=int, default=0,
                        help="explicar N exemplos positivos do conjunto de teste")
    parser.add_argument("--max-evals", type=int, default=300, help="orçamento do SHAP por texto")
    args = parser.parse_args(argv)
    setup_logging()

    explainer = HateSpeechExplainer()
    if args.text:
        _print_analysis(explainer.analyze(args.text, args.max_evals))
    if args.sample:
        table = explain_sample(explainer, args.sample, args.max_evals)
        out = REPORT_DIR / "amostra_explicacoes.csv"
        table.to_csv(out, index=False)
        log.info("%d explicações salvas em %s", len(table), out)


if __name__ == "__main__":
    main()
