"""Preparação do corpus ToLD-BR: download, normalização, binarização e partição.

O ToLD-BR registra, para cada categoria, quantos dos três anotadores a marcaram.
Este módulo converte essa contagem em rótulos binários segundo um limiar de
concordância, remove ruído de plataforma dos textos e produz a partição
treino/validação/teste com estratificação multi-label e semente fixa.
"""

import argparse
import hashlib
import json
import logging
import re
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from hatespeech.config import (
    LABELS,
    LABELS_PT,
    REPORT_DIR,
    SPLIT_DIR,
    TOLD_CSV,
    TOLD_URL,
    Config,
    ensure_dirs,
    setup_logging,
)

log = logging.getLogger(__name__)

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
RT_RE = re.compile(r"^\s*rt\s+", flags=re.IGNORECASE)
WS_RE = re.compile(r"\s+")

SPLIT_NAMES = ("train", "val", "test")


def download(force: bool = False) -> Path:
    """Baixa o corpus do repositório oficial, se ainda não estiver em disco."""
    ensure_dirs()
    if TOLD_CSV.exists() and not force:
        return TOLD_CSV
    log.info("Baixando o corpus de %s", TOLD_URL)
    urllib.request.urlretrieve(TOLD_URL, TOLD_CSV)
    log.info("Corpus salvo em %s", TOLD_CSV)
    return TOLD_CSV


def normalize_text(text: str, remove_mentions: bool = True) -> str:
    """Limpeza leve: remove URLs, o marcador de retweet e, opcionalmente, menções.

    Caixa, acentuação, emojis e pontuação ficam como estão. O BERTimbau é um
    modelo *cased* pré-treinado em texto corrido, e reduzir para minúsculas ou
    tirar pontuação descartaria sinal que ele já sabe usar.
    """
    if not isinstance(text, str):
        return ""
    text = URL_RE.sub(" ", text)
    text = RT_RE.sub("", text)
    if remove_mentions:
        text = MENTION_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(download())
    missing = [c for c in ["text", *LABELS] if c not in df.columns]
    if missing:
        raise ValueError(f"Colunas ausentes no corpus: {missing}")
    return df


def binarize(df: pd.DataFrame, threshold: int) -> pd.DataFrame:
    """Converte a contagem de anotadores (0 a 3) em rótulo binário."""
    out = df.copy()
    for label in LABELS:
        out[label] = (out[label].astype(float) >= threshold).astype(int)
    return out


def prepare(cfg: Config) -> pd.DataFrame:
    """Normaliza, deduplica e binariza o corpus bruto."""
    df = load_raw()
    n_raw = len(df)

    df["text"] = df["text"].map(lambda s: normalize_text(s, cfg.remove_mentions))
    df = df[df["text"].str.len() > 0].reset_index(drop=True)

    if cfg.drop_duplicates:
        # Deduplicar antes da partição evita que o mesmo texto caia em treino e
        # teste, o que inflaria as métricas por vazamento.
        before = len(df)
        df = df.drop_duplicates(subset=["text"], keep="first").reset_index(drop=True)
        log.info("Duplicatas removidas: %d", before - len(df))

    # A contagem original fica em <categoria>_count para o treinamento com
    # rótulos suaves.
    for label in LABELS:
        df[f"{label}_count"] = df[label].astype(float)

    df = binarize(df, cfg.agreement_threshold)
    log.info(
        "%d linhas brutas -> %d após limpeza (limiar de concordância >= %d)",
        n_raw, len(df), cfg.agreement_threshold,
    )
    return df


def stratified_split(
    df: pd.DataFrame, val_size: float, test_size: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Partição treino/validação/teste preservando a prevalência de cada rótulo.

    `train_test_split(stratify=...)` só estratifica sobre um vetor de classes.
    Aqui usa-se a estratificação iterativa de Sechidis et al. (2011) em dois
    estágios: primeiro separa-se o bloco de validação + teste, depois divide-se
    esse bloco.
    """
    y = df[LABELS].values
    holdout = val_size + test_size

    first = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=holdout, random_state=seed)
    train_idx, hold_idx = next(first.split(df, y))
    hold_df = df.iloc[hold_idx]

    second = MultilabelStratifiedShuffleSplit(
        n_splits=1, test_size=test_size / holdout, random_state=seed
    )
    val_idx, test_idx = next(second.split(hold_df, hold_df[LABELS].values))

    return (
        df.iloc[train_idx].reset_index(drop=True),
        hold_df.iloc[val_idx].reset_index(drop=True),
        hold_df.iloc[test_idx].reset_index(drop=True),
    )


def split_hash(df: pd.DataFrame) -> str:
    """Impressão digital de uma partição (conteúdo e ordem dos textos).

    Gravada em cada relatório para que execuções avaliadas em conjuntos de
    teste diferentes nunca sejam comparadas por engano.
    """
    digest = hashlib.sha1()
    for text in df["text"].astype(str):
        digest.update(text.encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:12]


def build_splits(cfg: Config, save: bool = True) -> dict[str, pd.DataFrame]:
    ensure_dirs()
    df = prepare(cfg)
    parts = stratified_split(df, cfg.val_size, cfg.test_size, cfg.split_seed)
    splits = dict(zip(SPLIT_NAMES, parts, strict=True))

    if save:
        SPLIT_DIR.mkdir(parents=True, exist_ok=True)
        for name, part in splits.items():
            part.to_csv(SPLIT_DIR / f"{name}.csv", index=False)
        meta = {
            "split_seed": cfg.split_seed,
            "agreement_threshold": cfg.agreement_threshold,
            "sizes": {name: len(part) for name, part in splits.items()},
            "test_hash": split_hash(splits["test"]),
        }
        (SPLIT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        log.info("Partições salvas em %s (test_hash=%s)", SPLIT_DIR, meta["test_hash"])
    return splits


def load_splits() -> dict[str, pd.DataFrame]:
    return {name: pd.read_csv(SPLIT_DIR / f"{name}.csv") for name in SPLIT_NAMES}


def load_meta() -> dict | None:
    path = SPLIT_DIR / "meta.json"
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def splits_compatible(cfg: Config) -> bool:
    """A partição em disco foi gerada com a mesma semente e o mesmo limiar da configuração?"""
    meta = load_meta()
    return (
        bool(meta)
        and (SPLIT_DIR / "train.csv").exists()
        and meta.get("split_seed") == cfg.split_seed
        and meta.get("agreement_threshold") == cfg.agreement_threshold
    )


def compute_pos_weight(
    train_df: pd.DataFrame, mode: str = "capped", cap: float = 50.0
) -> np.ndarray:
    """Peso positivo por categoria para a BCE (`pos_weight`).

    O peso natural é n_neg/n_pos, que passa de 150 para racismo na partição de
    treino e leva o modelo a prever positivo em quase tudo. "capped" limita o
    peso a `cap`; "sqrt" usa a raiz quadrada, uma compressão mais suave.
    """
    weights = []
    for label in LABELS:
        pos = int(train_df[label].sum())
        neg = len(train_df) - pos
        natural = neg / max(pos, 1)
        if mode == "none":
            weights.append(1.0)
        elif mode == "sqrt":
            weights.append(float(np.sqrt(natural)))
        else:
            weights.append(float(min(natural, cap)))
    return np.array(weights, dtype=np.float32)


def dataset_report(save: bool = True) -> pd.DataFrame:
    """Tabela de distribuição das categorias por limiar de concordância."""
    ensure_dirs()
    raw = load_raw()
    rows = []
    for label in LABELS:
        votes = raw[label].astype(float)
        majority = int((votes >= 2).sum())
        rows.append({
            "categoria": LABELS_PT[label],
            "coluna": label,
            ">=1 anotador": int((votes >= 1).sum()),
            ">=2 anotadores": majority,
            "=3 anotadores": int((votes >= 3).sum()),
            "prevalencia >=2 (%)": round(100 * (votes >= 2).mean(), 2),
            "razao neg/pos (>=2)": round((len(raw) - majority) / max(majority, 1), 1),
        })
    table = pd.DataFrame(rows).sort_values(">=2 anotadores", ascending=False)
    log.info("\n%s", table.to_string(index=False))

    for threshold in (1, 2):
        binary = (raw[LABELS] >= threshold).astype(int)
        per_row = binary.sum(axis=1)
        log.info(
            "limiar >= %d: sem rótulo = %d, com 2+ rótulos = %d, média de rótulos/instância = %.3f",
            threshold, (per_row == 0).sum(), (per_row >= 2).sum(), per_row.mean(),
        )

    if save:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        out = REPORT_DIR / "distribuicao_corpus.csv"
        table.to_csv(out, index=False)
        log.info("Tabela salva em %s", out)
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Prepara o corpus e gera a partição.")
    parser.add_argument("--report", action="store_true",
                        help="só imprime a tabela descritiva do corpus")
    parser.add_argument("--agreement-threshold", type=int, default=1,
                        help="mínimo de anotadores para a categoria contar (padrão: 1)")
    parser.add_argument("--split-seed", type=int, default=42,
                        help="semente da partição (padrão: 42)")
    args = parser.parse_args(argv)
    setup_logging()

    if args.report:
        dataset_report()
        return

    cfg = Config(agreement_threshold=args.agreement_threshold, split_seed=args.split_seed)
    for name, part in build_splits(cfg).items():
        positives = {LABELS_PT[label]: int(part[label].sum()) for label in LABELS}
        log.info("%5s n=%6d positivos=%s", name, len(part), positives)


if __name__ == "__main__":
    main()
