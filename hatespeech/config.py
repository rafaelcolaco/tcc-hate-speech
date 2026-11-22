"""Rótulos, caminhos e hiperparâmetros compartilhados por todo o pipeline."""

import argparse
import logging
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

LABELS = ["homophobia", "obscene", "insult", "racism", "misogyny", "xenophobia"]

LABELS_PT = {
    "homophobia": "LGBTfobia",
    "obscene": "Obscenidade",
    "insult": "Insulto",
    "racism": "Racismo",
    "misogyny": "Misoginia",
    "xenophobia": "Xenofobia",
}

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
SPLIT_DIR = DATA_DIR / "splits"
ARTIFACT_DIR = ROOT / "artifacts"
MODEL_DIR = ARTIFACT_DIR / "model"
RUNS_DIR = ARTIFACT_DIR / "runs"
REPORT_DIR = ARTIFACT_DIR / "reports"
FIGURE_DIR = ARTIFACT_DIR / "figuras"

TOLD_URL = "https://raw.githubusercontent.com/joaoaleite/ToLD-Br/main/ToLD-BR.csv"
TOLD_CSV = DATA_DIR / "ToLD-BR.csv"

# Só a execução principal (ou uma com --promote true) grava o checkpoint em
# MODEL_DIR, que é o que o protótipo e o SHAP carregam. As demais execuções vão
# para RUNS_DIR/<slug>/ e não se sobrescrevem.
MAIN_RUN_NAME = "bertimbau_multi-label"


def slugify(name: str) -> str:
    """Converte o nome de uma execução ou modelo no prefixo dos seus arquivos.

    "TF-IDF + SVM" vira "tf-idf_svm"; "bertimbau_multi-label" fica como está.
    """
    return name.lower().replace(" ", "_").replace("+", "").replace("__", "_")


def label_index(label: str) -> int:
    """Posição da categoria, aceitando a chave do corpus ou o nome em português."""
    if label in LABELS:
        return LABELS.index(label)
    for key, name in LABELS_PT.items():
        if name.lower() == label.lower():
            return LABELS.index(key)
    raise ValueError(f"Categoria desconhecida: {label!r}")


def label_key(name_pt: str) -> str:
    """Chave do corpus ("racism") a partir do nome em português ("Racismo")."""
    return LABELS[label_index(name_pt)]


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(level=level, format="%(message)s")


def ensure_dirs() -> None:
    for directory in (DATA_DIR, SPLIT_DIR, ARTIFACT_DIR, MODEL_DIR, RUNS_DIR, REPORT_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def _opt(default, help_text: str):
    return field(default=default, metadata={"help": help_text})


def _parse_bool(value: str) -> bool:
    return str(value).lower() in {"1", "true", "yes"}


@dataclass
class Config:
    """Hiperparâmetros do experimento. Cada campo vira uma opção de linha de comando."""

    # dados
    agreement_threshold: int = _opt(
        1,
        "mínimo de anotadores (de 3) para a categoria contar como presente; "
        "2 é maioria simples, 1 aceita qualquer anotador",
    )
    remove_mentions: bool = _opt(True, "remover menções @usuario na normalização")
    drop_duplicates: bool = _opt(True, "remover textos repetidos antes da partição")
    test_size: float = _opt(0.10, "fração do corpus reservada ao teste")
    val_size: float = _opt(0.10, "fração do corpus reservada à validação")
    split_seed: int = _opt(
        42,
        "semente da partição treino/validação/teste; separada de --seed para que "
        "variar a inicialização não mude o conjunto de teste",
    )

    # modelo
    model_name: str = _opt("neuralmind/bert-base-portuguese-cased", "checkpoint do HuggingFace")
    max_length: int = _opt(128, "comprimento máximo em tokens")
    dropout: float = _opt(0.1, "dropout antes da camada de classificação")

    # treinamento
    epochs: int = _opt(5, "número máximo de épocas")
    batch_size: int = _opt(32, "tamanho do lote de treinamento")
    eval_batch_size: int = _opt(128, "tamanho do lote na inferência")
    lr: float = _opt(2e-5, "taxa de aprendizado do AdamW")
    weight_decay: float = _opt(0.01, "decaimento de peso (exceto bias e LayerNorm)")
    warmup_ratio: float = _opt(0.1, "fração dos passos com aquecimento linear")
    max_grad_norm: float = _opt(1.0, "norma máxima do gradiente")
    grad_accum_steps: int = _opt(1, "passos de acumulação de gradiente")
    fp16: bool = _opt(True, "precisão mista na GPU")
    patience: int = _opt(2, "épocas sem melhora na validação antes de parar")
    seed: int = _opt(42, "semente da inicialização, do dropout e do embaralhamento")
    deterministic: bool = _opt(
        True,
        "algoritmos determinísticos na GPU (atenção eager e cuBLAS fixo); mais lento, "
        "mas execuções de mesma semente ficam idênticas ao nível do bit",
    )

    # experimento
    run_name: str = _opt(MAIN_RUN_NAME, "nome da execução; prefixa os arquivos de saída")
    promote: bool = _opt(
        False, "gravar o checkpoint em artifacts/model/ mesmo sem ser a execução principal"
    )
    soft_labels: bool = _opt(
        False,
        "treinar com alvos suaves (contagem de anotadores / 3) em vez de 0/1; "
        "a avaliação continua sobre os rótulos binários",
    )

    # desbalanceamento
    pos_weight_mode: str = _opt(
        "capped", "peso positivo da BCE por categoria: none, capped ou sqrt"
    )
    pos_weight_cap: float = _opt(
        50.0,
        "teto do peso positivo no modo capped; o peso natural (n_neg/n_pos) passa de "
        "150 para racismo na partição de treino e desestabiliza o treinamento",
    )

    # explicabilidade
    shap_max_evals: int = _opt(300, "orçamento de avaliações do SHAP por texto")
    shap_batch_size: int = _opt(64, "tamanho do lote nas avaliações do SHAP")

    @property
    def slug(self) -> str:
        return slugify(self.run_name)

    def model_dir(self) -> Path:
        """Diretório do checkpoint desta execução."""
        if self.promote or self.run_name == MAIN_RUN_NAME:
            return MODEL_DIR
        return RUNS_DIR / self.slug

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> "Config":
        """Reconstrói a configuração a partir de um config.json, ignorando chaves extras."""
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in values.items() if k in names})

    @classmethod
    def argument_parser(cls, description: str | None = None) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description=description)
        for f in fields(cls):
            flag = "--" + f.name.replace("_", "-")
            kind = _parse_bool if isinstance(f.default, bool) else type(f.default)
            parser.add_argument(
                flag, dest=f.name, type=kind, default=f.default,
                metavar="BOOL" if kind is _parse_bool else None,
                help=f"{f.metadata['help']} (padrão: {f.default})",
            )
        return parser

    @classmethod
    def from_args(cls, argv: list[str] | None = None,
                  description: str | None = None) -> "Config":
        args = cls.argument_parser(description).parse_args(argv)
        return cls(**vars(args))
