"""Dataset PyTorch e arquitetura de classificação multi-label.

O BERTimbau-base recebe, no lugar da saída softmax, seis unidades sigmoidais
independentes, uma por categoria, treinadas com binary cross-entropy ponderada.
"""

import logging
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModel

from hatespeech.config import LABELS, Config

log = logging.getLogger(__name__)


class ToldDataset(Dataset):
    """Textos e rótulos de uma partição, tokenizados sob demanda.

    Tokenizar no `__getitem__` custa pouco por lote e evita manter 21 mil
    sequências tokenizadas em memória.
    """

    def __init__(self, df, tokenizer, max_length: int, with_labels: bool = True,
                 soft_labels: bool = False):
        self.texts = df["text"].astype(str).tolist()
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.labels = None
        if with_labels and soft_labels:
            count_cols = [f"{label}_count" for label in LABELS]
            missing = [c for c in count_cols if c not in df.columns]
            if missing:
                raise ValueError(
                    "Partição sem as colunas de contagem de anotadores "
                    f"{missing}; regere com 'python -m hatespeech.data "
                    "--agreement-threshold 1 --split-seed 42'"
                )
            self.labels = df[count_cols].values.astype("float32") / 3.0
        elif with_labels:
            self.labels = df[LABELS].values.astype("float32")

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> dict:
        encoded = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        if self.labels is not None:
            item["labels"] = torch.from_numpy(self.labels[idx])
        return item


def make_loader(df, tokenizer, cfg: Config, shuffle: bool = False,
                batch_size: int | None = None, with_labels: bool = True,
                soft_labels: bool = False) -> DataLoader:
    dataset = ToldDataset(df, tokenizer, cfg.max_length, with_labels, soft_labels)
    return DataLoader(
        dataset,
        batch_size=batch_size or (cfg.batch_size if shuffle else cfg.eval_batch_size),
        shuffle=shuffle,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


class BertimbauMultiLabel(nn.Module):
    """BERTimbau com uma camada linear e uma sigmoide por rótulo.

    Usa a representação do token [CLS] após o pooler do BERT, como no
    procedimento padrão de fine-tuning de Devlin et al. (2019).
    """

    def __init__(self, cfg: Config, pos_weight: np.ndarray | None = None,
                 for_training: bool = False):
        super().__init__()
        self.cfg = cfg
        hf_config = AutoConfig.from_pretrained(cfg.model_name)

        # O kernel de atenção padrão ("sdpa") tem backward não determinístico na
        # GPU. Com cfg.deterministic, o treinamento usa a implementação clássica,
        # mais lenta, mas reproduzível ao nível do bit. Na inferência o forward
        # do sdpa é determinístico e os pesos são os mesmos, então fica o padrão.
        encoder_kwargs = {}
        if for_training and cfg.deterministic:
            encoder_kwargs["attn_implementation"] = "eager"
        self.encoder = AutoModel.from_pretrained(cfg.model_name, config=hf_config, **encoder_kwargs)
        self.dropout = nn.Dropout(cfg.dropout)
        self.classifier = nn.Linear(hf_config.hidden_size, len(LABELS))

        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.tensor(pos_weight, dtype=torch.float32))
        else:
            self.pos_weight = None

    def forward(self, input_ids, attention_mask, token_type_ids=None, labels=None) -> dict:
        output = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids)
        pooled = output.pooler_output
        if pooled is None:
            pooled = output.last_hidden_state[:, 0]
        logits = self.classifier(self.dropout(pooled))

        loss = None
        if labels is not None:
            loss = nn.BCEWithLogitsLoss(pos_weight=self.pos_weight)(logits, labels)
        return {"logits": logits, "loss": loss}

    def save(self, directory: Path, tokenizer=None) -> None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), directory / "model.pt")
        if tokenizer is not None:
            tokenizer.save_pretrained(directory)

    @classmethod
    def load(cls, directory: Path, cfg: Config, map_location="cpu") -> "BertimbauMultiLabel":
        model = cls(cfg)
        state = torch.load(Path(directory) / "model.pt", map_location=map_location)
        state.pop("pos_weight", None)  # só serve à perda de treinamento
        model.load_state_dict(state)
        model.eval()
        return model


def get_device() -> torch.device:
    if torch.cuda.is_available():
        log.info("GPU: %s", torch.cuda.get_device_name(0))
        return torch.device("cuda")
    log.warning("Nenhuma GPU detectada; o treinamento em CPU é muito lento")
    return torch.device("cpu")


@torch.no_grad()
def predict_probs(model, loader, device) -> tuple[np.ndarray, np.ndarray | None]:
    """Probabilidades (e rótulos verdadeiros, se houver) para todo um DataLoader."""
    model.eval()
    probs, gold = [], []
    for batch in loader:
        labels = batch.pop("labels", None)
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        logits = model(**batch)["logits"]
        probs.append(torch.sigmoid(logits).float().cpu().numpy())
        if labels is not None:
            gold.append(labels.numpy())
    y_prob = np.concatenate(probs, axis=0)
    y_true = np.concatenate(gold, axis=0) if gold else None
    return y_prob, y_true
