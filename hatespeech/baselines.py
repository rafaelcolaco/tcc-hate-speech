"""Baselines: TF-IDF com classificadores lineares e uma BiLSTM.

Cobrem as duas gerações anteriores de PLN: representação esparsa com
classificador raso (TF-IDF + SVM linear, TF-IDF + regressão logística) e rede
recorrente com embeddings treinados do zero.

O SMOTE interpola vetores de atributos contínuos, o que faz sentido sobre a
matriz TF-IDF e por isso é oferecido aqui como opção. Não se aplica ao
BERTimbau: não existe texto correspondente à interpolação de dois vetores de
tokens, e sintetizar no espaço de embeddings contextuais quebraria o vínculo
entre entrada e representação. Lá o desbalanceamento é tratado pela BCE
ponderada (ver `data.compute_pos_weight`).

Uso:
    python -m hatespeech.baselines --model svm
    python -m hatespeech.baselines --model all
"""

import argparse
import logging
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, TensorDataset

from hatespeech.config import LABELS, REPORT_DIR, setup_logging
from hatespeech.data import compute_pos_weight, load_splits
from hatespeech.evaluate import full_evaluation, tune_thresholds

log = logging.getLogger(__name__)

TFIDF_NAMES = {"svm": "TF-IDF + SVM", "logreg": "TF-IDF + LogReg"}


def build_vectorizer() -> FeatureUnion:
    # N-gramas de palavra e de caractere juntos lidam melhor com as grafias
    # alternativas e a variação ortográfica típicas de rede social.
    return FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 max_features=100_000)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                 sublinear_tf=True, max_features=200_000)),
    ])


def make_classifier(kind: str):
    if kind == "svm":
        # O LinearSVC não produz probabilidade; a calibração de Platt permite
        # calcular AUC e calibrar o limiar como nos demais modelos.
        return CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", C=1.0, max_iter=5000), method="sigmoid", cv=3
        )
    return LogisticRegression(class_weight="balanced", C=4.0, max_iter=2000)


def fit_tfidf(kind: str, train_df, val_df, test_df,
              use_smote: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Treina um classificador por categoria e devolve probabilidades de validação e teste."""
    vectorizer = build_vectorizer()
    x_train = vectorizer.fit_transform(train_df["text"].astype(str))
    x_val = vectorizer.transform(val_df["text"].astype(str))
    x_test = vectorizer.transform(test_df["text"].astype(str))
    log.info("Matriz TF-IDF: %s", x_train.shape)

    val_prob = np.zeros((len(val_df), len(LABELS)))
    test_prob = np.zeros((len(test_df), len(LABELS)))
    for j, label in enumerate(LABELS):
        x, y = x_train, train_df[label].values
        if use_smote and y.sum() >= 6:
            from imblearn.over_sampling import SMOTE  # dependência opcional (extra "smote")

            k = min(5, int(y.sum()) - 1)
            x, y = SMOTE(random_state=42, k_neighbors=k).fit_resample(x_train, y)
        if y.sum() < 3:
            log.info("%s: positivos insuficientes, categoria ignorada", label)
            continue
        clf = make_classifier(kind)
        clf.fit(x, y)
        val_prob[:, j] = clf.predict_proba(x_val)[:, 1]
        test_prob[:, j] = clf.predict_proba(x_test)[:, 1]
        log.info("%s: treinado (%d positivos)", label, int(y.sum()))
    return val_prob, test_prob


def run_tfidf(kind: str = "svm", use_smote: bool = False) -> dict:
    splits = load_splits()
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    val_prob, test_prob = fit_tfidf(kind, train_df, val_df, test_df, use_smote)
    thresholds = tune_thresholds(val_df[LABELS].values, val_prob)

    # As probabilidades ficam salvas para o teste de significância.
    tag = f"tfidf_{kind}" + ("_smote" if use_smote else "")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(REPORT_DIR / f"val_probs_{tag}.npy", val_prob)
    np.save(REPORT_DIR / f"test_probs_{tag}.npy", test_prob)

    name = TFIDF_NAMES[kind] + (" + SMOTE" if use_smote else "")
    return full_evaluation(test_df[LABELS].values.astype(int), test_prob, thresholds, name=name)


class BiLSTMClassifier(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int = 300, hidden: int = 256,
                 n_labels: int = 6, dropout: float = 0.3, pad_idx: int = 0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        self.lstm = nn.LSTM(emb_dim, hidden, num_layers=1, batch_first=True, bidirectional=True)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, n_labels)

    def forward(self, x, mask):
        h, _ = self.lstm(self.emb(x))
        mask = mask.unsqueeze(-1).float()
        # max-pooling mascarado sobre os passos de tempo válidos
        h = h.masked_fill(mask == 0, -1e4).max(dim=1).values
        return self.fc(self.dropout(h))


def build_vocab(texts, min_freq: int = 2, max_size: int = 40_000) -> dict[str, int]:
    counter = Counter()
    for text in texts:
        counter.update(str(text).lower().split())
    vocab = {"<pad>": 0, "<unk>": 1}
    for token, freq in counter.most_common(max_size):
        if freq >= min_freq:
            vocab[token] = len(vocab)
    return vocab


def encode(texts, vocab: dict[str, int], max_len: int = 64) -> tuple[np.ndarray, np.ndarray]:
    ids = np.zeros((len(texts), max_len), dtype=np.int64)
    mask = np.zeros((len(texts), max_len), dtype=np.int64)
    for i, text in enumerate(texts):
        for j, token in enumerate(str(text).lower().split()[:max_len]):
            ids[i, j] = vocab.get(token, 1)
            mask[i, j] = 1
    return ids, mask


def _predict(model: nn.Module, loader: DataLoader, device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for x, mask, _ in loader:
            out.append(torch.sigmoid(model(x.to(device), mask.to(device))).cpu().numpy())
    return np.concatenate(out)


def run_lstm(epochs: int = 8, batch_size: int = 64, lr: float = 1e-3,
             pos_weight_cap: float = 50.0) -> dict:
    torch.manual_seed(42)
    np.random.seed(42)
    splits = load_splits()
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]

    vocab = build_vocab(train_df["text"])
    log.info("Vocabulário da BiLSTM: %d tokens", len(vocab))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = {}
    for name, df in splits.items():
        ids, mask = encode(df["text"], vocab)
        datasets[name] = TensorDataset(
            torch.from_numpy(ids), torch.from_numpy(mask),
            torch.tensor(df[LABELS].values, dtype=torch.float32),
        )
    train_loader = DataLoader(datasets["train"], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(datasets["val"], batch_size=256)
    test_loader = DataLoader(datasets["test"], batch_size=256)

    model = BiLSTMClassifier(len(vocab), n_labels=len(LABELS)).to(device)
    pos_weight = torch.tensor(compute_pos_weight(train_df, "capped", pos_weight_cap), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_f1, best_state, best_thresholds = -1.0, None, None
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for x, mask, y in train_loader:
            optimizer.zero_grad()
            loss = criterion(model(x.to(device), mask.to(device)), y.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total += loss.item()

        val_prob = _predict(model, val_loader, device)
        thresholds = tune_thresholds(val_df[LABELS].values, val_prob)
        f1 = f1_score(val_df[LABELS].values, (val_prob >= thresholds).astype(int),
                      average="macro", zero_division=0)
        log.info("BiLSTM época %d loss=%.4f F1-macro val=%.4f",
                 epoch, total / len(train_loader), f1)
        if f1 > best_f1:
            best_f1 = f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_thresholds = thresholds

    model.load_state_dict(best_state)
    test_prob = _predict(model, test_loader, device)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    np.save(REPORT_DIR / "test_probs_lstm.npy", test_prob)
    return full_evaluation(test_df[LABELS].values.astype(int), test_prob, best_thresholds,
                           name="BiLSTM")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Treina e avalia os baselines.")
    parser.add_argument("--model", choices=["svm", "logreg", "lstm", "all"], default="all")
    parser.add_argument("--smote", action="store_true", help="aplicar SMOTE nos baselines TF-IDF")
    args = parser.parse_args(argv)
    setup_logging()

    if args.model in ("svm", "all"):
        run_tfidf("svm", args.smote)
    if args.model in ("logreg", "all"):
        run_tfidf("logreg", args.smote)
    if args.model in ("lstm", "all"):
        run_lstm()


if __name__ == "__main__":
    main()
