"""Fine-tuning do BERTimbau para classificação multi-label.

O laço de treinamento é escrito à mão, sem o Trainer da HuggingFace, para que
cada etapa (otimizador, agendamento da taxa de aprendizado, precisão mista,
recorte de gradiente e seleção do melhor checkpoint) fique explícita.

Uso:
    python -m hatespeech.train --epochs 5 --batch-size 32
    python -m hatespeech.train --run-name bertimbau_seed7 --seed 7
"""

import json
import logging
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.optim import AdamW
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from hatespeech.config import LABELS, LABELS_PT, REPORT_DIR, Config, ensure_dirs, setup_logging
from hatespeech.data import (
    build_splits,
    compute_pos_weight,
    load_meta,
    load_splits,
    split_hash,
    splits_compatible,
)
from hatespeech.evaluate import aggregate_metrics, full_evaluation, tune_thresholds
from hatespeech.model import BertimbauMultiLabel, get_device, make_loader, predict_probs

log = logging.getLogger(__name__)

LOG_EVERY_STEPS = 100


def set_seed(seed: int, deterministic: bool = True) -> None:
    # O cuBLAS só aceita o modo determinístico se esta variável existir antes da
    # primeira operação em GPU; esta função roda antes de qualquer chamada CUDA.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if deterministic:
        # warn_only: operações sem versão determinística só avisam, em vez de abortar.
        torch.use_deterministic_algorithms(True, warn_only=True)


def load_or_build_splits(cfg: Config) -> dict[str, pd.DataFrame]:
    """Reaproveita a partição em disco só se semente de partição e limiar coincidirem.

    A semente de treinamento não entra nessa decisão: variar `--seed` muda a
    inicialização, nunca o conjunto de teste.
    """
    if splits_compatible(cfg):
        log.info("Partições carregadas de disco: %s", load_meta())
        return load_splits()
    log.info(
        "Partições em disco (%s) incompatíveis com split_seed=%d e limiar=%d; regerando",
        load_meta(), cfg.split_seed, cfg.agreement_threshold,
    )
    return build_splits(cfg)


def build_optimizer(model, cfg: Config, total_steps: int):
    no_decay = ("bias", "LayerNorm.weight")
    decayed, undecayed = [], []
    for name, param in model.named_parameters():
        skip_decay = any(key in name for key in no_decay)
        (undecayed if skip_decay else decayed).append(param)
    groups = [
        {"params": decayed, "weight_decay": cfg.weight_decay},
        {"params": undecayed, "weight_decay": 0.0},
    ]
    optimizer = AdamW(groups, lr=cfg.lr)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(cfg.warmup_ratio * total_steps),
        num_training_steps=total_steps,
    )
    return optimizer, scheduler


def train_epoch(model, loader, optimizer, scheduler, scaler, cfg: Config, device,
                epoch: int) -> float:
    """Uma época de treinamento; devolve a perda média."""
    model.train()
    running = 0.0
    use_amp = scaler.is_enabled()
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, start=1):
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.amp.autocast("cuda", enabled=use_amp):
            loss = model(**batch)["loss"] / cfg.grad_accum_steps
        scaler.scale(loss).backward()
        running += loss.item() * cfg.grad_accum_steps

        if step % cfg.grad_accum_steps == 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if step % LOG_EVERY_STEPS == 0:
            log.info("  época %d passo %d/%d loss=%.4f", epoch, step, len(loader), running / step)

    return running / len(loader)


def save_checkpoint(model, tokenizer, cfg: Config, directory: Path,
                    thresholds: np.ndarray, test_hash: str, epoch: int) -> None:
    model.save(directory, tokenizer)
    (directory / "thresholds.json").write_text(
        json.dumps({"thresholds": thresholds.tolist(), "labels": LABELS}, indent=2),
        encoding="utf-8",
    )
    (directory / "config.json").write_text(
        json.dumps(cfg.to_dict() | {"test_hash": test_hash, "best_epoch": epoch}, indent=2),
        encoding="utf-8",
    )


def train(cfg: Config) -> dict:
    ensure_dirs()
    set_seed(cfg.seed, cfg.deterministic)
    device = get_device()
    model_dir = cfg.model_dir()
    log.info(
        "Execução '%s': semente de treinamento %d, semente de partição %d, checkpoint em %s",
        cfg.run_name, cfg.seed, cfg.split_seed, model_dir,
    )

    splits = load_or_build_splits(cfg)
    train_df, val_df, test_df = splits["train"], splits["val"], splits["test"]
    test_hash = split_hash(test_df)
    for name, part in splits.items():
        positives = {LABELS_PT[label]: int(part[label].sum()) for label in LABELS}
        log.info("%-5s n=%6d positivos=%s", name, len(part), positives)
    log.info("test_hash=%s", test_hash)

    tokenizer = AutoTokenizer.from_pretrained(cfg.model_name)
    if cfg.soft_labels:
        log.info("Alvos suaves ativados (contagem de anotadores / 3)")
    train_loader = make_loader(train_df, tokenizer, cfg, shuffle=True, soft_labels=cfg.soft_labels)
    val_loader = make_loader(val_df, tokenizer, cfg)
    test_loader = make_loader(test_df, tokenizer, cfg)

    pos_weight = compute_pos_weight(train_df, cfg.pos_weight_mode, cfg.pos_weight_cap)
    log.info("pos_weight por categoria: %s",
             ", ".join(f"{LABELS_PT[label]}={weight:.1f}"
                       for label, weight in zip(LABELS, pos_weight, strict=True)))

    model = BertimbauMultiLabel(cfg, pos_weight=pos_weight, for_training=True).to(device)

    steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum_steps)
    optimizer, scheduler = build_optimizer(model, cfg, steps_per_epoch * cfg.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.fp16 and device.type == "cuda")

    history = []
    best_f1, best_epoch = -1.0, -1
    best_thresholds = np.full(len(LABELS), 0.5, dtype=np.float32)
    best_val_prob = None
    patience_left = cfg.patience

    for epoch in range(1, cfg.epochs + 1):
        started = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, scaler, cfg,
                                 device, epoch)

        val_prob, val_true = predict_probs(model, val_loader, device)
        thresholds = tune_thresholds(val_true, val_prob)
        tuned = aggregate_metrics(val_true, val_prob, thresholds)
        fixed = aggregate_metrics(val_true, val_prob, None)

        record = {
            "epoca": epoch,
            "loss_treino": round(train_loss, 4),
            "f1_macro_val_0.5": round(fixed["f1_macro"], 4),
            "f1_macro_val_calibrado": round(tuned["f1_macro"], 4),
            "pr_auc_macro_val": round(tuned["pr_auc_macro"], 4),
            "tempo_s": round(time.time() - started, 1),
        }
        history.append(record)
        log.info("%s", record)

        if tuned["f1_macro"] > best_f1:
            best_f1, best_epoch = tuned["f1_macro"], epoch
            best_thresholds, best_val_prob = thresholds, val_prob
            save_checkpoint(model, tokenizer, cfg, model_dir, best_thresholds, test_hash, epoch)
            patience_left = cfg.patience
            log.info("Novo melhor checkpoint (F1-macro val = %.4f)", best_f1)
        else:
            patience_left -= 1
            if patience_left <= 0:
                log.info("Early stopping na época %d", epoch)
                break

    slug = cfg.slug
    pd.DataFrame(history).to_csv(REPORT_DIR / f"historico_{slug}.csv", index=False)
    log.info("\nMelhor época: %d (F1-macro val = %.4f)", best_epoch, best_f1)

    # Avaliação final no teste com o melhor checkpoint. As probabilidades de
    # validação e os limiares ficam salvos para o ensemble e o teste de significância.
    best_model = BertimbauMultiLabel.load(model_dir, cfg, map_location=device).to(device)
    test_prob, test_true = predict_probs(best_model, test_loader, device)
    np.save(REPORT_DIR / f"val_probs_{slug}.npy", best_val_prob)
    np.save(REPORT_DIR / f"test_probs_{slug}.npy", test_prob)
    np.save(REPORT_DIR / "test_true.npy", test_true)
    np.save(REPORT_DIR / "val_true.npy", val_df[LABELS].values.astype("float32"))
    (REPORT_DIR / f"thresholds_{slug}.json").write_text(
        json.dumps({"thresholds": best_thresholds.tolist(), "labels": LABELS,
                    "test_hash": test_hash}, indent=2),
        encoding="utf-8",
    )

    return full_evaluation(
        test_true, test_prob, best_thresholds, name=cfg.run_name,
        extra={
            "test_hash": test_hash,
            "seed": cfg.seed,
            "split_seed": cfg.split_seed,
            "best_epoch": best_epoch,
            "f1_macro_val": round(best_f1, 4),
            "pr_auc_macro_val": history[best_epoch - 1]["pr_auc_macro_val"],
        },
    )


def main(argv: list[str] | None = None) -> None:
    setup_logging()
    train(Config.from_args(argv, description="Fine-tuning do BERTimbau multi-label."))


if __name__ == "__main__":
    main()
