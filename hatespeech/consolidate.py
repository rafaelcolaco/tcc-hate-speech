"""Consolida os relatórios agregados e aplica a regra de seleção pré-registrada.

Reúne todos os `*_agregado.json` em `comparacao_modelos.csv` e resume a
estabilidade por semente das duas configurações do modelo proposto (rótulos
binários e suaves). A regra de seleção, fixada antes de olhar o teste: vence a
configuração com maior F1-macro calibrado médio na validação sobre as três
sementes, desde que a diferença supere o desvio entre sementes; caso contrário
mantém-se a pré-especificada (binário). O teste não participa da escolha.

Uso:
    python -m hatespeech.consolidate
"""

import argparse
import json
import logging

import pandas as pd

from hatespeech.config import REPORT_DIR, setup_logging

log = logging.getLogger(__name__)

GROUPS = {
    "binario": ["bertimbau_multi-label", "bertimbau_seed7", "bertimbau_seed2024"],
    "suave": ["ablacao_soft", "ablacao_soft_seed7", "ablacao_soft_seed2024"],
}
STABILITY_METRICS = ("f1_macro", "pr_auc_macro", "f1_macro_val", "pr_auc_macro_val")
DISPLAY_COLUMNS = ("modelo", "f1_macro", "f1_micro", "roc_auc_macro", "pr_auc_macro",
                   "hamming_loss", "f1_macro_val", "pr_auc_macro_val", "best_epoch", "test_hash")


def load_table() -> pd.DataFrame:
    rows = []
    for path in sorted(REPORT_DIR.glob("*_agregado.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        row = {"modelo": path.name.replace("_agregado.json", "")}
        for key, value in data.items():
            row[key] = round(value, 4) if isinstance(value, float) else value
        rows.append(row)
    table = pd.DataFrame(rows)
    return table.drop(columns=["runs"], errors="ignore")


def seed_stability(table: pd.DataFrame) -> dict[str, dict[str, tuple[float, float]]]:
    """Média e desvio-padrão (n-1) de cada métrica por grupo de sementes."""
    summary = {}
    for group, runs in GROUPS.items():
        subset = table[table["modelo"].isin(runs)]
        if len(subset) < 2:
            continue
        summary[group] = {
            metric: (subset[metric].mean(), subset[metric].std(ddof=1))
            for metric in STABILITY_METRICS
            if metric in subset.columns and subset[metric].notna().all()
        }
    return summary


def run() -> pd.DataFrame:
    table = load_table()
    table.to_csv(REPORT_DIR / "comparacao_modelos.csv", index=False)
    columns = [c for c in DISPLAY_COLUMNS if c in table.columns]
    log.info("%s", table[columns].to_string(index=False))

    if "test_hash" in table.columns and table["test_hash"].nunique() > 1:
        log.info("\nAviso: há execuções avaliadas em partições diferentes (%s); compare "
                 "apenas linhas com o mesmo test_hash.", list(table["test_hash"].dropna().unique()))

    log.info("\n=== Estabilidade por semente (mesma partição) ===")
    stability = seed_stability(table)
    for group, metrics in stability.items():
        log.info("  %-8s n=%d  %s", group, len(GROUPS[group]),
                 "  ".join(f"{m}={mean:.4f}±{std:.4f}" for m, (mean, std) in metrics.items()))

    if all("f1_macro_val" in stability.get(group, {}) for group in GROUPS):
        (mean_bin, std_bin) = stability["binario"]["f1_macro_val"]
        (mean_soft, std_soft) = stability["suave"]["f1_macro_val"]
        # Diferença menor que o desvio entre sementes não distingue as configurações.
        noise = max(std_bin, std_soft)
        diff = mean_soft - mean_bin
        winner = "suave" if diff > noise else "binario"
        log.info("\n=== Regra pré-registrada: maior F1-macro calibrado médio na validação, "
                 "desde que a diferença supere o desvio entre sementes ===")
        log.info("  binario=%.4f±%.4f  suave=%.4f±%.4f  diferença=%+.4f (desvio=%.4f)  "
                 "->  configuração principal: %s",
                 mean_bin, std_bin, mean_soft, std_soft, diff, noise, winner)
        if winner == "suave":
            log.info("  Promova com: python -m hatespeech.train --run-name ablacao_soft "
                     "--soft-labels true --promote true --epochs 5 e reexecute explain, "
                     "faithfulness, lexicon e figures.")
        else:
            log.info("  Configurações indistinguíveis na validação; "
                     "rótulos suaves ficam como ablação.")
    return table


def main(argv: list[str] | None = None) -> None:
    argparse.ArgumentParser(description="Consolida os relatórios agregados.").parse_args(argv)
    setup_logging()
    run()


if __name__ == "__main__":
    main()
