"""Figuras dos capítulos de desenvolvimento e resultados, geradas em 300 DPI.

Saída em PNG de 300 dpi em artifacts/figuras/, com formatação numérica no
padrão brasileiro (vírgula decimal) e estrangeirismos em itálico. Cada figura
baseada em relatórios é pulada, com aviso, quando o arquivo correspondente
ainda não existe.

Uso:
    python -m hatespeech.figures
"""

import argparse
import logging

import matplotlib
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter

from hatespeech.config import FIGURE_DIR, MAIN_RUN_NAME, REPORT_DIR, setup_logging

matplotlib.use("Agg")
log = logging.getLogger(__name__)

COLOR_MODEL = "#2166ac"     # azul: modelo proposto / SHAP
COLOR_BASELINE = "#b2182b"  # vermelho: baseline / aleatório
COLOR_NEUTRAL = "#878787"

MODEL_ORDER = [
    "bilstm",
    "tf-idf_logreg",
    "tf-idf_svm",
    MAIN_RUN_NAME,
    "ensemble_bin",
    "ensemble_soft",
]
MODEL_NAMES = {
    "bilstm": "BiLSTM",
    "tf-idf_logreg": "TF-IDF\n+ Reg. Log.",
    "tf-idf_svm": "TF-IDF\n+ SVM",
    MAIN_RUN_NAME: "BERTimbau\n(proposto)",
    "ensemble_bin": "$\\it{Ensemble}$\n3 sementes",
    "ensemble_soft": "$\\it{Ensemble}$\nrótulos suaves",
}


def _pt_float(val: float, decimals: int = 1) -> str:
    # Evita "-0,0" em zero negativo de ponto flutuante
    if abs(val) < 0.5 * (10 ** (-decimals)):
        val = 0.0
    return f"{val:.{decimals}f}".replace(".", ",")


def _pt_int(val: float) -> str:
    n = int(round(val))
    return f"{n:,}".replace(",", ".")


def _fmt_pt(decimals: int = 1) -> FuncFormatter:
    return FuncFormatter(lambda x, _pos: _pt_float(x, decimals))


def _configure_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 100,
        "savefig.dpi": 300,
        "font.size": 10,
        "mathtext.fontset": "dejavusans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": ":",
    })


def _save(fig, name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    out = FIGURE_DIR / name
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    log.info("%s", out)


def _report(name: str) -> pd.DataFrame | None:
    path = REPORT_DIR / name
    if not path.exists():
        log.info("%s ausente, figura ignorada", name)
        return None
    return pd.read_csv(path)


def plot_class_distribution() -> None:
    df = _report("distribuicao_corpus.csv")
    if df is None:
        return
    df = df.sort_values(">=1 anotador")
    y = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(6.7, 3.3))
    ax.barh(
        y + 0.2,
        df[">=1 anotador"],
        height=0.38,
        color=COLOR_MODEL,
        label="Ao menos 1 anotador (≥ 1)",
    )
    ax.barh(
        y - 0.2,
        df[">=2 anotadores"],
        height=0.38,
        color=COLOR_BASELINE,
        label="Maioria simples (≥ 2)",
    )
    ax.set_yticks(y, df["categoria"])
    ax.set_xscale("log")
    ax.set_xlim(right=df[">=1 anotador"].max() * 1.45)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _p: _pt_int(x) if x >= 1 else ""))
    ax.set_xlabel("Número de exemplos positivos (escala logarítmica)")
    counts = zip(df[">=1 anotador"], df[">=2 anotadores"], strict=True)
    for i, (any_vote, majority) in enumerate(counts):
        ax.text(any_vote * 1.08, i + 0.2, _pt_int(any_vote), va="center", fontsize=8)
        ax.text(majority * 1.08, i - 0.2, _pt_int(majority), va="center", fontsize=8)
    ax.legend(loc="lower right", frameon=False, fontsize=8.5)
    _save(fig, "fig_distribuicao_corpus.png")


def plot_training_curves() -> None:
    df = _report(f"historico_{MAIN_RUN_NAME}.csv")
    if df is None:
        return
    fig, ax_loss = plt.subplots(figsize=(6.2, 3.4))
    ax_loss.plot(
        df["epoca"],
        df["loss_treino"],
        "o-",
        color=COLOR_NEUTRAL,
        label="Perda de treinamento",
    )
    ax_loss.set_xlabel("Época")
    ax_loss.set_ylabel("Perda (BCE ponderada)", color=COLOR_NEUTRAL)
    ax_loss.set_xticks(df["epoca"])
    ax_loss.yaxis.set_major_formatter(_fmt_pt(1))

    ax_f1 = ax_loss.twinx()
    ax_f1.spines.right.set_visible(True)
    ax_f1.plot(
        df["epoca"],
        df["f1_macro_val_0.5"],
        "s--",
        color=COLOR_BASELINE,
        label="F1-macro val. (limiar 0,5)",
    )
    ax_f1.plot(
        df["epoca"],
        df["f1_macro_val_calibrado"],
        "^-",
        color=COLOR_MODEL,
        label="F1-macro val. (calibrado)",
    )
    ax_f1.set_ylabel("F1-macro (validação)")
    ax_f1.yaxis.set_major_formatter(_fmt_pt(3))
    ax_f1.grid(False)

    lines = ax_loss.get_lines() + ax_f1.get_lines()
    ax_loss.legend(
        lines,
        [line.get_label() for line in lines],
        loc="center right",
        frameon=False,
        fontsize=8,
    )
    _save(fig, "fig_convergencia_treinamento.png")


def plot_model_comparison() -> None:
    df = _report("comparacao_modelos.csv")
    if df is None:
        return
    present = [m for m in MODEL_ORDER if m in set(df["modelo"])]
    df = df.set_index("modelo").loc[present].reset_index()
    metrics = [
        ("f1_macro", "F1-macro"),
        ("f1_micro", "F1-micro"),
        ("pr_auc_macro", "AUC-PR macro"),
    ]
    colors = [COLOR_NEUTRAL, "#d6604d", COLOR_MODEL]
    x = np.arange(len(df))
    width = 0.26

    fig, ax = plt.subplots(figsize=(max(6.8, 1.38 * len(df)), 3.5))
    for i, (column, label) in enumerate(metrics):
        vals = df[column].values
        bars = ax.bar(
            x + (i - 1) * width,
            vals,
            width=width,
            color=colors[i],
            label=label,
        )
        labels_pt = [_pt_float(v, 3) for v in vals]
        ax.bar_label(bars, labels=labels_pt, fontsize=7, padding=1.5)
    ax.set_xticks(x, [MODEL_NAMES.get(m, m) for m in df["modelo"]])
    top = df[[column for column, _ in metrics]].values.max()
    ax.set_ylim(0, max(top * 1.18, 0.8))
    ax.yaxis.set_major_formatter(_fmt_pt(1))
    ax.set_ylabel("Valor no conjunto de teste")
    ax.legend(frameon=False, ncols=3, loc="upper left")
    _save(fig, "fig_comparacao_modelos.png")


def plot_f1_by_category() -> None:
    proposed = _report(f"{MAIN_RUN_NAME}_ic_bootstrap.csv")
    svm = _report("tf-idf_svm_ic_bootstrap.csv")
    if proposed is None or svm is None:
        return
    proposed = proposed.set_index("categoria")
    svm = svm.set_index("categoria").loc[proposed.index]
    x = np.arange(len(proposed))
    width = 0.38

    def error_bars(df_cat: pd.DataFrame) -> np.ndarray:
        lower = (df_cat["f1"] - df_cat["ic95_inf"]).clip(lower=0)
        upper = (df_cat["ic95_sup"] - df_cat["f1"]).clip(lower=0)
        return np.vstack([lower, upper])

    fig, ax = plt.subplots(figsize=(6.8, 3.6))
    ax.bar(
        x - width / 2,
        svm["f1"],
        width=width,
        color=COLOR_BASELINE,
        label="TF-IDF + SVM",
        yerr=error_bars(svm),
        capsize=3,
        error_kw={"lw": 1},
    )
    ax.bar(
        x + width / 2,
        proposed["f1"],
        width=width,
        color=COLOR_MODEL,
        label="BERTimbau (proposto)",
        yerr=error_bars(proposed),
        capsize=3,
        error_kw={"lw": 1},
    )
    ticks = [
        f"{name}\n($\\it{{n}}$={int(n)})"
        for name, n in zip(proposed.index, proposed["suporte_teste"], strict=True)
    ]
    ax.set_xticks(x, ticks, fontsize=8)
    ax.set_ylabel("F1 no teste (IC 95% por $\\it{bootstrap}$)")
    ax.set_ylim(0, 1.0)
    ax.yaxis.set_major_formatter(_fmt_pt(1))
    ax.legend(frameon=False)
    _save(fig, "fig_f1_por_categoria.png")


def plot_faithfulness() -> None:
    if not (REPORT_DIR / "fidelidade_aopc.csv").exists():
        log.info("fidelidade_aopc.csv ausente, figura ignorada")
        return
    aopc = pd.read_csv(REPORT_DIR / "fidelidade_aopc.csv", index_col=0)
    raw = _report("fidelidade_bruto.csv")

    fig, (ax_curve, ax_bars) = plt.subplots(1, 2, figsize=(8.4, 3.5))

    if raw is not None:
        by_k = raw.groupby("k")[["comprehensiveness", "comprehensiveness_aleatorio"]].mean()
        ax_curve.plot(
            by_k.index * 100,
            by_k["comprehensiveness"],
            "o-",
            color=COLOR_MODEL,
            label="Remoção guiada pelo SHAP",
        )
        ax_curve.plot(
            by_k.index * 100,
            by_k["comprehensiveness_aleatorio"],
            "s--",
            color=COLOR_BASELINE,
            label="Remoção aleatória",
        )
        ax_curve.set_xlabel("Palavras removidas (%)")
        ax_curve.set_ylabel("Queda média de probabilidade\n($\\it{comprehensiveness}$)")
        ax_curve.yaxis.set_major_formatter(_fmt_pt(1))
        ax_curve.legend(frameon=False, fontsize=8)
        ax_curve.set_ylim(bottom=min(0, by_k.values.min() * 1.1))

    order = aopc.sort_values("AOPC_SHAP").index
    y = np.arange(len(order))
    ax_bars.barh(
        y + 0.2,
        aopc.loc[order, "AOPC_SHAP"],
        height=0.38,
        color=COLOR_MODEL,
        label="SHAP",
    )
    ax_bars.barh(
        y - 0.2,
        aopc.loc[order, "AOPC_aleatorio"],
        height=0.38,
        color=COLOR_BASELINE,
        label="Aleatório",
    )
    ax_bars.set_yticks(y, order, fontsize=8)
    ax_bars.set_xlabel("AOPC (média sobre $\\it{k}$)")
    ax_bars.xaxis.set_major_formatter(_fmt_pt(1))
    ax_bars.axvline(0, color="black", lw=0.8)
    ax_bars.legend(frameon=False, fontsize=8, loc="lower right")
    _save(fig, "fig_fidelidade_explicacoes.png")


def plot_use_case_diagram() -> None:
    """Gera o Diagrama de Casos de Uso em UML 2.5 estrito (Figura 1, Seção 4.2)."""
    fig, ax = plt.subplots(figsize=(8.6, 4.9))
    ax.set_xlim(0, 10.6)
    ax.set_ylim(0, 6.0)
    ax.axis("off")

    # Fronteira do sistema (UML System Boundary)
    boundary = mpatches.Rectangle(
        (2.85, 0.35),
        7.40,
        5.30,
        facecolor="#f8fafc",
        edgecolor="#334155",
        linewidth=1.5,
        zorder=1,
    )
    ax.add_patch(boundary)
    ax.text(
        6.55,
        5.32,
        "Sistema de Detecção e Classificação $\\it{Multi\\text{-}Label}$ de Discurso de Ódio",
        ha="center",
        va="center",
        fontsize=9.0,
        fontweight="bold",
        color="#0f172a",
        zorder=3,
    )

    # Ator UML: Usuário (Moderador / Investigador)
    actor_x, actor_y = 1.25, 3.65
    head = mpatches.Circle(
        (actor_x, actor_y + 0.58),
        0.22,
        facecolor="white",
        edgecolor="#1e293b",
        linewidth=1.8,
        zorder=4,
    )
    ax.add_patch(head)
    ax.plot([actor_x, actor_x], [actor_y + 0.36, actor_y - 0.22], color="#1e293b", lw=1.8, zorder=4)
    ax.plot(
        [actor_x - 0.35, actor_x + 0.35], [actor_y + 0.18, actor_y + 0.18],
        color="#1e293b", lw=1.8, zorder=4,
    )
    ax.plot(
        [actor_x, actor_x - 0.28], [actor_y - 0.22, actor_y - 0.68],
        color="#1e293b", lw=1.8, zorder=4,
    )
    ax.plot(
        [actor_x, actor_x + 0.28], [actor_y - 0.22, actor_y - 0.68],
        color="#1e293b", lw=1.8, zorder=4,
    )
    ax.text(
        actor_x,
        actor_y - 1.04,
        "Usuário\n(Moderador /\nInvestigador)",
        ha="center",
        va="center",
        fontsize=8.6,
        fontweight="bold",
        color="#1e293b",
        zorder=4,
    )

    # Três casos de uso de negócio (sem decomposição funcional interna)
    ucs = [
        (5.55, 4.35, "UC01 – Submeter Conteúdo\npara Análise"),
        (5.55, 2.75, "UC02 – Visualizar Predição\n$\\it{Multi\\text{-}Label}$"),
        (5.55, 1.15, "UC03 – Analisar Rastreabilidade\n(Explicabilidade via SHAP)"),
    ]
    for cx, cy, label in ucs:
        ellipse = mpatches.Ellipse(
            (cx, cy),
            width=4.05,
            height=1.02,
            facecolor="#e0f2fe",
            edgecolor="#0369a1",
            linewidth=1.5,
            zorder=3,
        )
        ax.add_patch(ellipse)
        ax.text(
            cx,
            cy,
            label,
            ha="center",
            va="center",
            fontsize=8.5,
            fontweight="bold",
            color="#0c4a6e",
            zorder=4,
        )

    # Associação direta do Ator com UC01 (início da interação) e UC03 (inspeção sob demanda)
    ax.plot([actor_x + 0.42, 3.53], [actor_y + 0.22, 4.35], color="#334155", lw=1.4, zorder=2)
    ax.plot([actor_x + 0.42, 3.53], [actor_y - 0.22, 1.15], color="#334155", lw=1.4, zorder=2)

    # Relação «include» correta em UML 2.5: UC01 (base) - - -> UC02 (incluído obrigatoriamente)
    ax.annotate(
        "",
        xy=(5.55, 3.28),
        xytext=(5.55, 3.83),
        arrowprops=dict(arrowstyle="->", linestyle=(0, (4, 3)), color="#0369a1", lw=1.3),
        zorder=4,
    )
    ax.text(
        5.70,
        3.55,
        "«include»",
        ha="left",
        va="center",
        fontsize=8.0,
        style="italic",
        color="#0369a1",
        zorder=5,
    )

    # Relação «extend» correta em UML 2.5: UC03 (extensão opcional) - - -> UC02 (base estendida)
    ax.annotate(
        "",
        xy=(5.55, 2.22),
        xytext=(5.55, 1.67),
        arrowprops=dict(arrowstyle="->", linestyle=(0, (4, 3)), color="#0369a1", lw=1.3),
        zorder=4,
    )
    ax.text(
        5.70,
        1.95,
        "«extend»",
        ha="left",
        va="center",
        fontsize=8.0,
        style="italic",
        color="#0369a1",
        zorder=5,
    )

    # Nota UML de condição de extensão para UC03
    note_x, note_y, note_w, note_h = 7.80, 1.42, 2.20, 0.96
    fold = 0.18
    note_poly = mpatches.Polygon(
        [
            (note_x, note_y),
            (note_x + note_w, note_y),
            (note_x + note_w, note_y + note_h - fold),
            (note_x + note_w - fold, note_y + note_h),
            (note_x, note_y + note_h),
        ],
        closed=True,
        facecolor="#fffbeb",
        edgecolor="#64748b",
        linewidth=1.0,
        zorder=3,
    )
    ax.add_patch(note_poly)
    ax.plot(
        [note_x + note_w - fold, note_x + note_w - fold, note_x + note_w],
        [note_y + note_h, note_y + note_h - fold, note_y + note_h - fold],
        color="#64748b",
        lw=1.0,
        zorder=4,
    )
    ax.text(
        note_x + note_w / 2,
        note_y + note_h / 2,
        "Condição de extensão:\nmodo explicativo acionado\nou seleção de categoria",
        ha="center",
        va="center",
        fontsize=7.2,
        color="#334155",
        zorder=4,
    )
    ax.plot([6.35, note_x], [1.95, note_y + 0.48], color="#64748b", lw=0.9, linestyle=":", zorder=2)

    _save(fig, "fig_diagrama_casos_uso.png")


def plot_architecture_pipeline() -> None:
    """Gera o Diagrama de Arquitetura e Fluxo de Processamento (Figura 2, Seção 4.3)."""
    fig, ax = plt.subplots(figsize=(9.6, 4.6))
    ax.set_xlim(0, 12.0)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def draw_stage(
        x: float, y: float, w: float, h: float, title: str, body: str,
        bg: str = "#f8fafc", edge: str = "#334155", title_color: str = "#0f172a",
    ) -> None:
        box = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.05,rounding_size=0.10",
            facecolor=bg,
            edgecolor=edge,
            linewidth=1.4,
            zorder=2,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h - 0.28,
            title,
            ha="center",
            va="center",
            fontsize=8.4,
            fontweight="bold",
            color=title_color,
            zorder=3,
        )
        ax.plot(
            [x + 0.14, x + w - 0.14], [y + h - 0.50, y + h - 0.50],
            color=edge, lw=0.7, alpha=0.5, zorder=3,
        )
        ax.text(
            x + w / 2,
            y + (h - 0.52) / 2,
            body,
            ha="center",
            va="center",
            fontsize=7.5,
            color="#1e293b",
            linespacing=1.32,
            zorder=3,
        )

    def arrow(
        x1: float, y1: float, x2: float, y2: float, label: str = "", dashed: bool = False,
    ) -> None:
        style = (0, (4, 3)) if dashed else "-"
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", linestyle=style, color="#1e293b", lw=1.35),
            zorder=4,
        )
        if label:
            mx, my = (x1 + x2) / 2, (y1 + y2) / 2
            ax.text(
                mx, my + 0.15, label, ha="center", va="bottom",
                fontsize=7.2, color="#334155", zorder=5,
            )

    # Linha superior: Fluxo direto de inferência (classificação imediata)
    draw_stage(
        0.25, 3.25, 2.55, 1.90,
        "1. Entrada e Normalização",
        "Texto livre em português\nRemoção de URLs, @menções\n"
        "e marcador RT; preservação\nde caixa, acentos e $\\it{emojis}$",
        bg="#f8fafc", edge="#475569",
    )
    draw_stage(
        3.25, 3.25, 2.55, 1.90,
        "2. Tokenização",
        "Tokenizador WordPiece\ndo BERTimbau-$\\it{base}$\n"
        "Truncamento em 128 $\\it{tokens}$\ne máscara de atenção",
        bg="#f8fafc", edge="#475569",
    )
    draw_stage(
        6.25, 3.25, 2.75, 1.90,
        "3. Codificação e Sigmoides",
        "BERTimbau-$\\it{base}$ (12 camadas)\nVetor [CLS] + camada linear\n"
        "6 saídas independentes ($\\sigma$)\n($\\it{checkpoint}$ semente 42)",
        bg="#e0f2fe", edge="#0369a1", title_color="#0c4a6e",
    )
    draw_stage(
        9.45, 3.25, 2.30, 1.90,
        "4. Decisão Calibrada",
        "Confronto de cada saída\ncom o limiar calibrado\n"
        "por categoria na validação\n(6 probabilidades e rótulos)",
        bg="#e0f2fe", edge="#0369a1", title_color="#0c4a6e",
    )

    arrow(2.83, 4.20, 3.22, 4.20)
    arrow(5.83, 4.20, 6.22, 4.20)
    arrow(9.03, 4.20, 9.42, 4.20)

    # Linha inferior: Ramo post-hoc de explicabilidade (SHAP) e Interface Gradio
    draw_stage(
        0.35, 0.45, 4.85, 1.95,
        "5. Módulo de Explicabilidade $\\it{Post\\text{-}Hoc}$ (SHAP)",
        "$\\it{shap.Explainer}$ com mascarador textual sobre $\\it{log\\text{-}odds}$\n"
        "Orçamento configurável ($\\it{max\\_evals}$, padrão = 300)\n"
        "Soma aditiva dos fragmentos WordPiece por palavra",
        bg="#fef2f2", edge="#b2182b", title_color="#7f1d1d",
    )
    draw_stage(
        6.80, 0.45, 4.95, 1.95,
        "6. Interface Web Interativa (Gradio)",
        "Modo rápido (passagem única) ou modo explicativo\n"
        "Barras de probabilidade + destaque cromático por palavra\n"
        "Aviso permanente: ferramenta de apoio à revisão humana",
        bg="#f0fdf4", edge="#15803d", title_color="#14532d",
    )

    # Setas verticais/diagonais conectando os módulos
    # Do modelo (3) para o SHAP (5) (consultas iterativas sobre log-odds)
    ax.annotate(
        "",
        xy=(4.15, 2.43),
        xytext=(7.10, 3.22),
        arrowprops=dict(arrowstyle="<->", linestyle=(0, (4, 3)), color="#b2182b", lw=1.3),
        zorder=4,
    )
    ax.text(
        5.55,
        2.85,
        "Perturbações e leitura de $\\it{log\\text{-}odds}$ (sob demanda)",
        ha="center",
        va="center",
        fontsize=7.3,
        color="#7f1d1d",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=1.0),
        zorder=5,
    )

    # Da decisão calibrada (4) para a interface Gradio (6)
    ax.annotate(
        "",
        xy=(10.20, 2.43),
        xytext=(10.20, 3.22),
        arrowprops=dict(arrowstyle="->", color="#15803d", lw=1.4),
        zorder=4,
    )
    ax.text(
        10.32, 2.82, "Probabilidades\ne categorias", ha="left", va="center",
        fontsize=7.2, color="#14532d", zorder=5,
    )

    # Do módulo SHAP (5) para a interface Gradio (6)
    arrow(5.23, 1.42, 6.77, 1.42, label="Valores SHAP\npor palavra")

    _save(fig, "fig_arquitetura_pipeline.png")


def run() -> None:
    _configure_style()
    plot_use_case_diagram()
    plot_architecture_pipeline()
    plot_class_distribution()
    plot_training_curves()
    plot_model_comparison()
    plot_f1_by_category()
    plot_faithfulness()
    log.info("Figuras geradas em %s", FIGURE_DIR)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Gera as figuras da monografia em 300 DPI.")
    parser.parse_args(argv)
    setup_logging()
    run()


if __name__ == "__main__":
    main()
