"""Protótipo demonstrativo em Gradio.

Recebe um texto livre, classifica-o nas seis categorias com probabilidade
independente por categoria, calcula as contribuições SHAP por palavra e destaca
no próprio texto os trechos que sustentam a decisão.

Uso:
    python app.py
    python app.py --share      # link público temporário
"""

import argparse
from functools import lru_cache

import gradio as gr

from hatespeech.config import LABELS, LABELS_PT, MODEL_DIR, label_key
from hatespeech.explain import HateSpeechExplainer, normalize_for_display

AUTO = "Automático"
EMPTY_INPUT = "Insira um texto para analisar."

DISCLAIMER = """
**Ferramenta de apoio, não de decisão.** As classificações são probabilísticas e
podem conter erros, sobretudo nas categorias com poucos exemplos de treinamento
(racismo e xenofobia). Os destaques indicam o que pesou na saída do modelo, o que
não equivale a uma justificativa jurídica ou editorial. Toda decisão de moderação
deve passar por revisão humana.
"""

EXAMPLES = [
    ["Bom dia, alguém sabe se a prova de amanhã foi adiada?"],
    ["Esse time joga muito mal, foi a pior partida do campeonato."],
    ["Você não entende nada do assunto, para de falar besteira."],
]


@lru_cache(maxsize=1)
def get_explainer() -> HateSpeechExplainer:
    return HateSpeechExplainer(MODEL_DIR)


def _detected_message(detected: list[str]) -> str:
    if detected:
        return "Categorias acima do limiar: **" + ", ".join(detected) + "**"
    return "Nenhuma categoria de toxicidade ultrapassou o limiar calibrado."


def classify_only(text: str):
    if not text or not text.strip():
        return {}, EMPTY_INPUT
    result = get_explainer().classify(text)
    return result["probabilities"], _detected_message(result["detected"])


def classify_and_explain(text: str, category: str, max_evals: int):
    """Classifica e devolve o texto com destaque por palavra para uma categoria."""
    if not text or not text.strip():
        return {}, EMPTY_INPUT, []

    explainer = get_explainer()
    result = explainer.classify(text)
    probabilities = result["probabilities"]

    if category == AUTO:
        # A categoria mais provável entre as detectadas; sem detecção, a mais provável de todas.
        candidates = result["detected"] or list(probabilities)
        category = max(candidates, key=probabilities.get)

    explanation = explainer.explain(text, max_evals=int(max_evals))
    scores = normalize_for_display(explanation["values"][:, LABELS.index(label_key(category))])
    highlighted = list(zip(explanation["tokens"], scores, strict=True))

    prob_pt = f"{probabilities[category]:.3f}".replace(".", ",")
    message = (
        f"{_detected_message(result['detected'])}\n\n"
        f"Destaque exibido para **{category}** (probabilidade {prob_pt}). "
        "Vermelho indica contribuição a favor da categoria, azul contra."
    )
    return probabilities, message, highlighted


def build_interface() -> gr.Blocks:
    categories = [AUTO] + [LABELS_PT[label] for label in LABELS]

    with gr.Blocks(title="Detecção de discurso de ódio com explicabilidade") as demo:
        gr.Markdown(
            "# Detecção e classificação multi-label de discurso de ódio\n"
            "BERTimbau com explicação por evidência textual via SHAP.\n\n"
            "Trabalho de Conclusão de Curso, Bacharelado em Ciência da Computação, "
            "Instituto Federal Catarinense, Campus Rio do Sul."
        )
        gr.Markdown(DISCLAIMER)

        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(label="Texto em português brasileiro", lines=5,
                                  placeholder="Cole aqui o conteúdo a ser analisado")
                with gr.Row():
                    category = gr.Dropdown(categories, value=AUTO,
                                           label="Categoria para o destaque")
                    max_evals = gr.Slider(100, 1000, value=300, step=50,
                                          label="Orçamento do SHAP (max_evals)",
                                          info="Valores maiores dão explicações mais "
                                               "estáveis e resposta mais lenta")
                with gr.Row():
                    classify_button = gr.Button("Classificar", variant="secondary")
                    explain_button = gr.Button("Classificar e explicar", variant="primary")
                gr.Examples(EXAMPLES, inputs=text)

            with gr.Column(scale=2):
                probabilities = gr.Label(label="Probabilidade por categoria",
                                         num_top_classes=len(LABELS))
                message = gr.Markdown(elem_id="pred-message")

        highlighted = gr.HighlightedText(label="Evidência textual (valores SHAP por palavra)",
                                         combine_adjacent=False, show_legend=True,
                                         color_map=None, elem_id="shap-highlighted")

        classify_button.click(classify_only, inputs=text, outputs=[probabilities, message])
        explain_button.click(classify_and_explain, inputs=[text, category, max_evals],
                             outputs=[probabilities, message, highlighted])

    return demo


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Protótipo Gradio do classificador.")
    parser.add_argument("--share", action="store_true", help="gerar link público temporário")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args(argv)

    print("Carregando o modelo...")
    get_explainer()
    build_interface().launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
