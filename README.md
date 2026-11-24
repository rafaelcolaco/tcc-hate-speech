# Detecção e classificação multi-label de discurso de ódio em português brasileiro

BERTimbau ajustado para classificação multi-label sobre o corpus ToLD-BR, com
explicação por evidência textual via SHAP, avaliação da fidelidade das
explicações e protótipo demonstrativo em Gradio.

Trabalho de Conclusão de Curso de Rafael Alexsander Colaço, Bacharelado em
Ciência da Computação, Instituto Federal Catarinense, Campus Rio do Sul.

## O que o sistema faz

Dado um texto curto em português, o modelo estima uma probabilidade
independente para cada uma de seis categorias (LGBTfobia, obscenidade, insulto,
racismo, misoginia e xenofobia), aplica um limiar calibrado por categoria e,
para as categorias detectadas, aponta os tokens que mais pesaram na decisão.
O protótipo exibe esse destaque sobre o próprio texto.

## Instalação

Requisitos: Python 3.10 ou superior e, para treinar em tempo razoável, uma GPU
NVIDIA. O experimento foi executado numa RTX 3060 de 12 GB.

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu130   # build com CUDA (ou cu126, conforme o driver)
pip install -e .
python -c "import torch; print(torch.cuda.is_available())"
```

`pip install -e ".[dev]"` acrescenta pytest e ruff; `pip install -e ".[smote]"`
instala o imbalanced-learn, usado apenas pela opção `--smote` dos baselines.

O corpus já acompanha o repositório em `data/ToLD-BR.csv`. Caso o arquivo seja
removido, ele é baixado automaticamente na primeira execução do repositório
`joaoaleite/ToLD-Br` (o endereço citado no artigo original, `JAugusto97/ToLD-Br`,
não existe mais).

## Reprodução

```bash
bash scripts/run_all.sh     # dados, baselines, fine-tuning, fidelidade e amostra de explicações
bash scripts/ablacao.sh     # ablações, três sementes, ensembles, significância, consolidação e figuras
python app.py               # protótipo, depois do treinamento
```

Etapa por etapa:

```bash
python -m hatespeech.data --report                          # tabela descritiva do corpus
python -m hatespeech.data --agreement-threshold 1           # partição 80/10/10
python -m hatespeech.baselines --model all                  # TF-IDF + SVM, TF-IDF + LogReg, BiLSTM
python -m hatespeech.train --epochs 5 --batch-size 32       # fine-tuning do BERTimbau
python -m hatespeech.evaluate --run bertimbau_multi-label   # reavaliar um checkpoint no teste
python -m hatespeech.explain --text "texto a analisar"      # explicação pontual
python -m hatespeech.faithfulness --n 120                   # fidelidade das explicações
python -m hatespeech.ensemble --tag bin --runs bertimbau_multi-label bertimbau_seed7 bertimbau_seed2024
python -m hatespeech.significance --run ensemble_bin        # bootstrap pareado contra o TF-IDF + SVM
python -m hatespeech.consolidate                            # comparacao_modelos.csv e estabilidade por semente
python -m hatespeech.lexicon --per-category 20              # léxico global aprendido
python -m hatespeech.figures                                # figuras em artifacts/figuras/
```

As opções de treinamento estão em `python -m hatespeech.train --help`. O
[GUIA_EXECUCAO.md](GUIA_EXECUCAO.md) descreve cada etapa com as saídas
esperadas e os tempos na GPU de referência.

### Sementes, execuções e partições

Duas sementes independentes controlam o experimento. `--split-seed` define a
partição treino/validação/teste (padrão 42) e `--seed` define a inicialização
e o embaralhamento (padrão 42). Variar `--seed` não altera o conjunto de teste,
de modo que o estudo de estabilidade compara modelos sobre as mesmas instâncias.

Cada execução recebe um `--run-name`. Só a principal (`bertimbau_multi-label`,
ou qualquer uma com `--promote true`) grava o checkpoint em `artifacts/model/`,
que é o que o protótipo e o SHAP carregam; as demais vão para
`artifacts/runs/<run_name>/`. Todo relatório registra o `test_hash` da partição
em que foi avaliado, e tanto o ensemble quanto o teste de significância recusam
combinar execuções avaliadas em partições diferentes.

## Estrutura do repositório

```
hatespeech/
  config.py        rótulos, caminhos e hiperparâmetros (classe Config)
  data.py          download, normalização, binarização e partição estratificada
  model.py         Dataset PyTorch e BERTimbau com cabeça sigmoidal
  train.py         laço de fine-tuning, calibração de limiar e early stopping
  evaluate.py      métricas por categoria e agregadas, IC por bootstrap, reavaliação de checkpoints
  baselines.py     TF-IDF + SVM, TF-IDF + regressão logística e BiLSTM
  explain.py       integração com o SHAP (classe HateSpeechExplainer)
  faithfulness.py  comprehensiveness, sufficiency e AOPC
  ensemble.py      média de probabilidades entre execuções
  significance.py  bootstrap pareado contra os baselines
  consolidate.py   tabela comparativa e regra de seleção pré-registrada
  lexicon.py       agregação global dos valores SHAP por palavra
  figures.py       figuras do capítulo de resultados
app.py             protótipo Gradio
scripts/           run_all.sh e ablacao.sh
tests/             testes unitários e de regressão dos relatórios
data/ToLD-BR.csv   corpus ToLD-BR (cópia da versão publicada pelos autores)
data/README.md     licença CC BY-SA 4.0, atribuição e SHA-256 do corpus
artifacts/         gerado pelos scripts, não versionado (reports/, figuras/, model/, runs/)
```

## Corpus, pesos e resultados

- **Corpus.** `data/ToLD-BR.csv` acompanha o repositório: é uma cópia byte a byte
  do arquivo publicado por Leite et al. (2020), sob licença CC BY-SA 4.0, com
  atribuição e SHA-256 em `data/README.md`. Se o arquivo faltar, `hatespeech.data`
  o baixa da URL de origem.
- **Resultados.** `artifacts/` não é versionado. As tabelas, as probabilidades e as
  figuras são regeradas por `scripts/run_all.sh` e `scripts/ablacao.sh` (as
  figuras, por `python -m hatespeech.figures`).
- **Pesos.** O checkpoint principal (semente 42, cerca de 417 MiB / 437 MB; pacote
  compactado de 386 MiB / 404 MB) excede o limite de 100 MiB do GitHub por arquivo e não
  está no histórico. Ele está disponível na Release
  [v1.0.0](https://github.com/rafaelcolaco/tcc-hate-speech/releases/tag/v1.0.0)
  deste repositório (`bertimbau-multi-label-seed42.tar.gz` e arquivo `.sha256`)
  e deve ser descompactado em `artifacts/model/`:

  ```bash
  sha256sum -c bertimbau-multi-label-seed42.tar.gz.sha256
  mkdir -p artifacts/model
  tar -xzf bertimbau-multi-label-seed42.tar.gz -C artifacts/model
  ```

  Alternativamente, `python -m hatespeech.train` o treina de novo. Sem esses
  pesos, o protótipo (`app.py`) não executa.

## Decisões metodológicas

**Limiar de concordância entre anotadores.** O ToLD-BR registra, por
categoria, quantos dos três anotadores a marcaram. A distribuição sobre as
21.000 linhas do corpus é a seguinte:

| Categoria | >= 1 anotador | >= 2 anotadores | = 3 anotadores | Razão neg/pos (>= 2) |
|---|---:|---:|---:|---:|
| Obscenidade | 6.652 | 2.403 | 612 | 7,7 |
| Insulto | 4.385 | 1.869 | 517 | 10,2 |
| LGBTfobia | 344 | 176 | 74 | 118,3 |
| Misoginia | 463 | 133 | 29 | 156,9 |
| Xenofobia | 151 | 42 | 15 | 499,0 |
| Racismo | 138 | 33 | 6 | 635,4 |

Com a regra de maioria simples (>= 2), a partição 80/10/10 deixa racismo com
26 exemplos de treino, 3 de validação e 3 de teste, e o F1 dessa categoria passa
a depender de um único acerto. Com limiar >= 1 o teste tem 14 positivos de
racismo e 15 de xenofobia: ainda pouco, mas suficiente para estimar um intervalo
de confiança. O limiar >= 1 é a configuração principal e o >= 2 é tratado como
análise de sensibilidade (`--agreement-threshold`), o que troca precisão da
rotulagem por viabilidade estatística nas categorias raras.

**Deduplicação antes da partição.** O corpus tem 187 textos repetidos, 376
após a normalização. A remoção acontece antes da divisão treino/teste, para que
o mesmo tweet não apareça dos dois lados e infle as métricas por vazamento.

**Estratificação multi-label.** `train_test_split(stratify=...)` só estratifica
sobre um vetor de classes. A partição usa a estratificação iterativa de Sechidis
et al. (2011), que preserva a prevalência de cada categoria nas três partições.

**Desbalanceamento: BCE ponderada, não SMOTE.** O SMOTE interpola vetores
contínuos de atributos, o que faz sentido sobre a matriz TF-IDF e está
disponível nos baselines. Não faz sentido sobre o BERTimbau: não há texto
correspondente à média de dois vetores de tokens, e sintetizar no espaço de
embeddings contextuais inviabilizaria a explicação por token. O modelo proposto
usa `pos_weight` na binary cross-entropy. O peso natural (n_neg/n_pos) passa de
150 para racismo e xenofobia na partição de treino, o que produz recall alto com
precisão próxima de zero; por padrão o peso é limitado a 50 (`--pos-weight-cap`),
e o modo `sqrt` está disponível como compressão alternativa. A comparação entre
os três modos está em `scripts/ablacao.sh`.

**Limiar de decisão calibrado.** Com classes raras a rede aprende a emitir
probabilidades baixas, e poucas predições positivas passam de 0,5. O limiar é
calibrado por categoria no conjunto de validação, maximizando o F1, e fica salvo
junto do checkpoint. O histórico de treinamento registra o F1-macro com limiar
fixo e com limiar calibrado.

**Average Precision (AP) como métrica de ranqueamento.** Para racismo, o
TF-IDF + LogReg alcança AUC-ROC de 0,871 com F1 de 0,25 e AP de 0,28. Com 0,7 %
de positivos, a AUC-ROC é dominada pelos verdadeiros negativos. As duas são
calculadas, mas a AP (`average_precision_score`, referida nos relatórios como
`pr_auc` / AUC-PR) é a métrica de ranqueamento reportada como principal.

**Intervalos de confiança.** Todo F1 por categoria vem acompanhado de um
intervalo de 95 % por bootstrap (1.000 reamostragens). Nos baselines, o
intervalo de racismo tem largura próxima de 0,48, contra 0,05 em obscenidade.

## Resultados

Partição principal (`test_hash` bb51364da9b1): limiar >= 1, `split_seed` 42,
16.499 / 2.062 / 2.063 instâncias. Todas as linhas foram avaliadas no mesmo
conjunto de teste.

| Modelo | F1-macro | F1-micro | AUC-ROC macro | AP macro | Hamming loss |
|---|---:|---:|---:|---:|---:|
| BiLSTM | 0,4178 | 0,6288 | 0,8054 | 0,4044 | 0,0803 |
| TF-IDF + LogReg | 0,4656 | 0,6481 | 0,8648 | 0,4804 | 0,0766 |
| TF-IDF + SVM | 0,4952 | 0,6444 | 0,8590 | 0,4708 | 0,0723 |
| BERTimbau, semente 42 (`artifacts/model/`) | 0,5403 | 0,6844 | 0,8759 | 0,5480 | 0,0746 |
| BERTimbau, semente 7 | 0,5731 | 0,6920 | 0,9092 | 0,5901 | 0,0694 |
| BERTimbau, semente 2024 | 0,5544 | 0,6902 | 0,8846 | 0,5656 | 0,0737 |
| BERTimbau, média de 3 sementes | 0,556 ± 0,016 | 0,6889 | 0,8899 | 0,5679 | 0,0725 |
| **Ensemble das 3 sementes** | **0,5636** | 0,6942 | 0,9076 | 0,5812 | 0,0699 |

Bootstrap pareado contra o TF-IDF + SVM (2.000 reamostragens, sem correção
para comparações múltiplas): a semente 42 fica +0,0451 acima (IC 95 %
[-0,0141; +0,1057], fração *bootstrap* ≤ 0 = 0,0625; 0,063 no TCC), a semente 7
alcança +0,0778 (IC [+0,0153; +0,1414], 0,0045), a semente 2024 obtém +0,0592
(IC [+0,0020; +0,1161], 0,0190) e o ensemble — análise exploratória definida
após a observação da variância entre sementes — atinge +0,0684 (IC [+0,0106;
+0,1282], 0,0080). Sob o limiar ajustado de 0,0125 (0,05 / 4), mantêm-se o
ensemble e a semente 7. O protótipo e as avaliações SHAP/fidelidade usam o
checkpoint principal da semente 42 por latência de inferência.

F1 por categoria do checkpoint principal, com IC 95 %: obscenidade 0,722
[0,698; 0,745], insulto 0,680 [0,645; 0,712], LGBTfobia 0,578 [0,442; 0,696],
misoginia 0,594 [0,472; 0,699], racismo 0,538 [0,273; 0,750] e xenofobia 0,129
[0,026; 0,242].

Leite et al. (2020) reportam F1-macro de 76 % na tarefa binária (tóxico ou
não), que não é comparável ao F1-macro multi-label deste trabalho.

### Fidelidade das explicações

`hatespeech.faithfulness` implementa o protocolo de remoção e re-predição de
Carvalho, Gonçalo Oliveira e Silva (2026), com as medidas de DeYoung et al.
(2020): *comprehensiveness* (queda da probabilidade ao remover os k % tokens de
maior valor SHAP), *sufficiency* (queda ao manter só esses tokens) e AOPC (média
da comprehensiveness sobre k = 5 %, 10 %, 20 % e 50 %). A mesma remoção com
tokens sorteados serve de baseline: sem ela só é possível afirmar que a
explicação é plausível, não que é fiel, distinção que Salles, Vargas e
Benevenuto (2025) apontam como não garantida em métodos pós-hoc.

| Categoria | AOPC (SHAP) | AOPC (aleatório) | Ganho |
|---|---:|---:|---:|
| LGBTfobia | 0,780 | 0,267 | 0,513 |
| Misoginia | 0,654 | 0,142 | 0,512 |
| Obscenidade | 0,607 | 0,106 | 0,501 |
| Insulto | 0,574 | 0,118 | 0,455 |
| Racismo | 0,470 | 0,064 | 0,406 |
| Xenofobia | 0,125 | -0,038 | 0,164 |

## Limitações

- Racismo e xenofobia têm suporte insuficiente para conclusões fortes em
  qualquer limiar de concordância; xenofobia, em particular, não atingiu
  desempenho útil em nenhuma configuração na partição principal (`bb51364da9b1`,
  F1 < 0,27 e AP < 0,17; a ablação com limiar >= 2, em partição própria com
  4 positivos no teste, registra F1 de 0,333 sem estabilidade estatística).
- O corpus é de tweets de 2019 e 2020. Gírias e eufemismos de discurso de ódio
  mudam rápido, e o desempenho em texto atual tende a ser inferior ao medido.
- O SHAP atribui importância a tokens, não a intenções. Um destaque sobre um
  termo pejorativo não distingue uso agressivo de menção, citação ou uso
  reapropriado pela própria comunidade visada.
- O sistema é uma ferramenta de triagem com revisão humana obrigatória, e o
  protótipo exibe esse aviso na interface.

## Testes

```bash
pytest
ruff check .
```

`tests/test_reports_regression.py` recomputa os relatórios de cada execução a
partir das probabilidades e limiares salvos em `artifacts/reports/` e falha se
qualquer número mudar. Como `artifacts/` não é versionado, num clone novo esses
testes só têm o que verificar depois de rodar `scripts/run_all.sh` e
`scripts/ablacao.sh`.

## Ambiente em que os resultados foram gerados

Python 3.12.14, PyTorch 2.13.0, Transformers 4.57.6, SHAP 0.52.0,
scikit-learn 1.9.0, pandas 3.0.5, NumPy 2.2.6, iterative-stratification 0.1.9,
Gradio 6.17.3; CachyOS (Arch Linux) com RTX 3060 de 12 GB.

## Referências

- CARVALHO, I.; GONÇALO OLIVEIRA, H.; SILVA, C. Unsupervised evaluation of explanations for hate speech classification in Portuguese. In: PROPOR 2026, Salvador. Proceedings [...]. Stroudsburg: ACL, 2026. v. 1, p. 780-789.
- DEYOUNG, J. et al. ERASER: a benchmark to evaluate rationalized NLP models. ACL, 2020.
- LEITE, J. A. et al. Toxic language detection in social media for Brazilian Portuguese: new dataset and multilingual analysis. AACL-IJCNLP, 2020.
- LUNDBERG, S. M.; LEE, S.-I. A unified approach to interpreting model predictions. NeurIPS, 2017.
- SALLES, I.; VARGAS, F.; BENEVENUTO, F. HateBRXplain: a benchmark dataset with human-annotated rationales for explainable hate speech detection in Brazilian Portuguese. In: COLING 2025, Abu Dhabi. Proceedings [...]. Stroudsburg: ACL, 2025. p. 6659-6669.
- SECHIDIS, K.; TSOUMAKAS, G.; VLAHAVAS, I. On the stratification of multi-label data. ECML PKDD, 2011.
- SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: pretrained BERT models for Brazilian Portuguese. BRACIS, 2020.

## Licença

O código está sob a licença MIT (`LICENSE`). O corpus ToLD-BR, em `data/`, tem
licença própria (CC BY-SA 4.0) e deve ser citado como Leite et al. (2020); a
licença MIT não se aplica a ele (ver `data/README.md`). Os pesos do modelo
(cerca de 417 MiB / 437 MB) ficam fora do histórico do git e acompanham uma Release.
