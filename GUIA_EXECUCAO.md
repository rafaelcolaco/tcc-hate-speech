# Guia de execução

Roteiro para reproduzir o experimento do zero, com o comando de cada etapa, a
saída esperada e o tempo aproximado. Ambiente de referência: CachyOS (base
Arch) com uma RTX 3060 de 12 GB e Python 3.12.

| Etapa | O que faz | Tempo aproximado |
|---|---|---|
| 1 | Ambiente virtual e dependências | 15 a 25 min (download do PyTorch) |
| 2 | Tabela descritiva do corpus | 1 min |
| 3 | Partição estratificada | 1 min |
| 4 | Baselines | 15 a 30 min |
| 5 | Fine-tuning do BERTimbau | 15 min |
| 6 | Explicações SHAP | 5 a 10 min |
| 7 | Avaliação de fidelidade | 15 a 40 min |
| 8 | Protótipo Gradio | 2 min |
| 9 | Ablações, sementes, ensembles e significância | 2h20 |

`bash scripts/run_all.sh` executa as etapas 2 a 7 em sequência;
`bash scripts/ablacao.sh` executa a etapa 9. O restante deste guia descreve
cada etapa separadamente.

## 1. Ambiente

Confirme o driver da GPU com `nvidia-smi`. No Arch e derivados, se o comando não
existir: `sudo pacman -S nvidia-open-dkms nvidia-utils` e reinicie.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu130
pip install -e ".[dev]"
```

O ambiente virtual é obrigatório no Arch (PEP 668). Verifique que o PyTorch
enxerga a GPU antes de continuar, para não descobrir no meio do treinamento
que ele está rodando em CPU:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

A saída esperada é algo como `2.13.0+cu130 True NVIDIA GeForce RTX 3060`. Se
aparecer `False`, desinstale (`pip uninstall -y torch`) e reinstale pelo índice
CUDA acima.

## 2. Tabela descritiva do corpus

```bash
python -m hatespeech.data --report
```

O corpus acompanha o repositório em `data/ToLD-BR.csv` (2,3 MB); se o arquivo
faltar, ele é baixado da URL de origem. A tabela impressa serve de verificação de
integridade do corpus:

```
categoria     coluna  >=1 anotador  >=2 anotadores  =3 anotadores
Obscenidade  obscene          6652            2403            612
Insulto       insult          4385            1869            517
LGBTfobia homophobia           344             176             74
Misoginia   misogyny           463             133             29
Xenofobia xenophobia           151              42             15
Racismo       racism           138              33              6
```

O arquivo vai para `artifacts/reports/distribuicao_corpus.csv`.

## 3. Partição estratificada

```bash
python -m hatespeech.data --agreement-threshold 1 --split-seed 42
```

Saída esperada:

```
Duplicatas removidas: 376
21000 linhas brutas -> 20624 após limpeza (limiar de concordância >= 1)
Partições salvas em data/splits (test_hash=bb51364da9b1)
train n= 16499 positivos={'LGBTfobia': 271, 'Obscenidade': 5230, 'Insulto': 3430, 'Racismo': 107, ...}
  val n=  2062 positivos={'LGBTfobia': 34, 'Obscenidade': 653, 'Insulto': 428, 'Racismo': 13, ...}
 test n=  2063 positivos={'LGBTfobia': 34, 'Obscenidade': 654, 'Insulto': 429, 'Racismo': 14, ...}
```

Os arquivos ficam em `data/splits/`, junto com um `meta.json` que registra
semente, limiar e o `test_hash` da partição. O `test_hash` `bb51364da9b1`
identifica a partição principal: todos os relatórios gerados a partir dela
carregam esse valor, e as etapas seguintes recusam misturar partições.

Para a análise de sensibilidade com maioria simples, gere a partição com
`--agreement-threshold 2` (racismo fica com 26 exemplos de treino e 3 de
teste), treine com a mesma opção e depois regenere a partição principal.
O `scripts/ablacao.sh` faz isso por último e restaura a partição ao final.

## 4. Baselines

```bash
python -m hatespeech.baselines --model all
```

Executa TF-IDF + SVM, TF-IDF + regressão logística e BiLSTM. Os dois primeiros
rodam em CPU e são a parte demorada; a BiLSTM usa a GPU e leva poucos minutos.
Valores de referência na partição principal:

| Modelo | F1-macro | F1-micro | AP macro |
|---|---:|---:|---:|
| BiLSTM | 0,4178 | 0,6288 | 0,4044 |
| TF-IDF + LogReg | 0,4656 | 0,6481 | 0,4804 |
| TF-IDF + SVM | 0,4952 | 0,6444 | 0,4708 |

Diferenças na terceira casa decimal são normais (o LinearSVC tem componentes
não determinísticos); diferenças grandes indicam partição diferente. A variante
com SMOTE, que só se aplica ao baseline esparso, é `--model logreg --smote` e
exige `pip install -e ".[smote]"`.

## 5. Fine-tuning do BERTimbau

```bash
python -m hatespeech.train --agreement-threshold 1 --epochs 5 --batch-size 32
```

Na primeira execução o modelo `neuralmind/bert-base-portuguese-cased` (cerca de
440 MB) é baixado para `~/.cache/huggingface`. Com `batch_size=32`,
`max_length=128` e precisão mista, a VRAM ocupada fica entre 5 e 6 GB. No modo
determinístico (padrão) cada época leva cerca de 150 s; com
`--deterministic false` cai para cerca de 90 s, mas execuções de mesma semente
deixam de ser idênticas ao nível do bit.

No início da saída:

```
GPU: NVIDIA GeForce RTX 3060
pos_weight por categoria: LGBTfobia=50.0, Obscenidade=2.2, Insulto=3.8, Racismo=50.0, Misoginia=44.1, Xenofobia=50.0
```

Os pesos em 50 são os que bateram no teto (`--pos-weight-cap`). A cada época o
script imprime um registro com a perda de treinamento, o F1-macro de validação
com limiar 0,5 e com limiar calibrado, e a AP (AUC-PR) de validação. O melhor
checkpoint segundo o F1-macro calibrado é salvo automaticamente, e o
treinamento para se duas épocas seguidas não melhorarem.

Referência da execução principal (semente 42):

```
epoca,loss_treino,f1_macro_val_0.5,f1_macro_val_calibrado,pr_auc_macro_val
1,0.8635,0.3822,0.4525,0.4177
2,0.5788,0.4387,0.5401,0.4828
3,0.4147,0.5128,0.5462,0.5055
4,0.3160,0.5055,0.5574,0.5222
5,0.2686,0.5133,0.5500,0.5217
```

Ao final o melhor checkpoint é avaliado no teste e o script imprime o
desempenho por categoria, as métricas agregadas e os intervalos de confiança.
O conjunto de teste deve ser olhado uma única vez, ao final: hiperparâmetros
se ajustam pela validação.

Arquivos gerados pela execução principal:

```
artifacts/model/model.pt                                 pesos do melhor checkpoint
artifacts/model/thresholds.json                          limiar calibrado por categoria
artifacts/model/config.json                              configuração, test_hash e melhor época
artifacts/reports/historico_bertimbau_multi-label.csv    curva de treinamento
artifacts/reports/bertimbau_multi-label_*.{csv,json}     relatórios no teste
artifacts/reports/{val,test}_probs_bertimbau_multi-label.npy   probabilidades (ensemble e significância)
```

Para reavaliar um checkpoint já treinado sem treinar de novo:

```bash
python -m hatespeech.evaluate --run bertimbau_multi-label
```

## 6. Explicações SHAP

Teste primeiro um texto isolado:

```bash
python -m hatespeech.explain --text "coloque aqui uma frase do conjunto de teste"
```

A saída traz a probabilidade de cada categoria, quais passaram do limiar e os
tokens de maior contribuição para cada categoria detectada. Depois gere a
amostra para análise qualitativa:

```bash
python -m hatespeech.explain --sample 30
```

Isso produz `artifacts/reports/amostra_explicacoes.csv` com exemplos positivos
do teste e os cinco tokens de maior valor SHAP por categoria detectada. O
léxico global, que agrega os valores SHAP por palavra sobre muitos exemplos,
sai de:

```bash
python -m hatespeech.lexicon --per-category 20
```

## 7. Avaliação de fidelidade

```bash
python -m hatespeech.faithfulness --n 120
```

É a etapa mais lenta: cada explicação exige centenas de passagens pelo modelo,
seguidas de novas predições sobre os textos perturbados. Para um teste rápido,
`--n 12`. O bloco final da saída é o que interessa:

```
=== AOPC (média sobre k): SHAP vs remoção aleatória ===
             AOPC_SHAP  AOPC_aleatorio   ganho
Insulto         0.5735          0.1182  0.4553
LGBTfobia       0.7800          0.2670  0.5130
...
```

`comprehensiveness` alta significa que remover os tokens apontados pelo SHAP
derruba a predição; `sufficiency` próxima de zero significa que só esses tokens
já sustentam a predição; `ganho` positivo sobre a remoção aleatória é o que
permite falar em fidelidade. Se alguma categoria vier com ganho nulo ou
negativo, o script avisa. Saídas em `fidelidade_bruto.csv`,
`fidelidade_resumo.csv` e `fidelidade_aopc.csv`.

## 8. Protótipo

```bash
python app.py            # http://127.0.0.1:7860
python app.py --share    # link público temporário (72 h)
```

"Classificar" devolve só as probabilidades e é imediato. "Classificar e
explicar" calcula o SHAP e leva alguns segundos, proporcionalmente ao valor de
`max_evals` escolhido no controle deslizante.

## 9. Ablações, sementes, ensembles e significância

```bash
bash scripts/ablacao.sh
```

Executa, sempre na partição principal: `pos_weight` desligado e em modo
`sqrt`; três sementes com rótulos binários e três com rótulos suaves; a
configuração principal; os dois ensembles; o teste de significância de cada
execução contra o TF-IDF + SVM; a sensibilidade ao limiar 2; a consolidação e
as figuras. Cada execução tem um `--run-name` e grava seu checkpoint em
`artifacts/runs/<run_name>/`, sem tocar em `artifacts/model/`. Os passos
individuais, para rodar à parte:

```bash
python -m hatespeech.train --run-name bertimbau_seed7 --seed 7 --epochs 5
python -m hatespeech.ensemble --tag bin --runs bertimbau_multi-label bertimbau_seed7 bertimbau_seed2024
python -m hatespeech.significance --run ensemble_bin
python -m hatespeech.consolidate
python -m hatespeech.figures
```

`consolidate` reúne todos os `*_agregado.json` em `comparacao_modelos.csv`,
imprime média e desvio por semente e aplica a regra de seleção pré-registrada
entre rótulos binários e suaves.

## Problemas comuns

**`CUDA out of memory`.** Reduza o lote e compense com acumulação de gradiente,
que mantém o tamanho efetivo: `--batch-size 16 --grad-accum-steps 2`. Se
persistir, `--max-length 96`.

**Erro ao instalar `shap` mencionando `numba`.** O numba demora a suportar
versões novas do Python. Crie o ambiente com Python 3.12
(`python3.12 -m venv .venv`).

**Download do BERTimbau lento ou falhando.** Baixe uma vez e trabalhe offline:

```bash
python -c "from transformers import AutoModel, AutoTokenizer; n='neuralmind/bert-base-portuguese-cased'; AutoModel.from_pretrained(n); AutoTokenizer.from_pretrained(n)"
export HF_HUB_OFFLINE=1
```

**Época levando dezenas de minutos.** O treinamento está em CPU; volte à
etapa 1.

**`ModuleNotFoundError: hatespeech`.** O pacote não foi instalado no ambiente
ativo. Rode `pip install -e .` com o `.venv` ativado.

**Ensemble ou significância recusando uma execução.** O `test_hash` da
execução difere do da partição em disco. Regenere a partição principal
(`python -m hatespeech.data --agreement-threshold 1 --split-seed 42`) ou
retreine a execução.

## Arquivos gerados

| Arquivo em `artifacts/reports/` | Conteúdo |
|---|---|
| `distribuicao_corpus.csv` | contagem de positivos por categoria e limiar de concordância |
| `historico_<run>.csv` | perda e F1 de validação por época |
| `<run>_por_categoria.csv` | precisão, recall, F1, AUC-ROC e AP (`pr_auc`) por categoria no teste |
| `<run>_ic_bootstrap.csv` | F1 por categoria com intervalo de confiança de 95 % |
| `<run>_agregado.json` | métricas agregadas, `test_hash`, semente e melhor época |
| `comparacao_modelos.csv` | todas as execuções lado a lado |
| `significancia_vs_svm*.{csv,json}` | bootstrap pareado contra o TF-IDF + SVM |
| `amostra_explicacoes.csv` | tokens de maior valor SHAP em exemplos do teste |
| `lexico_global_shap.csv` | palavras de maior contribuição média por categoria |
| `fidelidade_*.csv` | comprehensiveness, sufficiency e AOPC |

As figuras correspondentes ficam em `artifacts/figuras/`.
