# Corpus ToLD-BR

`ToLD-BR.csv` é uma cópia sem alterações do arquivo publicado por Leite et al. (2020)
em https://github.com/JAugusto97/ToLD-Br (também espelhado em
https://github.com/joaoaleite/ToLD-Br, URL usada por `hatespeech.config.TOLD_URL`).

- **Referência:** LEITE, J. A.; SILVA, D. F.; BONTCHEVA, K.; SCARTON, C. Toxic language
  detection in social media for Brazilian Portuguese: new dataset and multilingual
  analysis. In: AACL-IJCNLP, 2020.
- **Licença do corpus:** Creative Commons Atribuição-CompartilhaIgual 4.0 (CC BY-SA 4.0),
  https://creativecommons.org/licenses/by-sa/4.0/ . Esta licença se aplica apenas a este
  arquivo; o código do repositório está sob a licença MIT (`../LICENSE`).
- **Alterações:** nenhuma. O pré-processamento do trabalho (normalização, binarização,
  partição) é feito em tempo de execução por `hatespeech.data` e não modifica o arquivo.
- **Integridade:** SHA-256 `a905b90d5886b9c80d737aa26c41dd29077155f23b9b857080634a78f8203c90`
  (28.805 linhas, incluindo o cabeçalho; idêntico ao arquivo publicado, conferido em 22/11/2026).
- **Partições:** `data/splits/` não é versionado; é gerado por `python -m hatespeech.data`
  (partição 80/10/10 com `split_seed` 42; código de verificação do teste `bb51364da9b1`).
