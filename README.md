# EPNI: injeção empírica de ruído em anamneses clínicas sintéticas

Código e dados da dissertação *Noise-Aware Clinical NLP for Brazilian Portuguese: From an Empirical Noise Taxonomy to Synthetic Training Data* 

O pipeline gera anamneses limpas com um LLM. A EPNI (*Empirical Probabilistic Noise Injection*) injeta nelas as abreviações e os erros de grafia mais frequentes de uma taxonomia construída a partir de prontuários reais, e esse texto treina detectores de ruído. Os detectores são avaliados em anamneses reais anotadas, que não são publicadas.

> Os modelos e o corpus sintético são artefatos de pesquisa. Não passaram por validação clínica e não devem apoiar decisões clínicas nem processar prontuários em produção.

## Conteúdo

| Caminho | O que é |
|---|---|
| `data/clean_synthetic_anamneses_gold_standart.json` | Corpus sintético limpo, gerado com Gemini 2.0 Flash |
| `data/clean_synthetic_anamneses_gold_standart_tokens.json` | Configuração NO-NOISE: o corpus tokenizado, com todos os rótulos CLEAN |
| `data/datasets_experimento_ruido/` | Os 3 controles RANDOM e as 9 configurações EPNI, com `tokens` e `labels` (CLEAN, ABBREV ou TYPO) |
| `data/template_mapeamento_top{10,15,20}.json` | Tabelas de mapeamento entre a forma limpa e a forma ruidosa, nos três níveis de vocabulário |
| `prompt/example_prompt.txt` | Exemplo da estrutura dos prompts de geração |
| `scripts/` | Injeção, controles, treino, avaliação, análises e baseline com LLM |
| `resultados_experimento/` | Métricas por treino, tabela agregada, figuras e resultados do baseline com LLM |
| `modelos_finais/` | Dois checkpoints ajustados (os pesos estão no Git LFS) |

O corpus tem 1.196 anamneses distintas. Os arquivos de treino têm 1.200 documentos porque foram gerados a partir de uma versão do corpus com 4 anamneses repetidas (0,3% dos documentos). Só esses arquivos reproduzem exatamente os dados de treino, porque cada sorteio da injeção depende dos documentos processados antes.

### Scripts

| Script | O que faz |
|---|---|
| `injetar_ruido_ngram.py` | Gera o NO-NOISE e as 9 configurações EPNI (casamento de n-gramas de 4 a 1 token, sem diferenciar caixa) |
| `random_baseline.py` | Gera os 3 controles RANDOM (perturbação de um caractere em palavras com 3 letras ou mais) |
| `fine-tuning.py` | Treina BERTimbau e BioBERTpt nas 13 configurações com 3 sementes e avalia no teste real |
| `reavaliar_word_level.py` | F1 por palavra, dicionários (DICT-Top20 e DICT-Full) e bootstrap pareado |
| `medir_faltantes.py` | Densidade de ruído, teste em minúsculas, partições por vocabulário e partição de desenvolvimento, entre outras análises |
| `llm_baseline.py` | Baseline few-shot com Qwen2.5 7B e 14B, rodando localmente via Ollama |
| `verificar_anotacao.py` e `corrigir_anotacao.py` | Conferência e correção da anotação do teste contra a taxonomia |
| `calcular_cobertura_vocabulario.py` | Cobertura do vocabulário Top-20 no teste |

## Desenho do experimento

- **Configurações de treino (13):** NO-NOISE; RANDOM-10, RANDOM-25 e RANDOM-50, com perturbação aleatória de caracteres; e 9 EPNI, que cruzam o vocabulário (as 10, 15 ou 20 formas mais frequentes de cada classe) com a taxa de injeção (10%, 25% ou 50% das ocorrências elegíveis).
- **Modelos:** BERTimbau (`neuralmind/bert-base-portuguese-cased`) e BioBERTpt (`pucpr/biobertpt-all`), com as sementes 42, 123 e 456, num total de 78 treinos.
- **Treino:** AdamW, taxa de aprendizado de 2e-5, lote de 4, até 10 épocas com paciência de 3 e entropia cruzada ponderada (CLEAN 0,2; TYPO 5,0; ABBREV 15,0).
- **Teste:** 500 anamneses reais, anotadas token a token por um único pesquisador, com a taxonomia da Fase 1 como referência. Um segundo anotador rotulou 1.167 tokens, e o kappa foi de 0,62 em ABBREV e de 0,27 em TYPO.
- **Uso dos dados reais:** nenhuma anamnese real entra no treino nem no early stopping, que usa 20% do próprio conjunto sintético. Das 500 anamneses do teste, 150, sorteadas com semente fixa, servem só para escolher a configuração de referência de cada modelo. As outras 350 conferem a escolha.

## Resultados principais

F1 de abreviação por palavra no teste real, na média de 3 sementes, como na dissertação:

| Método | F1 |
|---|---|
| DICT-Top20 (casamento exato com o vocabulário Top-20) | 0,691 |
| DICT-Full (casamento exato com a taxonomia inteira) | 0,877 |
| Melhor LLM few-shot (Qwen2.5 14B, só a tarefa) | 0,352 |
| EPNI, BERTimbau TOP20-R50 | 0,802 |
| EPNI, BioBERTpt TOP20-R25 | 0,814 |
| EPNI com aumento de caixa (BERTimbau / BioBERTpt) | 0,850 / 0,843 |
| DICT-Full + EPNI (BERTimbau / BioBERTpt) | 0,893 / 0,905 |
| REAL: os mesmos modelos treinados em 1.193 anamneses reais anotadas | 0,943 |

Por subpalavra, as melhores configurações da grade chegam a 0,819 (BERTimbau) e 0,804 (BioBERTpt). Nos erros de grafia, o F1 fica abaixo de 0,10 em todas as configurações EPNI.

**Sobre os arquivos de resultado.** `metricas_completas.json`, `tabela_principal.csv`, `tabela_latex.txt`, as figuras de `resultados_experimento/` e os checkpoints de `modelos_finais/` vêm de uma execução anterior da mesma grade. Os números da dissertação vêm da execução final. Na média das configurações EPNI, as duas execuções diferem em 0,013 no F1 de abreviação, que é a variação entre execuções repetidas descrita na dissertação (o backend MPS do PyTorch não garante resultados idênticos). O arquivo `llm_baseline_results.json` corresponde aos números da dissertação.

## Modelos

| Pasta | Configuração | Semente |
|---|---|---|
| `modelos_finais/BERTimbau_best/checkpoint-960` | TOP20-R50 | 123 |
| `modelos_finais/BioBERTpt_best/checkpoint-480` | TOP20-R25 | 42 |

Os pesos estão no Git LFS. Para baixá-los, instale o Git LFS antes de clonar o repositório ou rode `git lfs pull` depois.

## Como rodar

Os scripts usam caminhos relativos. Rode-os de dentro de `data/`:

```bash
pip install -r requirements.txt
cd data

# 1. Injeção (regenera o NO-NOISE e as 9 EPNI) e controles RANDOM
python ../scripts/injetar_ruido_ngram.py
python ../scripts/random_baseline.py

# 2. Treino e avaliação: 13 configurações x 2 modelos x 3 sementes
python ../scripts/fine-tuning.py

# 3. F1 por palavra, dicionários e bootstrap pareado
python ../scripts/reavaliar_word_level.py --preds-dir resultados_experimento/predicoes --filtro BERTimbau_top20_rate50

# 4. Partição de desenvolvimento (150/350) e outras análises
python ../scripts/medir_faltantes.py split-dev --preds-dir resultados_experimento/predicoes

# 5. Baseline com LLM (Ollama local com qwen2.5:7b e qwen2.5:14b)
python ../scripts/llm_baseline.py
```

- Os passos 2 a 5 precisam de um conjunto de teste anotado, `test_set_real.json`, no mesmo formato dos arquivos de treino (listas `tokens` e `labels`). O teste real não é publicado.
- Os passos 3 e 5 usam os arquivos da taxonomia da Fase 1, `potential_abbreviations.json` e `potential_typos.json`.
- O passo 1 sobrescreve os arquivos publicados. Para reproduzir exatamente os conjuntos de treino, use os arquivos publicados.

## O que não pode ser publicado

O dataset original de 8.411 anamneses, as 500 anamneses do teste e as 1.193 do REAL não são publicados, porque os termos da parceria de pesquisa não permitem redistribuir os registros, mesmo anonimizados. Pelo mesmo motivo, ficam de fora as predições de cada treino no teste, que contêm as palavras dos registros, e os checkpoints do REAL.

## Licenças

O código é distribuído sob a licença MIT. 
