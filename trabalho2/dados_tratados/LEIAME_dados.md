# Dataset tratado e previsões

Todos os arquivos são `.csv` (UTF-8, separador vírgula, ponto decimal).

## Arquivos

| `previsoes_pib_2024.csv` | **Previsões do PIB de 2024** para os 450 municípios |
| `previsoes_categoria_2024.csv` | **Previsões da categoria de crescimento de 2024** |
| `painel_municipal_norte.csv` | Painel tratado município × ano (2010–2023), 6.300 linhas |
| `amostras_modelagem_2014_2023.csv` | Dataset de treino/teste: features em t−1 + alvos (4.500 linhas) |
| `amostras_features_2024.csv` | Features usadas para prever 2024 (450 linhas) |
| `dicionario_variaveis.csv` | Descrição das variáveis explicativas e alvos |
| `resultados_2023_regressao.csv`, `resultados_2023_classificacao.csv` | Métricas no teste de 2023 |
| `previsoes_2023_teste.csv` | Previsões de 2023 (teste) de todos os modelos |
| `importancia_variaveis_regressao.csv`, `modelos_selecionados.json` | Importância por permutação; modelos e hiperparâmetros escolhidos |

## Variáveis-alvo

- **Regressão:** `y_g = ln(PIB_t / PIB_{t−1})` (log-crescimento). O PIB previsto é `PIB_{t−1} · exp(ŷ_g)`, em **R$ mil, preços correntes**.
- **Classificação:** `cat`, categoria do crescimento percentual `g = (PIB_t − PIB_{t−1}) / PIB_{t−1} × 100`:
  forte retração (g < −5), retração (−5 ≤ g < −1), estabilidade (−1 ≤ g ≤ 1), crescimento moderado (1 < g ≤ 5), forte crescimento (g > 5).

## Colunas de `previsoes_pib_2024.csv`

`cod_ibge`, `municipio`, `uf`, `pib_2023_observado_mil_reais`, `pib_2024_previsto_mil_reais` (modelo oficial: Ridge), `crescimento_previsto_pct`, `pib_2024_prev_<modelo>_mil_reais` (Ridge, Random Forest, Gradient Boosting; comparação), `modelo_oficial`.

## Colunas de `previsoes_categoria_2024.csv`

`cod_ibge`, `municipio`, `uf`, `categoria_2023_observada`, `crescimento_previsto_pct`, `categoria_prevista_classificador` (Gradient Boosting; abordagem de classificação), `categoria_prevista_regressao` (faixas aplicadas ao crescimento previsto pelo Ridge), `modelo_classificador`, `modelo_regressao`.

> Use `categoria_prevista_classificador` como previsão de categoria principal; `categoria_prevista_regressao` é a abordagem complementar (tende a prever "Forte crescimento" para quase todos).

## Descrição das variáveis explicativas

Ver `dicionario_variaveis.csv` (nome, descrição, unidade, fonte). Todas usam informação até t−1; a estrutura setorial usa t−3.

## Instruções para download

- **Repositório completo:** `git clone <https://github.com/jpedrol/trabalho2-ciencia-de-dados.git>` e use a pasta `dados_tratados/`.
- **Arquivo individual no GitHub:** abra o arquivo na página do repositório → botão **Raw** → *Salvar como…* (ou botão **Download raw file**).
- **Direto em Python:**
  ```python
  import pandas as pd
  url = "https://raw.githubusercontent.com/<usuario>/<repositorio>/main/dados_tratados/previsoes_pib_2024.csv"
  df = pd.read_csv(url)
  ```
- **Regenerar do zero:** `python src/coleta_dados.py` e os notebooks 01 → 03 (ver README).

## Avisos

PIB nominal (inclui inflação). Dados de 2022–2023 do IBGE podem sofrer revisão. Classes minoritárias de crescimento têm baixa previsibilidade (F1 macro ≈ 0,24 em 2023).
