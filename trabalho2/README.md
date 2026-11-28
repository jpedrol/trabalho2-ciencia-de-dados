# Previsão do PIB dos municípios da Região Norte (2024)

T326 - Ciência de Dados - Universidade de Fortaleza (Unifor)
Trabalho 2: Aprendizado de Máquina

## 1. Sobre o projeto

Este projeto prevê, para todos os municípios da Região Norte do Brasil:

- o PIB de 2024 (regressão);
- a categoria de crescimento econômico de 2024 (classificação), em cinco classes: forte retração (menor que -5%), retração (de -5% a -1%), estabilidade (de -1% a 1%), crescimento moderado (de 1% a 5%) e forte crescimento (acima de 5%).

Os dados vêm do SIDRA/IBGE, em nível de município, de 2010 a 2023. O trabalho segue duas etapas:

1. Treino com dados até 2022 para prever 2023, comparando com os valores oficiais para avaliar e escolher os modelos.
2. Retreino com dados até 2023 para prever 2024.

O relatório técnico completo, com gráficos e discussão, está em relatorio/relatorio_tecnico.pdf.

## 2. Resultados resumidos

- Regressão (teste em 2023): MAPE de cerca de 9,1% e R² do PIB de cerca de 0,997 para Ridge, Random Forest e Gradient Boosting. A regra de persistência (PIB de 2024 igual ao de 2023) tem MAPE de 14,2%.
- Observação importante: uma regra simples (mediana de crescimento da UF no ano anterior) também chega a MAPE de cerca de 9,1%. Os modelos não superam esse baseline de forma relevante.
- Classificação (teste em 2023): o melhor modelo foi o Gradient Boosting, com F1 macro de 0,24. A classe majoritária sozinha dá 0,18. As classes raras são pouco previsíveis.
- Previsão para 2024: PIB nominal do Norte de cerca de R$ 704 bilhões (+10,7% sobre 2023), com crescimento mediano de cerca de 11,4% por município.

## 3. Estrutura do repositório

```
README.md
requirements.txt
src/
    coleta_dados.py          baixa os dados municipais pela API do SIDRA
    projeto.py               limpeza, painel, variáveis, modelos e métricas
notebooks/
    01_preparacao_eda.ipynb        qualidade dos dados, tratamento e análise exploratória
    02_modelagem_avaliacao.ipynb   modelos e avaliação (treino até 2022, teste em 2023)
    03_previsoes_2024.ipynb        retreino e previsões de 2024
dados_brutos/                CSVs baixados do SIDRA (nível município)
dados_tratados/              dataset tratado e previsões (ver LEIAME_dados.md)
figuras/                     figuras usadas no relatório
relatorio/
    relatorio_tecnico.pdf
    gerar_relatorio.py       gera o PDF a partir dos resultados salvos
```

## 4. Dados utilizados

| Fonte | Tabela SIDRA |
|---|---|
| Produto Interno Bruto dos Municípios | 5938 |
| Estimativas de População | 6579 |
| Censo Demográfico 2022 (população e área) | 4714 |
| Produção Agrícola Municipal (total das lavouras) | 5457 |
| Pesquisa da Pecuária Municipal (rebanhos) | 3939 |
| Pesquisa da Pecuária Municipal (produtos de origem animal) | 74 |
| Pesquisa da Pecuária Municipal (aquicultura) | 3940 |

A Pesquisa Industrial Anual (PIA) e a Pesquisa Anual de Serviços (PAS) não são divulgadas por município e, por isso, não entram nos modelos. Essa decisão está explicada na seção 2 do relatório.

Principais tratamentos aplicados:

- Símbolos do SIDRA: "-" e ".." viram 0, e "..." vira valor ausente.
- Município sem registro na PAM ou na aquicultura: produção igual a 0.
- População de 2010 e 2023: interpolada; a de 2022 vem do Censo.
- Valor adicionado por setor: só existe até 2021, então a estrutura produtiva entra nos modelos com defasagem de 3 anos.

## 5. Instruções de execução

### 5.1 Requisitos

- Python 3.10 ou superior (testado com 3.12 e 3.14).
- Conexão com a internet apenas se for baixar os dados de novo (passo 3 abaixo).

### 5.2 Preparar o ambiente

Abra um terminal na pasta do projeto e execute:

```
python -m venv .venv
```

Ative o ambiente virtual:

- Windows (PowerShell): `.venv\Scripts\Activate.ps1`
- Windows (cmd): `.venv\Scripts\activate.bat`

Instale as bibliotecas:

```
pip install -r requirements.txt
```

### 5.3 Passo 1 (opcional): baixar os dados de novo

Os CSVs já estão em dados_brutos/. Para baixá-los novamente, execute na raiz do projeto:

```
python src/coleta_dados.py
```

O script consulta a API do SIDRA por estado, grava os arquivos em dados_brutos/ e pula os que já existem. Para forçar um novo download, apague o arquivo correspondente antes de rodar.

### 5.4 Passo 2: executar os notebooks, nesta ordem

Abra o Jupyter dentro da pasta notebooks/:

```
cd notebooks
jupyter notebook
```

Execute os notebooks na sequência:

1. 01_preparacao_eda.ipynb: trata os dados, faz a análise exploratória e grava o dataset tratado em dados_tratados/.
2. 02_modelagem_avaliacao.ipynb: treina e avalia os modelos. Leva cerca de 3 minutos por causa da busca de hiperparâmetros. Grava os resultados e os modelos escolhidos em dados_tratados/.
3. 03_previsoes_2024.ipynb: retreina com dados até 2023 e grava as previsões de 2024.

### 5.5 Passo 3 (opcional): gerar o relatório em PDF

Na raiz do projeto, execute:

```
python relatorio/gerar_relatorio.py
```

O PDF é gerado em relatorio/relatorio_tecnico.pdf a partir dos resultados salvos em dados_tratados/ e das figuras em figuras/.

### 5.6 Problemas comuns

- "Python was not found": instale o Python em python.org marcando "Add python.exe to PATH", reinicie o VS Code ou o terminal e use `py` se necessário.
- Erro ao instalar alguma biblioteca com o Python 3.14: instale o Python 3.12 ou 3.13 e repita a instalação.
- CSV com acentos quebrados ou tudo em uma coluna no Excel: use Dados > De Texto/CSV, escolha a origem UTF-8 e o delimitador vírgula.

## 6. Dataset tratado e previsões

Todos os arquivos estão em dados_tratados/, no formato .csv. A descrição das variáveis, das variáveis-alvo e as instruções de download estão em dados_tratados/LEIAME_dados.md.

- previsoes_pib_2024.csv: PIB previsto de 2024 para os 450 municípios, em R$ mil.
- previsoes_categoria_2024.csv: categoria de crescimento prevista para 2024.
- painel_municipal_norte.csv: painel tratado município por ano (2010 a 2023).
- amostras_modelagem_2014_2023.csv: dataset usado no treino e no teste.
- dicionario_variaveis.csv: descrição das variáveis.

## 7. Limitações

- O PIB é a preços correntes, então o crescimento inclui inflação.
- Choques gerais do ano a ser previsto (preços, safra, inflação) são desconhecidos na hora da previsão.
- A série de treino é curta e inclui anos atípicos (2020 e 2021).
- O sinal específico de cada município é fraco: o ganho sobre regras simples é pequeno.
- As categorias menos frequentes (retração, estabilidade, crescimento moderado) têm baixa previsibilidade.
- As previsões são pontuais, sem intervalo de confiança.
