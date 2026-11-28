"""
gerar_relatorio.py
Gera relatorio/relatorio_tecnico.pdf a partir dos resultados salvos em
dados_tratados/ e das figuras em figuras/.   Uso (na raiz do projeto):
    python relatorio/gerar_relatorio.py
Requisitos: reportlab, pandas, scikit-learn
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                SimpleDocTemplate, Spacer, Table, TableStyle)
from sklearn.metrics import classification_report

RAIZ = Path(__file__).resolve().parents[1]
sys.path.append(str(RAIZ / "src"))
import projeto as p  # noqa: E402

FONTES = [Path("/usr/share/fonts/truetype/liberation"),
          Path("C:/Windows/Fonts")]
F, FB, FI = "Helvetica", "Helvetica-Bold", "Helvetica-Oblique"
for d in FONTES:
    if (d / "LiberationSans-Regular.ttf").exists():
        pdfmetrics.registerFont(TTFont("LS", str(d / "LiberationSans-Regular.ttf")))
        pdfmetrics.registerFont(TTFont("LS-B", str(d / "LiberationSans-Bold.ttf")))
        pdfmetrics.registerFont(TTFont("LS-I", str(d / "LiberationSans-Italic.ttf")))
        F, FB, FI = "LS", "LS-B", "LS-I"
        break
    if (d / "arial.ttf").exists():
        pdfmetrics.registerFont(TTFont("LS", str(d / "arial.ttf")))
        pdfmetrics.registerFont(TTFont("LS-B", str(d / "arialbd.ttf")))
        pdfmetrics.registerFont(TTFont("LS-I", str(d / "ariali.ttf")))
        F, FB, FI = "LS", "LS-B", "LS-I"
        break

AZUL = colors.HexColor("#1f4e8c")
CINZA = colors.HexColor("#f2f4f7")

st_corpo = ParagraphStyle("corpo", fontName=F, fontSize=9.6, leading=13.2, alignment=TA_JUSTIFY, spaceAfter=5)
st_h1 = ParagraphStyle("h1", fontName=FB, fontSize=13, leading=16, textColor=AZUL, spaceBefore=10, spaceAfter=5, keepWithNext=1)
st_h2 = ParagraphStyle("h2", fontName=FB, fontSize=10.6, leading=13, textColor=AZUL, spaceBefore=6, spaceAfter=3, keepWithNext=1)
st_leg = ParagraphStyle("leg", fontName=FI, fontSize=8.4, leading=10.5, alignment=TA_CENTER, spaceAfter=7, textColor=colors.HexColor("#333333"))
st_cel = ParagraphStyle("cel", fontName=F, fontSize=8.2, leading=10)
st_celb = ParagraphStyle("celb", fontName=FB, fontSize=8.2, leading=10, textColor=colors.white)
st_tit = ParagraphStyle("tit", fontName=FB, fontSize=17, leading=21, alignment=TA_CENTER, textColor=AZUL, spaceAfter=4)
st_sub = ParagraphStyle("sub", fontName=F, fontSize=10.5, leading=14, alignment=TA_CENTER, spaceAfter=2)
st_bul = ParagraphStyle("bul", parent=st_corpo, leftIndent=12, bulletIndent=2, spaceAfter=2.5)


def n(x, d=1):
    """Número no formato brasileiro."""
    return f"{x:,.{d}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def P_(t, s=st_corpo):
    return Paragraph(t, s)


def bullets(itens):
    return [Paragraph(t, st_bul, bulletText="•") for t in itens]


def tabela(dados, larguras, cabec=True, zebra=True, align_num=True):
    linhas = []
    for i, r in enumerate(dados):
        linhas.append([Paragraph(str(c), st_celb if (cabec and i == 0) else st_cel) for c in r])
    t = Table(linhas, colWidths=larguras, repeatRows=1 if cabec else 0)
    est = [("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
           ("TOPPADDING", (0, 0), (-1, -1), 2.2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.2),
           ("LINEBELOW", (0, 0), (-1, -1), 0.25, colors.HexColor("#c9ced6"))]
    if cabec:
        est.append(("BACKGROUND", (0, 0), (-1, 0), AZUL))
    if zebra:
        for i in range(1, len(dados)):
            if i % 2 == 0:
                est.append(("BACKGROUND", (0, i), (-1, i), CINZA))
    t.setStyle(TableStyle(est))
    return t


def figura(nome, legenda, largura=17.0):
    img = Image(str(RAIZ / "figuras" / nome))
    r = img.imageHeight / img.imageWidth
    img.drawWidth, img.drawHeight = largura * cm, largura * cm * r
    return KeepTogether([img, P_(legenda, st_leg)])


T = RAIZ / "dados_tratados"
reg = pd.read_csv(T / "resultados_2023_regressao.csv", index_col=0)
clf = pd.read_csv(T / "resultados_2023_classificacao.csv", index_col=0)
imp = pd.read_csv(T / "importancia_variaveis_regressao.csv")
pp = pd.read_csv(T / "previsoes_pib_2024.csv")
pc = pd.read_csv(T / "previsoes_categoria_2024.csv")
t23 = pd.read_csv(T / "previsoes_2023_teste.csv")
painel = pd.read_csv(T / "painel_municipal_norte.csv")
import json  # noqa: E402
sel = json.load(open(T / "modelos_selecionados.json", encoding="utf-8"))
REG, CLF = sel["regressor"], sel["classificador"]

pib = painel.pivot(index="cod", columns="ano", values="pib")
g = (pib / pib.shift(1, axis=1) - 1) * 100
top10 = pib[2023].nlargest(10).sum() / pib[2023].sum()
tot = pib.sum() / 1e6
mt = reg.loc[REG]
mp = reg.loc["Persistência (PIB_t = PIB_t−1)"]
mu = reg.loc["Mediana da UF em t−1"]
mc = reg.loc["Constante (mediana do treino)"]
mtd = reg.loc["Tendência (média 3 anos)"]
rep = classification_report(t23["cat"], t23[f"cat_prev_{CLF}"], labels=p.CATEGORIAS,
                            output_dict=True, zero_division=0)
ape = np.abs(t23[f"pib_prev_{REG}"] - t23["pib_t"]) / t23["pib_t"] * 100
tot23 = pp["pib_2023_observado_mil_reais"].sum() / 1e6
tot24 = pp["pib_2024_previsto_mil_reais"].sum() / 1e6
pct24 = pp["crescimento_previsto_pct"]
dist = pd.DataFrame({
    "obs23": pc["categoria_2023_observada"].value_counts().reindex(p.CATEGORIAS).fillna(0).astype(int),
    "clf24": pc["categoria_prevista_classificador"].value_counts().reindex(p.CATEGORIAS).fillna(0).astype(int),
    "reg24": pc["categoria_prevista_regressao"].value_counts().reindex(p.CATEGORIAS).fillna(0).astype(int)})
concord = (pc["categoria_prevista_classificador"] == pc["categoria_prevista_regressao"]).mean() * 100

S = []
S += [P_("Universidade de Fortaleza — T326 Ciência de Dados", st_sub),
      P_("Prof. Rilder de Sousa Pires · Laboratório de Ciência de Dados e Inteligência Artificial (LCDIA)", st_sub),
      Spacer(1, 6),
      P_("Previsão do PIB e da categoria de crescimento econômico dos municípios da Região Norte do Brasil para 2024", st_tit),
      P_("Trabalho 2 — Aprendizado de Máquina · Relatório técnico", st_sub),
      P_("Equipe: [Nome 1], [Nome 2], [Nome 3] (preencher) · Repositório: [link do GitHub] (preencher)", st_sub),
      Spacer(1, 8)]

S += [P_("1. Introdução", st_h1), P_("1.1 Descrição do problema", st_h2)]
S += [P_("O Produto Interno Bruto (PIB) municipal é a principal medida da atividade econômica local e orienta decisões de "
         "planejamento, investimento e distribuição de recursos. O IBGE o divulga com defasagem de cerca de dois anos, de modo que "
         "estimativas antecipadas têm valor prático. O problema é difícil por três razões: a distribuição é extremamente "
         "assimétrica (Manaus responde por ~20% do PIB da região e 450 municípios têm escalas muito distintas), o crescimento anual de "
         "cada município é ruidoso (safras, preços de commodities, obras, mineração e energia) e as séries oficiais têm lacunas e revisões.")]
S += [P_("Trabalhamos com os <b>450 municípios da Região Norte</b> (AC, AM, AP, PA, RO, RR, TO), região sorteada para a equipe. "
         "Foram formulados dois problemas complementares: (i) <b>regressão</b> — prever o valor do PIB de 2024 de cada município; "
         "(ii) <b>classificação</b> — prever a categoria de crescimento em relação ao ano anterior: "
         "<i>forte retração</i> (&lt; −5%), <i>retração</i> (−5% a −1%), <i>estabilidade</i> (−1% a 1%), "
         "<i>crescimento moderado</i> (1% a 5%) e <i>forte crescimento</i> (&gt; 5%).")]
S += [P_("1.2 Objetivo do trabalho", st_h2),
      P_("Desenvolver um projeto reprodutível de aprendizado de máquina — coleta, análise exploratória, pré-processamento, modelagem, "
         "avaliação e interpretação — que (a) use dados até 2022 para prever 2023 e avaliar os modelos contra os valores oficiais e "
         "(b) use dados até 2023 para produzir as previsões de 2024 (PIB e categoria) para todos os municípios da região, "
         "disponibilizadas em CSV junto ao código e aos notebooks no GitHub.")]

S += [P_("2. Dataset", st_h1), P_("2.1 Fonte dos dados e processo de coleta", st_h2)]
S += [P_("Todos os dados vêm do SIDRA/IBGE e foram coletados em nível municipal pela API "
         "(<font face='%s'>apisidra.ibge.gov.br</font>) com o script <font face='%s'>src/coleta_dados.py</font>, que consulta uma UF "
         "por vez (limite de valores por requisição), com tentativas automáticas e pausa entre chamadas. "
         "Os CSVs brutos ficam em <font face='%s'>dados_brutos/</font>." % (F, F, F))]
fontes = [["Fonte (SIDRA)", "Tab.", "Conteúdo utilizado", "Período", "Mun."],
          ["PIB dos Municípios", "5938", "PIB, valor adicionado bruto (agropecuária, indústria, administração pública, serviços) e impostos, em R$ mil", "2010–2023", "450"],
          ["Estimativas de População", "6579", "População residente estimada", "2001–2026 (sem 2007, 2010, 2022, 2023)", "450"],
          ["Censo Demográfico 2022", "4714", "População, área territorial e densidade", "2022", "450"],
          ["Produção Agrícola Municipal", "5457", "Valor da produção e área plantada (total das lavouras)", "2010–2023", "449"],
          ["Pesquisa da Pecuária Municipal", "3939", "Efetivo de bovinos, bubalinos, suínos, ovinos, caprinos e galináceos", "2010–2023", "450"],
          ["Pesquisa da Pecuária Municipal", "74", "Valor da produção de origem animal (total, leite, ovos) e quantidade de leite", "2010–2023", "450"],
          ["Pesquisa da Pecuária Municipal", "3940", "Valor da produção da aquicultura (total)", "2013–2023", "417"]]
S += [tabela(fontes, [4.0 * cm, 1.3 * cm, 6.6 * cm, 3.6 * cm, 1.5 * cm]), Spacer(1, 3),
      P_("Tabela 1 — Fontes utilizadas.", st_leg)]
S += [P_("<b>Pesquisa Industrial Anual (PIA) e Pesquisa Anual de Serviços (PAS).</b> As tabelas disponíveis (p. ex. 10456 da PIA-Empresa) "
         "estão agregadas por Grande Região, e a PAS não é divulgada por município; portanto não podem alimentar um modelo municipal e "
         "não foram usadas. A atividade industrial e de serviços entra pelo valor adicionado setorial do próprio PIB municipal.")]
S += [P_("2.2 Identificação dos municípios e principais variáveis", st_h2),
      P_("A região foi definida como a Região Norte do IBGE: AC (22 municípios), AM (62), AP (16), PA (144), RO (52), RR (15) e TO (139), "
         "totalizando <b>450</b>. Todos aparecem na base do PIB (2010–2023); a soma dos PIBs municipais reproduz o total regional da tabela 5938 "
         "(R$ %s bi em 2023). As variáveis-alvo são <font face='%s'>y_g = ln(PIB<sub>t</sub>/PIB<sub>t−1</sub>)</font> (regressão; "
         "o PIB previsto é PIB<sub>t−1</sub>·exp(ŷ<sub>g</sub>)) e a categoria de crescimento (classificação). "
         "As variáveis explicativas (34 colunas: 27 numéricas e 7 indicadoras de UF) estão descritas em <font face='%s'>dados_tratados/dicionario_variaveis.csv</font>; "
         "agrupam-se em dinâmica do PIB (nível, crescimentos defasados, volatilidade, crescimento mediano da UF), demografia e território "
         "(população, PIB per capita, área, UF), estrutura produtiva (participação dos setores no PIB), agricultura (valor, área, intensidade) "
         "e pecuária/aquicultura (rebanhos, leite, ovos, aquicultura)." % (n(tot[2023], 1), F, F))]

S += [P_("3. Análise Exploratória e Pré-processamento", st_h1), P_("3.1 Principais análises exploratórias", st_h2)]
S += [P_("O PIB nominal da região passou de R$ %s bi (2010) para R$ %s bi (2023) (Figura 1a). A distribuição é muito concentrada: os dez maiores "
         "municípios respondem por %s%% do total de 2023 e a assimetria do PIB cai de %s para %s ao aplicar logaritmo, o que motiva a "
         "modelagem em log-crescimento. Como o PIB é a preços correntes, a mediana do crescimento municipal foi alta em todo o período "
         "(de %s%% em 2018 a %s%% em 2021; %s%% em 2023) e a classe <i>forte crescimento</i> predomina — %s%% de todas as observações de "
         "2014–2023 e %s%% em 2023 (Figura 1b). Isso gera <b>forte desbalanceamento</b> das classes e faz com que o ano de 2023 seja especialmente "
         "desfavorável às demais categorias. Há outliers relevantes: em 2023, sete municípios variaram mais de 50%% (de −51%% em Curionópolis a "
         "+106%% em Tocantínia)." %
         (n(tot[2010], 0), n(tot[2023], 0), n(100 * top10, 0), n(15.2, 1), n(0.90, 2),
          n(g.median()[2018], 1), n(g.median()[2021], 1), n(g.median()[2023], 1), n(69.4, 0), n(82.2, 0)))]
S += [figura("fig1_evolucao_categorias.png",
             "Figura 1 — (a) PIB nominal da Região Norte; (b) distribuição das categorias de crescimento do PIB municipal por ano.")]
S += [P_("A matriz de correlação de Spearman (Figura 2) mostra associações fracas entre as variáveis e o crescimento do ano seguinte "
         "(|ρ| &lt; 0,2). A mais forte é com o crescimento mediano da UF no ano anterior (ρ ≈ 0,16), que capta o ciclo regional; o crescimento do "
         "próprio município em <i>t−1</i> praticamente não se correlaciona com o de <i>t</i>. A estrutura produtiva (participação de agropecuária, "
         "indústria, administração pública e serviços) e a intensidade agropecuária mostram correlação baixa isoladamente, mas distinguem perfis "
         "de municípios (ex.: dependentes de administração pública × de mineração). Isso antecipa que o ganho dos modelos sobre regras simples tende "
         "a ser pequeno.")]
S += [figura("fig2_correlacoes.png", "Figura 2 — Correlação de Spearman entre variáveis principais e o log-crescimento do PIB.", largura=11.8)]

S += [P_("3.2 Valores ausentes, duplicados e inconsistências", st_h2)]
S += bullets([
    "<b>Duplicados:</b> nenhum registro duplicado (município, variável, ano) em nenhuma das fontes; o painel final tem 6.300 linhas únicas (450 × 14 anos).",
    "<b>Símbolos do SIDRA:</b> “-” e “..” (zero absoluto / não se aplica) foram convertidos em 0; “...” (indisponível) em ausente. "
    "A quantidade total de lavouras (“..”) foi descartada por misturar unidades.",
    "<b>Mojuí dos Campos (PA)</b> foi criado em 2013 e não tem PIB, população nem rebanhos em 2010–2012; permanece no painel e as features faltantes são imputadas.",
    "<b>Valor adicionado setorial:</b> o IBGE só o divulgou até 2021. Por isso a estrutura produtiva entra com defasagem fixa de três anos "
    "(<i>t−3</i>), o que mantém treino e previsão consistentes e evita qualquer vazamento.",
    "<b>Municípios sem registro:</b> Santa Cruz do Arari (sem PAM) e 33 municípios sem aquicultura foram tratados como produção zero.",
    "<b>População:</b> estimativas anuais não existem para 2010 e 2023 e foram interpoladas (log-linear); 2022 vem do Censo. "
    "Há ruptura entre a estimativa de 2021 e o Censo 2022 (variação mediana de −6,5%; 225 municípios com revisão &gt; 10%), por isso "
    "<b>não se usa crescimento populacional</b> como variável — apenas o nível de população e o PIB per capita.",
])
S += [P_("3.3 Transformações e seleção de variáveis", st_h2),
      P_("Aplicamos logaritmos às variáveis de escala (PIB, população, área, rebanhos, valores agropecuários), razões que tornam municípios comparáveis "
         "(participações setoriais, intensidades agropecuária, pecuária e de aquicultura em relação ao PIB), codificação <i>one-hot</i> da UF, "
         "imputação pela mediana do treino <i>dentro</i> do pipeline (sem vazamento) e <i>RobustScaler</i> nos modelos lineares. O alvo de "
         "regressão é winsorizado em 1%/99% apenas no treino, pois há crescimentos extremos. As variáveis foram escolhidas por critério "
         "econômico e de disponibilidade (informação até <i>t−1</i>), sem seleção automática, dado que o número de variáveis é moderado "
         "frente a 4.050 amostras de treino.")]

S += [P_("4. Modelagem", st_h1), P_("4.1 Modelos e estratégia", st_h2)]
S += [P_("O problema é tratado como painel: cada amostra é um par (município, ano-alvo <i>t</i>) cujas variáveis usam informação até <i>t−1</i>. "
         "Treinamos com alvos de 2014 a 2022 (4.050 amostras) e testamos em 2023 (450 municípios). Para 2024, retreinamos com alvos até 2023 "
         "(4.500 amostras) e prevemos 2024 com informação até 2023.")]
S += bullets([
    "<b>Regressão</b> (alvo log-crescimento): Ridge, Random Forest e Gradient Boosting (HistGradientBoosting).",
    "<b>Classificação</b> (5 categorias): Regressão Logística multinomial, Random Forest e Gradient Boosting, todos com pesos de classe balanceados.",
    "<b>Abordagem alternativa de categoria:</b> aplicar as faixas do enunciado ao crescimento implícito no PIB previsto pelo regressor.",
    "<b>Baselines</b> para referência: persistência (PIB<sub>t</sub> = PIB<sub>t−1</sub>), tendência (média dos três últimos crescimentos do município), "
    "constante (mediana do crescimento no treino) e mediana da UF em <i>t−1</i>; para classes: majoritária e persistência da categoria.",
])
S += [P_("4.2 Treinamento, validação e avaliação", st_h2),
      P_("Os hiperparâmetros foram escolhidos por <b>validação temporal com janela expansiva</b>: para cada ano de validação (alvos 2020, 2021 e 2022) "
         "treina-se apenas com alvos anteriores, minimizando o MAPE médio (regressão) ou maximizando o F1 macro (classificação). Nunca se embaralham "
         "anos, pois o futuro não pode informar o passado. Grades: Ridge α ∈ {1, 10, 100, 1000}; Random Forest com profundidade {4, 8} e folha mínima "
         "{5, 20} (300 árvores); Gradient Boosting com taxa {0,03; 0,1}, profundidade {2, 4} e folha mínima {20, 50}; Regressão Logística com "
         "C ∈ {0,01; 0,1; 1}. O ano de 2023 só é usado no teste final. Métricas: <b>R²</b> e <b>MAPE</b> sobre o PIB em reais (regressão); "
         "<b>F1-score</b> (macro e ponderado) e <b>matriz de confusão</b> (classificação). Reportamos também o R² do log-crescimento e o erro absoluto "
         "do crescimento em pontos percentuais, porque o R² do PIB em nível é dominado pelos maiores municípios. Todas as sementes são fixas (42).")]

S += [P_("5. Resultados", st_h1), P_("5.1 Regressão: desempenho em 2023", st_h2)]
linhas = [["Modelo", "R² (PIB)", "MAPE (%)", "R² (log PIB)", "R² (cresc.)", "MAE cresc. (p.p.)"]]
for nome, r in reg.iterrows():
    nm = nome
    if nome in (REG,):
        nm = f"<b>{nome} (selecionado)</b>"
    linhas.append([nm, n(r["R2 (PIB)"], 4), n(r["MAPE (%)"], 2), n(r["R2 (log PIB)"], 4), n(r["R2 (cresc.)"], 3), n(r["MAE cresc. (p.p.)"], 2)])
S += [tabela(linhas, [5.4 * cm, 2.0 * cm, 2.0 * cm, 2.4 * cm, 2.4 * cm, 2.8 * cm]), Spacer(1, 3),
      P_("Tabela 2 — Regressão no teste de 2023 (primeiras quatro linhas: baselines).", st_leg)]
S += [P_("Os três modelos de aprendizado de máquina chegam a MAPE de cerca de %s%% e R² do PIB de %s–%s, contra %s%% (persistência) e %s%% "
         "(tendência individual). O Ridge teve o menor MAPE (%s%%) e foi selecionado como regressor oficial, mas as diferenças entre os três "
         "modelos são desprezíveis (menos de 0,1 p.p.). <b>Ponto central:</b> a regra simples “aplicar a mediana de crescimento da UF no ano anterior” "
         "obtém MAPE de %s%%, praticamente igual aos modelos, e o R² do crescimento dos modelos é próximo de zero (%s a %s). Em outras palavras, o "
         "ganho em relação à persistência vem de capturar o <b>ciclo regional de crescimento nominal</b>; os modelos extraem pouca informação "
         "adicional específica de cada município. O R² do PIB em nível é altíssimo mesmo na persistência (%s) porque os PIBs variam em ordens "
         "de grandeza; por isso a Figura 3a, em escala log, parece quase perfeita e deve ser lida com cautela." %
         (n(mt["MAPE (%)"], 1), n(reg.loc[["Ridge", "Random Forest", "Gradient Boosting"], "R2 (PIB)"].min(), 3),
          n(reg.loc[["Ridge", "Random Forest", "Gradient Boosting"], "R2 (PIB)"].max(), 3), n(mp["MAPE (%)"], 1), n(mtd["MAPE (%)"], 1),
          n(mt["MAPE (%)"], 2), n(mu["MAPE (%)"], 2), n(reg.loc[["Ridge", "Random Forest", "Gradient Boosting"], "R2 (cresc.)"].min(), 2),
          n(reg.loc[["Ridge", "Random Forest", "Gradient Boosting"], "R2 (cresc.)"].max(), 2), n(mp["R2 (PIB)"], 3)))]
S += [figura("fig3_previsto_observado.png", "Figura 3 — (a) PIB 2023 previsto × observado (Ridge, escala log); (b) MAPE por modelo no teste de 2023.")]
S += [P_("O erro percentual absoluto do modelo selecionado tem mediana de %s%%, média de %s%%, percentil 90 de %s%% e máximo de %s%%: "
         "a maioria dos municípios é bem prevista, mas há caudas longas em municípios pequenos ou sujeitos a choques setoriais. O crescimento mediano "
         "previsto para 2023 foi %s%% contra %s%% observado: os modelos subestimam o <i>nível</i> do crescimento nominal do ano (viés de "
         "cerca de %s p.p.), pois não conhecem a inflação e os preços de commodities do ano. A importância por permutação (teste 2023) é baixa e "
         "distribuída; as variáveis que mais pesam são a participação da indústria no PIB (<i>t−3</i>), os crescimentos defasados "
         "(<font face='%s'>g_tm2</font>, <font face='%s'>g_media3</font>) e a participação de impostos e administração pública." %
         (n(ape.median(), 1), n(ape.mean(), 1), n(ape.quantile(.9), 1), n(ape.max(), 0),
          n(10.2, 1), n(14.0, 1), n(14.0 - 10.2, 1), F, F))]

S += [P_("5.2 Classificação: desempenho em 2023", st_h2)]
linhas = [["Modelo / abordagem", "F1 macro", "F1 ponderado", "Acurácia"]]
for nome, r in clf.iterrows():
    nm = f"<b>{nome} (selecionado)</b>" if nome == CLF else nome
    linhas.append([nm, n(r["F1 macro"], 3), n(r["F1 ponderado"], 3), n(r["Acurácia"], 3)])
S += [tabela(linhas, [7.6 * cm, 2.6 * cm, 3.0 * cm, 2.6 * cm]), Spacer(1, 3),
      P_("Tabela 3 — Classificação no teste de 2023 (primeiras duas linhas: baselines).", st_leg)]
S += [P_("Com <b>82%% dos municípios em <i>forte crescimento</i></b> em 2023, a acurácia é enganosa: a classe majoritária atinge 0,82 de acurácia, mas "
         "F1 macro de apenas %s. O critério de seleção foi o F1 macro, que pondera todas as classes igualmente; por ele o Gradient Boosting é o "
         "melhor (%s), seguido do Random Forest (%s), da persistência de categoria (%s) e da Regressão Logística (%s). A categoria derivada "
         "da regressão colapsa na classe majoritária (F1 macro %s), pois o regressor prevê crescimento em torno de 10%% para quase todos. "
         "O classificador direto recupera parte das classes raras — F1 de %s em <i>forte retração</i>, com recall de %s — ao custo de "
         "acurácia menor (%s) e muitos falsos alarmes; para <i>retração</i>, <i>estabilidade</i> e <i>crescimento moderado</i> o F1 é de "
         "%s, %s e %s, ou seja, praticamente nulo (Figura 4)." %
         (n(clf.loc["Classe majoritária (Forte cresc.)", "F1 macro"], 3), n(clf.loc[CLF, "F1 macro"], 3),
          n(clf.loc["Random Forest", "F1 macro"], 3), n(clf.loc["Persistência da categoria (t−1)", "F1 macro"], 3),
          n(clf.loc["Regressão Logística", "F1 macro"], 3), n(clf.iloc[-1]["F1 macro"], 3),
          n(rep["Forte retração"]["f1-score"], 2), n(rep["Forte retração"]["recall"], 2), n(clf.loc[CLF, "Acurácia"], 2),
          n(rep["Retração"]["f1-score"], 2), n(rep["Estabilidade"]["f1-score"], 2), n(rep["Crescimento moderado"]["f1-score"], 2)))]
S += [figura("fig4_matrizes_confusao.png", "Figura 4 — Matrizes de confusão no teste de 2023 (cor = proporção por linha; números = contagens).")]

S += [P_("5.3 Previsões do PIB e das categorias de 2024", st_h2)]
S += [P_("Retreinados com dados até 2023, os modelos selecionados (Ridge e Gradient Boosting) preveem para a Região Norte um PIB nominal de "
         "<b>R$ %s bi em 2024</b>, ante R$ %s bi em 2023 (+%s%%). O crescimento previsto por município tem mediana de %s%% (percentis 10 e 90: %s%% e %s%%). "
         "Os maiores PIBs previstos são Manaus (R$ %s bi), Belém (R$ %s bi), Parauapebas (R$ %s bi), Porto Velho e Boa Vista. "
         "Por UF (Figura 5b), as maiores medianas de crescimento previsto estão em TO, RR e RO e as menores em AC e AM, refletindo o "
         "crescimento de 2023 por UF que alimenta o modelo. As previsões completas estão em <font face='%s'>previsoes_pib_2024.csv</font> e "
         "<font face='%s'>previsoes_categoria_2024.csv</font>." %
         (n(tot24, 1), n(tot23, 1), n(100 * (tot24 / tot23 - 1), 1), n(pct24.median(), 1), n(pct24.quantile(.1), 1), n(pct24.quantile(.9), 1),
          n(pp.loc[pp.municipio == "Manaus", "pib_2024_previsto_mil_reais"].iloc[0] / 1e6, 1),
          n(pp.loc[pp.municipio == "Belém", "pib_2024_previsto_mil_reais"].iloc[0] / 1e6, 1),
          n(pp.loc[pp.municipio == "Parauapebas", "pib_2024_previsto_mil_reais"].iloc[0] / 1e6, 1), F, F))]
dl = [["Categoria", "2023 observada", "2024 prevista (classificador)", "2024 prevista (via regressão)"]]
for c in p.CATEGORIAS:
    dl.append([c, str(dist.loc[c, "obs23"]), str(dist.loc[c, "clf24"]), str(dist.loc[c, "reg24"])])
S += [tabela(dl, [4.6 * cm, 3.4 * cm, 4.8 * cm, 4.4 * cm]), Spacer(1, 3),
      P_("Tabela 4 — Número de municípios por categoria de crescimento (total: 450).", st_leg)]
S += [P_("O classificador prevê %d municípios em forte retração, %d em retração, %d em estabilidade, %d em crescimento moderado e %d em forte crescimento; "
         "a categoria via regressão coloca %d de 450 em forte crescimento. As duas abordagens concordam em %s%% dos municípios. Dado o F1 de "
         "2023, as classes minoritárias devem ser lidas como <b>sinais de risco</b>, não como previsões firmes; a previsão <i>forte crescimento</i> "
         "é mais confiável (F1 de %s em 2023)." %
         (dist.loc["Forte retração", "clf24"], dist.loc["Retração", "clf24"], dist.loc["Estabilidade", "clf24"],
          dist.loc["Crescimento moderado", "clf24"], dist.loc["Forte crescimento", "clf24"], dist.loc["Forte crescimento", "reg24"],
          n(concord, 0), n(rep["Forte crescimento"]["f1-score"], 2)))]
S += [figura("fig5_previsoes_2024.png", "Figura 5 — (a) Categorias de crescimento: 2023 observada × 2024 prevista; (b) crescimento previsto do PIB 2024 por UF.")]

S += [P_("6. Conclusão", st_h1), P_("6.1 Principais resultados e aprendizados", st_h2)]
S += bullets([
    "Foi construído um fluxo completo e reprodutível (coleta por API, painel de 450 municípios × 14 anos, três notebooks, previsões em CSV).",
    "Na regressão, os modelos reduzem o MAPE de 2023 de %s%% (persistência) para cerca de %s%%, com R² do PIB acima de 0,997. "
    "Contudo, <b>não superam de forma relevante</b> a regra simples da mediana de crescimento da UF; o sinal específico municipal é fraco." % (n(mp["MAPE (%)"], 1), n(mt["MAPE (%)"], 1)),
    "Na classificação, o melhor modelo (Gradient Boosting) obtém F1 macro de %s, apenas modestamente acima da persistência de categoria (%s) "
    "e da classe majoritária (%s). A previsão de categoria é de baixa qualidade fora da classe <i>forte crescimento</i>." % (
        n(clf.loc[CLF, "F1 macro"], 2), n(clf.loc["Persistência da categoria (t−1)", "F1 macro"], 2), n(clf.loc["Classe majoritária (Forte cresc.)", "F1 macro"], 2)),
    "Lição metodológica: com alvos muito desbalanceados e PIBs de escalas tão distintas, R² e acurácia isoladamente enganam; "
    "baselines fortes e métricas relativas (MAPE, F1 macro) são indispensáveis.",
])
S += [P_("6.2 Limitações da abordagem", st_h2)]
S += bullets([
    "<b>PIB nominal:</b> o crescimento inclui inflação e variações de preços (commodities); choques agregados do ano-alvo são desconhecidos na previsão, "
    "o que gera viés de nível (modelos subestimaram o crescimento mediano de 2023 em ~4 p.p.).",
    "<b>Dados:</b> valor adicionado setorial inexistente para 2022–2023 (usamos defasagem de 3 anos); ruptura na população (Censo 2022); revisões "
    "do IBGE nos dados recentes; PIA e PAS indisponíveis por município; PAM com o total das lavouras (sem detalhar culturas).",
    "<b>Amostra temporal curta:</b> poucos anos-alvo (2014–2023) e dois deles (2020–2021) atípicos; a seleção do modelo usa o ano de 2023, o que é uma "
    "estimativa única e ligeiramente otimista (hiperparâmetros foram escolhidos só na validação temporal).",
    "<b>Ausência de incerteza:</b> fornecemos previsões pontuais; municípios pequenos e minerados/energéticos têm erros muito maiores que a mediana.",
])
S += [P_("6.3 Possíveis melhorias e trabalhos futuros", st_h2)]
S += bullets([
    "Prever o PIB <b>real</b> (deflacionado) e reintroduzir um deflator/inflação esperada, ou modelar o desvio em relação ao crescimento regional.",
    "Incluir variáveis de alta frequência e de choque: produção mineral e energética, transferências federais (FPM), emprego formal (RAIS/CAGED), "
    "chuvas e preços de commodities, além de culturas específicas (soja, açaí, dendê) e da pecuária por espécie.",
    "Modelos hierárquicos por UF/microrregião, regressão quantílica ou <i>conformal prediction</i> para intervalos de previsão, e otimização dos "
    "limiares de classificação para ganho de recall nas classes raras.",
    "Ampliar a série (anos anteriores a 2010 via retropolação) e comparar com previsões do próprio IBGE quando o PIB de 2024 for divulgado.",
])

S += [P_("7. Contribuição dos autores", st_h1),
      P_("<i>Preencher com os nomes da equipe e a divisão real das atividades (e declarar o uso de ferramentas de IA, conforme a política da disciplina).</i>")]
contrib = [["Integrante", "Atividades"],
           ["[Nome 1]", "[ex.: coleta e integração dos dados (API SIDRA); identificação dos municípios; GitHub]"],
           ["[Nome 2]", "[ex.: análise exploratória, tratamento de ausentes e construção das variáveis]"],
           ["[Nome 3]", "[ex.: modelagem de regressão, validação temporal e métricas]"],
           ["[Nome 4]", "[ex.: modelagem de classificação, matrizes de confusão e interpretação]"],
           ["[Nome 5]", "[ex.: relatório técnico, figuras, README e revisão final]"]]
S += [tabela(contrib, [3.5 * cm, 13.5 * cm])]

S += [P_("8. Referências", st_h1)]
refs = [
    "IBGE. <i>Produto Interno Bruto dos Municípios</i> (SIDRA, tabela 5938). https://sidra.ibge.gov.br/tabela/5938",
    "IBGE. <i>Estimativas de População</i> (SIDRA, tabela 6579). https://sidra.ibge.gov.br/tabela/6579 · <i>Censo Demográfico 2022</i> (tabela 4714). https://sidra.ibge.gov.br/tabela/4714",
    "IBGE. <i>Produção Agrícola Municipal</i> (SIDRA, tabela 5457). https://sidra.ibge.gov.br/tabela/5457",
    "IBGE. <i>Pesquisa da Pecuária Municipal</i> (SIDRA, tabelas 3939, 74 e 3940). https://sidra.ibge.gov.br/pesquisa/ppm",
    "IBGE. <i>API do SIDRA</i>. https://apisidra.ibge.gov.br · <i>API de Agregados (metadados)</i>. https://servicodados.ibge.gov.br/api/docs/agregados?versao=3",
    "Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. <i>Journal of Machine Learning Research</i>, v. 12, p. 2825–2830, 2011.",
    "Hoerl, A. E.; Kennard, R. W. Ridge regression: biased estimation for nonorthogonal problems. <i>Technometrics</i>, v. 12, n. 1, p. 55–67, 1970.",
    "Breiman, L. Random forests. <i>Machine Learning</i>, v. 45, p. 5–32, 2001.",
    "Friedman, J. H. Greedy function approximation: a gradient boosting machine. <i>Annals of Statistics</i>, v. 29, n. 5, p. 1189–1232, 2001.",
    "McKinney, W. Data structures for statistical computing in Python. <i>Proc. of the 9th Python in Science Conference</i>, 2010.",
    "Hunter, J. D. Matplotlib: a 2D graphics environment. <i>Computing in Science &amp; Engineering</i>, v. 9, n. 3, p. 90–95, 2007.",
]
for r in refs:
    S.append(Paragraph(r, ParagraphStyle("ref", parent=st_corpo, fontSize=8.6, leading=11, alignment=0, leftIndent=10, firstLineIndent=-10, spaceAfter=2.5)))


def rodape(c, d):
    c.saveState()
    c.setFont(F, 8)
    c.setFillColor(colors.HexColor("#666666"))
    c.drawString(2 * cm, 1.2 * cm, "T326 Ciência de Dados · Trabalho 2 · Previsão do PIB municipal — Região Norte")
    c.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"{d.page}")
    c.restoreState()


doc = SimpleDocTemplate(str(RAIZ / "relatorio" / "relatorio_tecnico.pdf"), pagesize=A4,
                        leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=2 * cm,
                        title="Previsão do PIB dos municípios da Região Norte — 2024",
                        author="Equipe T326 — Unifor")
doc.build(S, onFirstPage=rodape, onLaterPages=rodape)
print("gerado:", RAIZ / "relatorio" / "relatorio_tecnico.pdf")