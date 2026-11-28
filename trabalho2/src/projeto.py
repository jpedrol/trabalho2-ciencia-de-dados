"""
projeto.py
Funções compartilhadas pelos notebooks do Trabalho 2
(previsão do PIB municipal de 2024 - Região Norte do Brasil).

Organização:
  1. Constantes e utilitários de limpeza
  2. Construção do painel município x ano
  3. Construção das amostras supervisionadas (features em t-1, alvo em t)
  4. Modelos, validação temporal e métricas
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import (HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (f1_score, mean_absolute_percentage_error,
                             r2_score)
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

RAIZ = Path(__file__).resolve().parents[1]
BRUTOS = RAIZ / "dados_brutos"
TRATADOS = RAIZ / "dados_tratados"
FIGURAS = RAIZ / "figuras"

ANOS = list(range(2010, 2024))                       
UFS = ["AC", "AM", "AP", "PA", "RO", "RR", "TO"]
CATEGORIAS = ["Forte retração", "Retração", "Estabilidade",
              "Crescimento moderado", "Forte crescimento"]
SEED = 42


def categoria_crescimento(pct):
    """
    Classifica a taxa de crescimento (em %) nas 5 categorias do enunciado.
      Forte retração       : g < -5
      Retração             : -5 <= g < -1
      Estabilidade         : -1 <= g <= 1
      Crescimento moderado :  1 <  g <= 5
      Forte crescimento    : g > 5
    """
    s = pd.Series(np.asarray(pct, dtype="float64"))
    out = np.select([s < -5, s < -1, s <= 1, s <= 5], CATEGORIAS[:4],
                    default=CATEGORIAS[4]).astype(object)
    out[s.isna().to_numpy()] = np.nan
    return pd.Series(out, index=getattr(pct, "index", None))


def limpar_valor(serie):
    """
    Converte a coluna 'Valor' do SIDRA em número.
      '-'  -> 0   (zero absoluto, não resultante de cálculo)
      '..' -> 0   (não se aplica: ex. município sem a atividade)
      '...'-> NaN (dado não disponível) ; 'X' -> NaN (sigilo)
    """
    s = serie.astype(str).str.strip()
    s = s.replace({"-": "0", "..": "0"})
    return pd.to_numeric(s, errors="coerce")


def _ler(nome):
    return pd.read_csv(BRUTOS / f"{nome}.csv", low_memory=False)


def _largo(df, mascara=None, col_valor="Valor"):
    """Tabela larga município (linhas) x ano (colunas) a partir do formato SIDRA."""
    d = df if mascara is None else df.loc[mascara]
    d = d[["Município (Código)", "Ano", col_valor]].copy()
    d["v"] = limpar_valor(d[col_valor])
    dup = d.duplicated(["Município (Código)", "Ano"]).sum()
    assert dup == 0, f"{dup} duplicatas inesperadas"
    return d.pivot(index="Município (Código)", columns="Ano", values="v")


def carregar_dados(verbose=False):
    """
    Lê os CSVs brutos e devolve (W, cad, relatorio):
      W   : dict {variável: DataFrame município x ano}  (anos 2010..2023)
      cad : cadastro dos municípios (nome, UF, área km2)
      relatorio : dict com contagens de tratamentos aplicados
    """
    rel = {}
    pib = _ler("pib")
    cad = (pib.drop_duplicates("Município (Código)")
              [["Município (Código)", "Município", "UF"]]
              .rename(columns={"Município (Código)": "cod", "Município": "nome", "UF": "uf"})
              .set_index("cod").sort_index())
    cad["nome"] = cad["nome"].str.replace(r" - [A-Z]{2}$", "", regex=True)
    idx = cad.index
    rel["n_municipios"] = len(idx)
    rel["duplicatas_pib"] = int(pib.duplicated(
        ["Município (Código)", "Variável (Código)", "Ano"]).sum())

    def lg(df, mask=None):
        return _largo(df, mask).reindex(idx)

    W = {}
    var = {37: "pib", 498: "vab_total", 513: "vab_agro", 517: "vab_ind",
           525: "vab_adm", 6575: "vab_serv", 543: "impostos"}
    for cod, nome in var.items():
        W[nome] = lg(pib, pib["Variável (Código)"] == cod).reindex(columns=ANOS)

    pe = _ler("populacao_estimada")
    pop = lg(pe).reindex(columns=range(2001, 2027))
    censo = _ler("populacao_censo2022")
    c_pop = _largo(censo, censo["Variável"] == "População residente")[2022]
    pop[2022] = c_pop.reindex(idx)
    anos_interp = [a for a in ANOS if pop[a].isna().all()]
    rel["pop_anos_interpolados"] = anos_interp + [2022]   # 2022 vem do Censo
    lp = np.log(pop).interpolate(axis=1, limit_area="inside")
    W["pop"] = np.exp(lp)[ANOS]
    area = _largo(censo, censo["Variável"] == "Área da unidade territorial")[2022]
    cad["area_km2"] = area.reindex(idx)

    pam = _ler("pam_total")
    rel["municipios_sem_pam"] = int(len(idx) - pam["Município (Código)"].nunique())
    W["pam_valor"] = lg(pam, pam["Variável"] == "Valor da produção")
    W["pam_area_plantada"] = lg(
        pam, pam["Variável"] == "Área plantada ou destinada à colheita")
    # município ausente na PAM = sem lavouras registradas -> 0
    for k in ("pam_valor", "pam_area_plantada"):
        W[k] = W[k].reindex(columns=ANOS)
        sem = W[k].isna().all(axis=1)
        W[k].loc[sem] = 0.0

    reb = _ler("ppm_rebanhos")
    for nome, tipo in {"bovino": "Bovino", "bubalino": "Bubalino",
                       "suino_total": "Suíno - total", "ovino": "Ovino",
                       "caprino": "Caprino",
                       "galinaceos_total": "Galináceos - total"}.items():
        W[nome] = lg(reb, reb["Tipo de rebanho"] == tipo).reindex(columns=ANOS)

    oa = _ler("ppm_origem_animal")
    tp = "Tipo de produto de origem animal"
    W["ppm_valor_total"] = lg(oa, (oa["Variável"] == "Valor da produção") &
                              (oa[tp] == "Total")).reindex(columns=ANOS)
    W["leite_valor"] = lg(oa, (oa["Variável"] == "Valor da produção") &
                          (oa[tp] == "Leite")).reindex(columns=ANOS)
    W["leite_qtd"] = lg(oa, (oa["Variável"] == "Produção de origem animal") &
                        (oa[tp] == "Leite")).reindex(columns=ANOS)
    W["ovos_galinha_valor"] = lg(oa, (oa["Variável"] == "Valor da produção") &
                                 (oa[tp] == "Ovos de galinha")).reindex(columns=ANOS)

    aq = _ler("ppm_aquicultura_total")
    rel["municipios_sem_aquicultura"] = int(len(idx) - aq["Município (Código)"].nunique())
    W["aqui_valor"] = lg(aq, aq["Variável"] == "Valor da produção").reindex(columns=ANOS)
    sem = W["aqui_valor"].isna().all(axis=1)      # nunca aparece = sem aquicultura
    W["aqui_valor"].loc[sem, 2013:] = 0.0

    for k in W:
        W[k] = W[k].reindex(index=idx, columns=ANOS)
    if verbose:
        print(rel)
    return W, cad, rel


def painel_longo(W, cad):
    """Empilha W em formato longo (uma linha por município-ano)."""
    partes = []
    for nome, df in W.items():
        s = df.stack(future_stack=True).rename(nome) if hasattr(df, "stack") else df
        partes.append(s)
    P = pd.concat(partes, axis=1)
    P.index.names = ["cod", "ano"]
    P = P.reset_index().merge(cad.reset_index(), on="cod")
    cols = ["cod", "nome", "uf", "ano"] + [c for c in P.columns
                                           if c not in ("cod", "nome", "uf", "ano", "area_km2")]
    return P[cols + ["area_km2"]].sort_values(["cod", "ano"]).reset_index(drop=True)


def construir_amostras(W, cad, t):
    """
    Monta as variáveis explicativas para prever o ano-alvo t usando apenas
    informação disponível até t-1 (estrutura setorial: defasagem de 3 anos,
    pois o IBGE só divulga o valor adicionado setorial até 2021).
    """
    L = np.log
    pib = W["pib"]
    X = pd.DataFrame(index=pib.index)
    X["log_pib_tm1"] = L(pib[t - 1])
    for k in (1, 2, 3):                       
        X[f"g_tm{k}"] = L(pib[t - k]) - L(pib[t - k - 1])
    X["g_media3"] = X[["g_tm1", "g_tm2", "g_tm3"]].mean(axis=1)
    X["g_desvio3"] = X[["g_tm1", "g_tm2", "g_tm3"]].std(axis=1)
    X["g_tm1_med_uf"] = X.groupby(cad["uf"])["g_tm1"].transform("median")
    X["log_pop_tm1"] = L(W["pop"][t - 1])
    X["log_pib_pc_tm1"] = X["log_pib_tm1"] - X["log_pop_tm1"]
    X["log_area_km2"] = L(cad["area_km2"])

    for k in ("agro", "ind", "adm", "serv"):
        X[f"sh_{k}_tm3"] = W[f"vab_{k}"][t - 3] / pib[t - 3]
    X["sh_impostos_tm3"] = W["impostos"][t - 3] / pib[t - 3]

    X["log_pam_valor_tm1"] = np.log1p(W["pam_valor"][t - 1])
    X["g_pam_valor"] = np.log1p(W["pam_valor"][t - 1]) - np.log1p(W["pam_valor"][t - 2])
    X["log_pam_area_tm1"] = np.log1p(W["pam_area_plantada"][t - 1])
    X["pam_intensidade"] = W["pam_valor"][t - 1] / pib[t - 1]
    X["log_bovino_tm1"] = np.log1p(W["bovino"][t - 1])
    X["g_bovino"] = np.log1p(W["bovino"][t - 1]) - np.log1p(W["bovino"][t - 2])
    X["log_bubalino_tm1"] = np.log1p(W["bubalino"][t - 1])
    X["log_suino_tm1"] = np.log1p(W["suino_total"][t - 1])
    X["log_galinaceos_tm1"] = np.log1p(W["galinaceos_total"][t - 1])
    X["log_leite_valor_tm1"] = np.log1p(W["leite_valor"][t - 1])
    X["ppm_intensidade"] = W["ppm_valor_total"][t - 1] / pib[t - 1]
    X["aqui_intensidade"] = W["aqui_valor"][t - 1] / pib[t - 1]

    for uf in UFS:                            
        X[f"uf_{uf}"] = (cad["uf"] == uf).astype(int)

    X = X.replace([np.inf, -np.inf], np.nan)
    meta = pd.DataFrame({"nome": cad["nome"], "uf": cad["uf"],
                         "ano_alvo": t, "pib_tm1": pib[t - 1]})
    if t in pib.columns:
        meta["pib_t"] = pib[t]
        meta["y_g"] = L(pib[t]) - L(pib[t - 1])
        meta["pct"] = (np.exp(meta["y_g"]) - 1) * 100
        meta["cat"] = categoria_crescimento(meta["pct"]).to_numpy()
    meta["pct_tm1"] = (np.exp(X["g_tm1"]) - 1) * 100
    meta["cat_tm1"] = categoria_crescimento(meta["pct_tm1"]).to_numpy()
    return X, meta


def montar_painel_supervisionado(W, cad, anos_alvo):
    Xs, Ms = [], []
    for t in anos_alvo:
        X, M = construir_amostras(W, cad, t)
        Xs.append(X)
        Ms.append(M)
    X = pd.concat(Xs)
    M = pd.concat(Ms)
    return X, M

def modelos_regressao():
    """{nome: (pipeline, grade de hiperparâmetros)}"""
    return {
        "Ridge": (make_pipeline(SimpleImputer(strategy="median"), RobustScaler(),
                                Ridge()),
                  {"ridge__alpha": [1, 10, 100, 1000]}),
        "Random Forest": (make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=SEED)),
            {"randomforestregressor__max_depth": [4, 8],
             "randomforestregressor__min_samples_leaf": [5, 20]}),
        "Gradient Boosting": (make_pipeline(
            HistGradientBoostingRegressor(max_iter=200, random_state=SEED)),
            {"histgradientboostingregressor__learning_rate": [0.03, 0.1],
             "histgradientboostingregressor__max_depth": [2, 4],
             "histgradientboostingregressor__min_samples_leaf": [20, 50]}),
    }


def modelos_classificacao():
    return {
        "Regressão Logística": (make_pipeline(
            SimpleImputer(strategy="median"), RobustScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced")),
            {"logisticregression__C": [0.01, 0.1, 1]}),
        "Random Forest": (make_pipeline(
            SimpleImputer(strategy="median"),
            RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED,
                                   class_weight="balanced_subsample")),
            {"randomforestclassifier__max_depth": [4, 8],
             "randomforestclassifier__min_samples_leaf": [5, 20]}),
        "Gradient Boosting": (make_pipeline(
            HistGradientBoostingClassifier(max_iter=150, random_state=SEED,
                                           class_weight="balanced")),
            {"histgradientboostingclassifier__learning_rate": [0.03, 0.1],
             "histgradientboostingclassifier__max_depth": [2, 4],
             "histgradientboostingclassifier__min_samples_leaf": [20, 50]}),
    }


def winsorizar(y, p=1):
    lo, hi = np.nanpercentile(y, [p, 100 - p])
    return np.clip(y, lo, hi)


def ajustar(modelo, params, X, M, tipo):
    from sklearn.base import clone
    m = clone(modelo).set_params(**params)
    if tipo == "reg":
        m.fit(X, winsorizar(M["y_g"].to_numpy()))
    else:
        m.fit(X, M["cat"].to_numpy())
    return m


def pib_previsto(M, g_prev):
    return M["pib_tm1"].to_numpy() * np.exp(g_prev)


def metricas_regressao(M, g_prev):
    pib_hat = pib_previsto(M, g_prev)
    pct_hat = (np.exp(g_prev) - 1) * 100
    return {
        "R2 (PIB)": r2_score(M["pib_t"], pib_hat),
        "MAPE (%)": 100 * mean_absolute_percentage_error(M["pib_t"], pib_hat),
        "R2 (log PIB)": r2_score(np.log(M["pib_t"]), np.log(pib_hat)),
        "R2 (cresc.)": r2_score(M["y_g"], g_prev),
        "MAE cresc. (p.p.)": float(np.mean(np.abs(M["pct"] - pct_hat))),
    }


def metricas_classificacao(y_real, y_prev):
    return {
        "F1 macro": f1_score(y_real, y_prev, average="macro", labels=CATEGORIAS,
                             zero_division=0),
        "F1 ponderado": f1_score(y_real, y_prev, average="weighted",
                                 labels=CATEGORIAS, zero_division=0),
        "Acurácia": float(np.mean(np.asarray(y_real) == np.asarray(y_prev))),
    }


def selecionar_hiperparametros(modelo, grade, X, M, tipo,
                               anos_val=(2020, 2021, 2022)):
    """
    Validação temporal com janela expansiva: para cada ano de validação v,
    treina com alvos < v e avalia em v. Critério: MAPE (regressão, menor melhor)
    ou F1 macro (classificação, maior melhor). Retorna (melhores_params, tabela).
    """
    linhas = []
    for params in ParameterGrid(grade):
        notas = []
        for v in anos_val:
            tr = (M["ano_alvo"] < v) & M["y_g"].notna()
            va = M["ano_alvo"] == v
            m = ajustar(modelo, params, X[tr.to_numpy()], M[tr], tipo)
            if tipo == "reg":
                g = m.predict(X[va.to_numpy()])
                notas.append(metricas_regressao(M[va], g)["MAPE (%)"])
            else:
                p = m.predict(X[va.to_numpy()])
                notas.append(metricas_classificacao(M.loc[va, "cat"], p)["F1 macro"])
        linhas.append({**{k.split("__")[-1]: val for k, val in params.items()},
                       "nota_media": float(np.mean(notas)),
                       **{f"nota_{v}": n for v, n in zip(anos_val, notas)},
                       "_params": params})
    tab = pd.DataFrame(linhas)
    melhor = tab.loc[tab["nota_media"].idxmin() if tipo == "reg"
                     else tab["nota_media"].idxmax()]
    return melhor["_params"], tab.drop(columns="_params")