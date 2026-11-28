"""
coleta_dados.py
Coleta, via API do SIDRA/IBGE, os dados municipais da Região Norte do Brasil
usados no Trabalho 2 (previsão do PIB municipal de 2024).

Uso:   py coleta_dados.py        (Windows)

Saída: pasta dados_brutos/ com um CSV por fonte. Se um CSV já existir, a
coleta daquela fonte é pulada (apague o arquivo para baixar de novo).
Requisitos: requests, pandas
"""
import os
import time

import pandas as pd
import requests

BASE = "https://apisidra.ibge.gov.br/values"
SAIDA = "dados_brutos"
UFS = {"11": "RO", "12": "AC", "13": "AM", "14": "RR",
       "15": "PA", "16": "AP", "17": "TO"}   
ANOS = list(range(2010, 2024))               


def sidra(path, tentativas=4):
    url = f"{BASE}/{path}"
    ultimo_erro = None
    for i in range(tentativas):
        try:
            r = requests.get(url, timeout=180)
            if r.ok:
                dados = r.json()
                if len(dados) <= 1:
                    return pd.DataFrame()
                return pd.DataFrame(dados[1:]).rename(columns=dados[0])
            ultimo_erro = f"HTTP {r.status_code}: {r.text[:200]}"
        except requests.RequestException as e:
            ultimo_erro = str(e)
        time.sleep(2 ** i)
    raise RuntimeError(f"Falha em {url}\n{ultimo_erro}")


def blocos(lista, tam):
    for i in range(0, len(lista), tam):
        yield lista[i:i + tam]


def coleta(nome, tabela, variaveis, periodos, classif="", bloco_anos=None):
    """
    nome       : nome do arquivo de saída (sem extensão)
    tabela     : número da tabela SIDRA
    variaveis  : string, ex. '37,498' ou 'all'
    periodos   : 'all' ou lista de anos
    classif    : trecho opcional, ex. '/c79/all'
    bloco_anos : se informado, divide a consulta em blocos de N anos
                 (evita estourar o limite de valores por requisição)
    """
    arq = os.path.join(SAIDA, f"{nome}.csv")
    if os.path.exists(arq):
        print(f"[pulando] {arq} já existe")
        return
    partes = []
    for cod, uf in UFS.items():
        if bloco_anos and periodos != "all":
            lotes = [",".join(map(str, b)) for b in blocos(periodos, bloco_anos)]
        elif periodos == "all":
            lotes = ["all"]
        else:
            lotes = [",".join(map(str, periodos))]
        for p in lotes:
            path = f"t/{tabela}/n6/in%20n3%20{cod}/v/{variaveis}/p/{p}{classif}"
            df = sidra(path)
            if not df.empty:
                df["UF"] = uf
                partes.append(df)
            time.sleep(0.7)
        print(f"  {nome}: {uf} ok")
    if not partes:
        print(f"[ATENÇÃO] {nome}: nenhuma linha retornada")
        return
    out = pd.concat(partes, ignore_index=True)
    out.to_csv(arq, index=False)
    mun = out["Município (Código)"].nunique() if "Município (Código)" in out else "?"
    print(f"[ok] {arq}: {out.shape[0]} linhas, {mun} municípios")


def main():
    os.makedirs(SAIDA, exist_ok=True)

    coleta("pib", 5938, "37,498,513,517,525,543,6575", ANOS, bloco_anos=7)

    coleta("populacao_estimada", 6579, "9324", "all")

    coleta("populacao_censo2022", 4714, "93,6318,614", [2022])

    coleta("pam_total", 5457, "8331,216,214,215", ANOS,
           classif="/c782/0", bloco_anos=7)

    coleta("ppm_rebanhos", 3939, "105", ANOS,
           classif="/c79/all", bloco_anos=3)

    coleta("ppm_origem_animal", 74, "106,215", ANOS,
           classif="/c80/all", bloco_anos=3)

    coleta("ppm_aquicultura_total", 3940, "4146,215", list(range(2013, 2024)),
           classif="/c654/0", bloco_anos=6)

    print("\nConcluído. Envie os CSVs da pasta 'dados_brutos' para a análise.")


if __name__ == "__main__":
    main()
