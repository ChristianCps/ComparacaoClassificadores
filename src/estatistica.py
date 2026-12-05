"""Testes estatísticos para comparar classificadores."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats


def holm(p_valores):
    """Correção de Holm-Bonferroni (retorna p-valores ajustados)."""
    p = np.asarray(p_valores, dtype=float)
    m = len(p)
    ordem = np.argsort(p)
    ajustado = np.empty(m)
    maximo = 0.0
    for i, idx in enumerate(ordem):
        maximo = max(maximo, (m - i) * p[idx])
        ajustado[idx] = min(1.0, maximo)
    return ajustado


def mcnemar_exato(y, pred_a, pred_b):
    """Teste de McNemar exato (binomial) sobre as predições de dois modelos."""
    a_ok, b_ok = pred_a == y, pred_b == y
    b = int(np.sum(a_ok & ~b_ok))    # A acerta, B erra
    c = int(np.sum(~a_ok & b_ok))    # A erra, B acerta
    n = b + c
    p = 1.0 if n == 0 else stats.binomtest(min(b, c), n, 0.5).pvalue
    return b, c, p


def teste_t_corrigido(diferencas, razao_teste_treino):
    """Teste t reamostrado corrigido (Nadeau e Bengio, 2003)."""
    d = np.asarray(diferencas, dtype=float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt(var * (1.0 / k + razao_teste_treino))
    return float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def comparacoes_aninhadas(scores, razao_teste_treino, coluna="f1"):
    """Friedman global + Wilcoxon e t corrigido pareados (ambos com Holm).

    `scores` é um DataFrame longo com colunas: modelo, repeticao, fold, <coluna>.
    """
    larga = scores.pivot_table(index=["repeticao", "fold"], columns="modelo", values=coluna)
    modelos = list(larga.columns)
    friedman = stats.friedmanchisquare(*[larga[m] for m in modelos])
    linhas = []
    for a, b in combinations(modelos, 2):
        d = larga[a] - larga[b]
        try:
            p_w = stats.wilcoxon(larga[a], larga[b]).pvalue
        except ValueError:
            p_w = 1.0
        t, p_t = teste_t_corrigido(d, razao_teste_treino)
        linhas.append({"modelo_a": a, "modelo_b": b, "diferenca_media_a_menos_b": d.mean(),
                       "wilcoxon_p": p_w, "t_corrigido": t, "t_corrigido_p": p_t})
    df = pd.DataFrame(linhas)
    df["wilcoxon_p_holm"] = holm(df["wilcoxon_p"])
    df["t_corrigido_p_holm"] = holm(df["t_corrigido_p"])
    return {"friedman_estatistica": float(friedman.statistic),
            "friedman_p": float(friedman.pvalue), "n_blocos": int(len(larga))}, df


def comparacoes_mcnemar(y_teste, predicoes):
    """McNemar exato para todos os pares + Holm."""
    linhas = []
    for a, b in combinations(predicoes.keys(), 2):
        so_a, so_b, p = mcnemar_exato(y_teste, predicoes[a], predicoes[b])
        linhas.append({"modelo_a": a, "modelo_b": b, "so_a_acerta": so_a,
                       "so_b_acerta": so_b, "mcnemar_p": p})
    df = pd.DataFrame(linhas)
    df["mcnemar_p_holm"] = holm(df["mcnemar_p"])
    return df
