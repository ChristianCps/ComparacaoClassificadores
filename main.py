"""Executa o experimento completo.

Uso:
    python main.py --data "data/Training Dataset.csv"            # roda todas as etapas
    python main.py --etapa aninhada --tempo-max 250              # uma etapa (retomável)

Etapas (em ordem): holdout, explicacao, extras, aninhada, final.
Os resultados intermediários ficam em resultados/_cache e permitem retomar a execução.
"""
import argparse
import json
import pickle
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn

from src import config as C
from src import graficos as G
from src.avaliacao import (avaliar_holdout, curva_aprendizado, experimento_vazamento,
                           importancia_permutacao, limite_da_grade, validacao_aninhada)
from src.carregar_dados import carregar
from src.estatistica import comparacoes_aninhadas, comparacoes_mcnemar
from src.pre_processamento import particao_holdout

ETAPAS = ["holdout", "explicacao", "extras", "aninhada", "final"]
log = lambda m: print(m, flush=True)


def _salvar(obj, caminho):
    with open(caminho, "wb") as f:
        pickle.dump(obj, f)


def _carregar(caminho):
    with open(caminho, "rb") as f:
        return pickle.load(f)


def etapa_holdout(a, out, cache, d, n_boot):
    log("[holdout] Avaliação em conjunto de teste independente")
    X, y, g = d["X"], d["y"], d["grupos"]
    i_tr, i_te = particao_holdout(X, y, g)
    assert not set(g[i_tr]) & set(g[i_te]), "vazamento de grupos entre treino e teste!"
    res = avaliar_holdout(X, y, g, i_tr, i_te, a.jobs, n_boot, log)
    yte = y[i_te]

    linhas = []
    for nome in C.MODELOS + ["Baseline (classe majoritária)"]:
        r = res[nome]
        m = r["metricas_teste"]
        linha = {"Modelo": nome, "Acurácia": m["acuracia"], "Precisão (phishing)": m["precisao"],
                 "Recall (phishing)": m["recall"], "F1 (phishing)": m["f1"],
                 "Especificidade": m["especificidade"], "ROC-AUC": m["roc_auc"]}
        if "ic" in r:
            for k, rot in [("acuracia", "Acurácia"), ("f1", "F1"), ("roc_auc", "ROC-AUC"),
                           ("recall", "Recall"), ("precisao", "Precisão")]:
                linha[f"{rot} IC95 inf"], linha[f"{rot} IC95 sup"] = r["ic"][k]
            linha.update({
                "F1 treino": r["metricas_treino"]["f1"],
                "Acurácia treino": r["metricas_treino"]["acuracia"],
                "F1 CV (busca) média": r["f1_cv_media"], "F1 CV (busca) desvio padrão": r["f1_cv_dp"],
                "Parâmetros": json.dumps({k.replace("model__", ""): v for k, v in
                                          r["melhores_params"].items()}, ensure_ascii=False),
                "Configurações avaliadas": r["n_configuracoes"],
                "Tempo busca (s)": r["tempo_busca_s"], "Tempo treino final (s)": r["tempo_treino_s"],
                "Tempo predição teste (ms)": r["tempo_predicao_ms"],
                "Tempo predição por amostra (µs)": r["tempo_predicao_us_por_amostra"]})
        linhas.append(linha)
    pd.DataFrame(linhas).to_csv(out / "metricas_modelos.csv", index=False, encoding="utf-8")
    pd.DataFrame({"y_real": yte, **{n: res[n]["pred"] for n in C.MODELOS}}).to_csv(
        out / "predicoes_teste.csv", index=False)
    comparacoes_mcnemar(yte, {n: res[n]["pred"] for n in C.MODELOS}).to_csv(
        out / "testes_mcnemar.csv", index=False)
    avisos = {n: limite_da_grade(res[n]["melhores_params"], C.GRADES[n]) for n in C.MODELOS}
    log(f"   Parâmetros na borda da grade: {avisos}")
    _salvar({"res": res, "i_tr": i_tr, "i_te": i_te, "avisos": avisos}, cache / "holdout.pkl")


def etapa_explicacao(a, out, cache, d, n_perm):
    log("[explicacao] Coeficientes, importâncias e permutação")
    h = _carregar(cache / "holdout.pkl")
    res, i_te = h["res"], h["i_te"]
    atributos = d["atributos"]
    lr = res["Regressão Logística"]["modelo"].named_steps["model"]
    pd.DataFrame({"atributo": atributos, "coeficiente": lr.coef_[0]}).sort_values(
        "coeficiente", key=abs, ascending=False).to_csv(out / "coeficientes_logistica.csv", index=False)
    arv = res["Árvore de Decisão"]["modelo"].named_steps["model"]
    pd.DataFrame({"atributo": atributos, "importancia": arv.feature_importances_}).sort_values(
        "importancia", ascending=False).to_csv(out / "importancia_arvore.csv", index=False)
    importancia_permutacao(res, d["X"][i_te], d["y"][i_te], atributos, n_perm).to_csv(
        out / "importancia_permutacao.csv", index=False)


def etapa_extras(a, out, cache, d):
    log("[extras] Curva de aprendizado e experimento de vazamento")
    h = _carregar(cache / "holdout.pkl")
    res = h["res"]
    X, y, g = d["X"], d["y"], d["grupos"]
    curva_aprendizado(res, X, y, h["i_tr"], h["i_te"], n_sementes=2 if a.rapido else 5).to_csv(
        out / "curva_aprendizado.csv", index=False)
    melhores = {n: res[n]["melhores_params"] for n in C.MODELOS}
    experimento_vazamento(d["original"], X, y, g, melhores, d["atributos"]).to_csv(
        out / "sensibilidade_duplicatas.csv", index=False)


def etapa_aninhada(a, out, cache, d, repeticoes):
    log(f"[aninhada] CV aninhada {repeticoes} x {C.N_FOLDS_EXTERNA} folds")
    sc, escolhas, concluido = validacao_aninhada(
        d["X"], d["y"], d["grupos"], repeticoes, a.jobs, log,
        checkpoint=cache / "aninhada.pkl", tempo_max=a.tempo_max)
    if not concluido:
        log("   >> ainda incompleta: execute novamente esta etapa para continuar")
        return False
    sc.to_csv(out / "cv_aninhada_scores.csv", index=False)
    pd.DataFrame([{"modelo": m, "configuracao": k, "vezes_escolhida": v}
                  for m, c in escolhas.items() for k, v in c.most_common()]
                 ).to_csv(out / "hiperparametros_cv_aninhada.csv", index=False)
    razao = float((sc.tamanho_teste / sc.tamanho_treino).mean())
    glob, pares = comparacoes_aninhadas(sc, razao)
    pares.to_csv(out / "testes_estatisticos.csv", index=False)
    resumo = (sc.groupby("modelo")[["acuracia", "precisao", "recall", "f1", "roc_auc"]]
              .agg(["mean", "std"]).reindex(C.MODELOS))
    resumo.columns = [f"{m}_{s}" for m, s in resumo.columns]
    resumo.reset_index().to_csv(out / "cv_aninhada_resumo.csv", index=False)
    _salvar({"friedman": glob, "razao": razao, "repeticoes": repeticoes}, cache / "aninhada_testes.pkl")
    return True


def etapa_final(a, out, cache, d):
    log("[final] Figuras e resumo")
    h = _carregar(cache / "holdout.pkl")
    res, i_te = h["res"], h["i_te"]
    yte = d["y"][i_te]
    G.comparacao_modelos(res, out / "comparacao_modelos.png")
    G.curvas_roc(res, yte, out / "curvas_roc.png")
    G.matrizes_confusao(res, yte, out / "matrizes_confusao.png")
    G.boxplot_aninhada(pd.read_csv(out / "cv_aninhada_scores.csv"), out / "boxplot_cv_aninhada.png")
    G.importancia_permutacao_fig(pd.read_csv(out / "importancia_permutacao.csv"),
                                 out / "importancia_permutacao.png")
    G.coeficientes_logistica_fig(pd.read_csv(out / "coeficientes_logistica.csv"),
                                 out / "coeficientes_logistica.png")
    G.importancia_arvore_fig(pd.read_csv(out / "importancia_arvore.csv"), out / "importancia_arvore.png")
    G.curva_aprendizado_fig(pd.read_csv(out / "curva_aprendizado.csv"), out / "curva_aprendizado.png")
    G.custo_vs_desempenho(res, out / "custo_vs_desempenho.png")
    t = _carregar(cache / "aninhada_testes.pkl")
    resumo = {
        "dados": d["resumo"],
        "particao": {"treino": int(len(h["i_tr"])), "teste": int(len(i_te)),
                     "phishing_teste": int((yte == -1).sum()), "legitimo_teste": int((yte == 1).sum())},
        "sementes": {"holdout": C.SEMENTE_HOLDOUT, "cv_interna": C.SEMENTE_CV_INTERNA,
                     "cv_externa_base": C.SEMENTE_CV_EXTERNA, "geral": C.SEMENTE_GERAL},
        "grades": C.GRADES,
        "parametros_selecionados": {n: res[n]["melhores_params"] for n in C.MODELOS},
        "parametros_na_borda_da_grade": h["avisos"],
        "cv_aninhada": {"repeticoes": t["repeticoes"], "folds_externos": C.N_FOLDS_EXTERNA,
                        "folds_internos": C.N_FOLDS_INTERNA_ANINHADA,
                        "razao_teste_treino": t["razao"], "friedman": t["friedman"]},
        "ambiente": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                     "sistema": platform.platform()},
    }
    with open(out / "resumo_experimento.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, ensure_ascii=False, indent=2, default=str)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(C.RAIZ / "data" / "Training Dataset.csv"))
    ap.add_argument("--saida", default=str(C.RAIZ / "resultados"))
    ap.add_argument("--etapa", default="todas", choices=["todas"] + ETAPAS)
    ap.add_argument("--repeticoes", type=int, default=C.N_REPETICOES_ANINHADA)
    ap.add_argument("--jobs", type=int, default=1, help="processos paralelos (-1 = todos)")
    ap.add_argument("--tempo-max", type=float, default=None,
                    help="orçamento (s) da etapa 'aninhada'; ao estourar, salva e sai")
    ap.add_argument("--rapido", action="store_true", help="execução curta para teste")
    a = ap.parse_args()
    out = Path(a.saida); out.mkdir(parents=True, exist_ok=True)
    cache = out / "_cache"; cache.mkdir(exist_ok=True)
    n_boot, n_perm = (200, 2) if a.rapido else (C.N_BOOTSTRAP, C.N_REPETICOES_PERMUTACAO)
    repeticoes = 1 if a.rapido else a.repeticoes

    d = carregar(a.data)
    (out / "resumo_dados.json").write_text(
        json.dumps(d["resumo"], ensure_ascii=False, indent=2), encoding="utf-8")
    etapas = ETAPAS if a.etapa == "todas" else [a.etapa]
    for e in etapas:
        t0 = time.time()
        if e == "holdout": etapa_holdout(a, out, cache, d, n_boot)
        elif e == "explicacao": etapa_explicacao(a, out, cache, d, n_perm)
        elif e == "extras": etapa_extras(a, out, cache, d)
        elif e == "aninhada":
            if not etapa_aninhada(a, out, cache, d, repeticoes):
                return
        elif e == "final": etapa_final(a, out, cache, d)
        log(f"   etapa '{e}' em {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
