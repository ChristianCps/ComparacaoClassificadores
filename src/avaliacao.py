"""Treinamento, avaliação, custo computacional e análises complementares."""
import pickle
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             make_scorer, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold,
                                     cross_validate)

from . import config as C
from .modelos import baseline, construir_pipelines
from .pre_processamento import cv_externa, cv_interna

PHISH = C.CLASSE_POSITIVA
F1_PHISHING = make_scorer(f1_score, pos_label=PHISH)


def escore_phishing(modelo, X):
    """Escore contínuo orientado para a classe phishing (-1), para o ROC-AUC."""
    classes = list(modelo.classes_)
    if hasattr(modelo, "predict_proba"):
        return modelo.predict_proba(X)[:, classes.index(PHISH)]
    d = modelo.decision_function(X)           # positivo => classes_[1]
    return -d if classes[1] != PHISH else d


def metricas(y, pred, escore):
    tn_fp_fn_tp = confusion_matrix(y, pred, labels=[PHISH, 1]).ravel()
    tp, fn, fp, tn = tn_fp_fn_tp                # classe positiva = phishing
    return {
        "acuracia": accuracy_score(y, pred),
        "precisao": precision_score(y, pred, pos_label=PHISH, zero_division=0),
        "recall": recall_score(y, pred, pos_label=PHISH, zero_division=0),
        "f1": f1_score(y, pred, pos_label=PHISH, zero_division=0),
        "especificidade": tn / (tn + fp) if (tn + fp) else 0.0,
        "roc_auc": roc_auc_score((y == PHISH).astype(int), escore),
    }


def _metricas_rapidas(y_pos, p_pos, escore):
    """Versão vetorizada (numpy) das métricas, usada no bootstrap."""
    tp = np.sum(y_pos & p_pos); fn = np.sum(y_pos & ~p_pos)
    fp = np.sum(~y_pos & p_pos); tn = np.sum(~y_pos & ~p_pos)
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    n_pos, n_neg = y_pos.sum(), (~y_pos).sum()
    ranks = rankdata(escore)
    auc = (ranks[y_pos].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return {"acuracia": (tp + tn) / len(y_pos), "precisao": prec, "recall": rec,
            "f1": f1, "roc_auc": auc}


def intervalo_bootstrap(y, pred, escore, n_boot, semente):
    """IC 95% percentil por bootstrap das observações do conjunto de teste."""
    rng = np.random.default_rng(semente)
    n = len(y)
    y_pos, p_pos = (y == PHISH), (pred == PHISH)
    chaves = ["acuracia", "precisao", "recall", "f1", "roc_auc"]
    amostras = {k: [] for k in chaves}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y_pos[idx].all() or (~y_pos[idx]).all():
            continue
        m = _metricas_rapidas(y_pos[idx], p_pos[idx], escore[idx])
        for k in chaves:
            amostras[k].append(m[k])
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
            for k, v in amostras.items()}


def _busca(pipe, grade, cv, X, y, grupos, n_jobs):
    gs = GridSearchCV(pipe, grade, scoring=F1_PHISHING, cv=cv, refit=True, n_jobs=n_jobs)
    t0 = time.perf_counter()
    gs.fit(X, y, groups=grupos)
    return gs, time.perf_counter() - t0


def _mediana_tempo(fn, repeticoes):
    tempos = []
    for _ in range(repeticoes):
        t0 = time.perf_counter()
        fn()
        tempos.append(time.perf_counter() - t0)
    return float(np.median(tempos))


def avaliar_holdout(X, y, grupos, idx_treino, idx_teste, n_jobs=1, n_boot=C.N_BOOTSTRAP,
                    log=print):
    """GridSearchCV no treino + avaliação no teste, tempos e IC por bootstrap."""
    Xtr, ytr, gtr = X[idx_treino], y[idx_treino], grupos[idx_treino]
    Xte, yte = X[idx_teste], y[idx_teste]
    cv = cv_interna(C.N_FOLDS_INTERNA_HOLDOUT)
    resultados = {}

    for nome, pipe in construir_pipelines().items():
        log(f"  [holdout] {nome}: busca de hiperparâmetros...")
        gs, t_busca = _busca(pipe, C.GRADES[nome], cv, Xtr, ytr, gtr, n_jobs)
        melhor = gs.best_estimator_
        pred = melhor.predict(Xte)
        esc = escore_phishing(melhor, Xte)
        m_teste = metricas(yte, pred, esc)
        m_treino = metricas(ytr, melhor.predict(Xtr), escore_phishing(melhor, Xtr))
        ic = intervalo_bootstrap(yte, pred, esc, n_boot, C.SEMENTE_GERAL)
        t_treino = _mediana_tempo(lambda: clone(melhor).fit(Xtr, ytr), 5)
        t_pred = _mediana_tempo(lambda: melhor.predict(Xte), 10)
        i = gs.best_index_
        resultados[nome] = {
            "modelo": melhor, "pred": pred, "escore": esc,
            "melhores_params": gs.best_params_, "f1_cv_media": gs.cv_results_["mean_test_score"][i],
            "f1_cv_dp": gs.cv_results_["std_test_score"][i],
            "metricas_teste": m_teste, "metricas_treino": m_treino, "ic": ic,
            "tempo_busca_s": t_busca, "tempo_treino_s": t_treino,
            "tempo_predicao_ms": 1000 * t_pred,
            "tempo_predicao_us_por_amostra": 1e6 * t_pred / len(yte),
            "n_configuracoes": len(gs.cv_results_["params"]),
            "cv_results": pd.DataFrame(gs.cv_results_),
        }
        log(f"     melhor={gs.best_params_}  F1(teste)={m_teste['f1']:.4f}")

    # Referência trivial
    base = baseline().fit(Xtr, ytr)
    pb = base.predict(Xte)
    resultados["Baseline (classe majoritária)"] = {
        "metricas_teste": metricas(yte, pb, np.full(len(yte), 0.5)),
        "pred": pb}
    return resultados


def limite_da_grade(melhores_params, grade):
    """Lista hiperparâmetros numéricos cujo valor escolhido está na borda da grade.

    Para grades em lista (SVM), usa o sub-grid compatível com a configuração escolhida.
    Limites naturais (k = 1, min_samples_leaf = 1) não são considerados bordas."""
    grades = grade if isinstance(grade, list) else [grade]
    alvo = [g for g in grades
            if all(k in g and v in g[k] for k, v in melhores_params.items())]
    if not alvo:
        return []
    g = alvo[0]
    minimo_natural = {"model__n_neighbors": 1, "model__min_samples_leaf": 1}
    avisos = []
    for chave, valor in melhores_params.items():
        numericos = [v for v in g[chave] if isinstance(v, (int, float)) and v is not None]
        if len(numericos) < 3 or not isinstance(valor, (int, float)) or isinstance(valor, bool):
            continue
        if valor == max(numericos):
            avisos.append(f"{chave}={valor} (máximo da grade)")
        elif valor == min(numericos) and valor != minimo_natural.get(chave):
            avisos.append(f"{chave}={valor} (mínimo da grade)")
    return avisos


def validacao_aninhada(X, y, grupos, n_repeticoes, n_jobs=1, log=print,
                       checkpoint=None, tempo_max=None):
    """CV aninhada repetida: laço externo estima o desempenho; interno escolhe os parâmetros.

    Se `checkpoint` for informado, o progresso é salvo a cada fold externo e a execução
    pode ser retomada; `tempo_max` (s) interrompe após o fold que ultrapassar o orçamento.
    Retorna (scores, escolhas, concluido)."""
    estado = {"linhas": [], "escolhas": {n: Counter() for n in C.MODELOS}, "feitos": set()}
    if checkpoint is not None and Path(checkpoint).exists():
        with open(checkpoint, "rb") as f:
            estado = pickle.load(f)
    t0 = time.time()
    for r in range(n_repeticoes):
        for fold, (tr, te) in enumerate(cv_externa(r).split(X, y, grupos)):
            if (r, fold) in estado["feitos"]:
                continue
            cv_i = cv_interna(C.N_FOLDS_INTERNA_ANINHADA)
            for nome, pipe in construir_pipelines().items():
                gs, _ = _busca(pipe, C.GRADES[nome], cv_i, X[tr], y[tr], grupos[tr], n_jobs)
                m = gs.best_estimator_
                met = metricas(y[te], m.predict(X[te]), escore_phishing(m, X[te]))
                estado["linhas"].append({"modelo": nome, "repeticao": r, "fold": fold, **met,
                                         "tamanho_treino": len(tr), "tamanho_teste": len(te)})
                chave = str(sorted(gs.best_params_.items(), key=lambda kv: kv[0]))
                estado["escolhas"][nome][chave] += 1
            estado["feitos"].add((r, fold))
            if checkpoint is not None:
                with open(checkpoint, "wb") as f:
                    pickle.dump(estado, f)
            log(f"  [aninhada] repetição {r + 1}/{n_repeticoes}, fold {fold + 1}/{C.N_FOLDS_EXTERNA} "
                f"concluído ({len(estado['feitos'])}/{n_repeticoes * C.N_FOLDS_EXTERNA})")
            if tempo_max is not None and time.time() - t0 > tempo_max:
                return pd.DataFrame(estado["linhas"]), estado["escolhas"], \
                    len(estado["feitos"]) == n_repeticoes * C.N_FOLDS_EXTERNA
    return pd.DataFrame(estado["linhas"]), estado["escolhas"], True


def experimento_vazamento(df_original, X_u, y_u, g_u, melhores_params, atributos):
    """Compara três protocolos com os MESMOS hiperparâmetros:
    A) base original (com duplicatas) + CV aleatória;
    B) base sem duplicatas + CV aleatória;
    C) base sem duplicatas + CV agrupada por vetor de atributos (protocolo adotado)."""
    X_o = df_original[atributos].to_numpy()
    y_o = df_original[C.ALVO].to_numpy()
    cenarios = [
        ("A: com duplicatas, CV aleatória", X_o, y_o, None,
         StratifiedKFold(5, shuffle=True, random_state=C.SEMENTE_HOLDOUT)),
        ("B: sem duplicatas, CV aleatória", X_u, y_u, None,
         StratifiedKFold(5, shuffle=True, random_state=C.SEMENTE_HOLDOUT)),
        ("C: sem duplicatas, CV agrupada", X_u, y_u, g_u, cv_interna(5, C.SEMENTE_HOLDOUT)),
    ]
    linhas = []
    for nome, pipe in construir_pipelines().items():
        pipe.set_params(**melhores_params[nome])
        for rotulo, X, y, g, cv in cenarios:
            res = cross_validate(pipe, X, y, groups=g, cv=cv,
                                 scoring={"acuracia": "accuracy", "f1": F1_PHISHING})
            linhas.append({"modelo": nome, "cenario": rotulo,
                           "acuracia_media": res["test_acuracia"].mean(),
                           "acuracia_dp": res["test_acuracia"].std(ddof=1),
                           "f1_media": res["test_f1"].mean(), "f1_dp": res["test_f1"].std(ddof=1)})
    return pd.DataFrame(linhas)


def curva_aprendizado(resultados, X, y, idx_treino, idx_teste, fracoes=(0.1, 0.2, 0.4, 0.6, 0.8, 1.0),
                      n_sementes=5):
    """F1 no teste em função da fração do treino usada (subamostras aleatórias)."""
    rng = np.random.default_rng(C.SEMENTE_GERAL)
    Xte, yte = X[idx_teste], y[idx_teste]
    linhas = []
    for nome in C.MODELOS:
        base = resultados[nome]["modelo"]
        for f in fracoes:
            for s in range(n_sementes if f < 1 else 1):
                n = int(round(f * len(idx_treino)))
                sub = rng.choice(idx_treino, size=n, replace=False)
                if len(np.unique(y[sub])) < 2:
                    continue
                m = clone(base).fit(X[sub], y[sub])
                linhas.append({"modelo": nome, "fracao": f, "n_treino": n, "semente": s,
                               "f1_teste": f1_score(yte, m.predict(Xte), pos_label=PHISH)})
    return pd.DataFrame(linhas)


def importancia_permutacao(resultados, Xte, yte, atributos, n_rep):
    linhas = []
    for nome in C.MODELOS:
        r = permutation_importance(resultados[nome]["modelo"], Xte, yte, scoring=F1_PHISHING,
                                   n_repeats=n_rep, random_state=C.SEMENTE_GERAL, n_jobs=1)
        for a, mu, sd in zip(atributos, r.importances_mean, r.importances_std):
            linhas.append({"modelo": nome, "atributo": a, "queda_f1_media": mu, "queda_f1_dp": sd})
    return pd.DataFrame(linhas)
