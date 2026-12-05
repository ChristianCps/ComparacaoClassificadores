"""Geração das figuras do experimento."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_curve

from . import config as C

COR = {"Regressão Logística": "#1f77b4", "KNN": "#ff7f0e",
       "Árvore de Decisão": "#2ca02c", "SVM": "#d62728"}
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


def _salvar(fig, caminho):
    fig.tight_layout()
    fig.savefig(caminho, dpi=200)
    plt.close(fig)


def comparacao_modelos(res, caminho):
    fig, eixos = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, chave, titulo in zip(eixos, ["acuracia", "f1"], ["Acurácia", "F1 (phishing)"]):
        for i, nome in enumerate(C.MODELOS):
            v = res[nome]["metricas_teste"][chave]
            lo, hi = res[nome]["ic"][chave]
            ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], fmt="o", color=COR[nome],
                        capsize=4, markersize=7)
            ax.text(v, i - 0.28, f"{v:.3f}", ha="center", fontsize=9)
        ax.set_title(titulo)
        ax.set_yticks(range(len(C.MODELOS)))
        ax.set_yticklabels(C.MODELOS)
        ax.set_ylim(len(C.MODELOS) - 0.4, -0.6)
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlabel("Valor no conjunto de teste (IC 95% por bootstrap)")
    _salvar(fig, caminho)


def curvas_roc(res, y_teste, caminho):
    fig, ax = plt.subplots(figsize=(5.8, 5))
    for nome in C.MODELOS:
        fpr, tpr, _ = roc_curve((y_teste == C.CLASSE_POSITIVA).astype(int), res[nome]["escore"])
        ax.plot(fpr, tpr, color=COR[nome],
                label=f"{nome} (AUC = {res[nome]['metricas_teste']['roc_auc']:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Taxa de falsos positivos")
    ax.set_ylabel("Taxa de verdadeiros positivos")
    ax.set_title("Curvas ROC – classe phishing")
    ax.legend(loc="lower right", fontsize=8.5)
    ax.grid(alpha=0.3)
    _salvar(fig, caminho)


def matrizes_confusao(res, y_teste, caminho):
    fig, eixos = plt.subplots(2, 2, figsize=(7, 6))
    nomes = [C.NOMES_CLASSES[-1], C.NOMES_CLASSES[1]]
    for ax, nome in zip(eixos.ravel(), C.MODELOS):
        cm = confusion_matrix(y_teste, res[nome]["pred"], labels=[-1, 1])
        pct = cm / cm.sum(axis=1, keepdims=True)
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, f"{cm[i, j]}\n({100 * pct[i, j]:.1f}%)", ha="center", va="center",
                        color="white" if pct[i, j] > 0.5 else "black", fontsize=10)
        ax.set_xticks([0, 1]); ax.set_xticklabels(nomes)
        ax.set_yticks([0, 1]); ax.set_yticklabels(nomes)
        ax.set_xlabel("Previsto"); ax.set_ylabel("Real")
        ax.set_title(nome)
        for s in ax.spines.values():
            s.set_visible(False)
    _salvar(fig, caminho)


def boxplot_aninhada(scores, caminho):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    dados = [scores.loc[scores.modelo == m, "f1"].to_numpy() for m in C.MODELOS]
    bp = ax.boxplot(dados, tick_labels=C.MODELOS, patch_artist=True, widths=0.55)
    for patch, m in zip(bp["boxes"], C.MODELOS):
        patch.set_facecolor(COR[m]); patch.set_alpha(0.6)
    rng = np.random.default_rng(0)
    for i, d in enumerate(dados, start=1):
        ax.scatter(rng.normal(i, 0.05, len(d)), d, s=10, color="black", alpha=0.5, zorder=3)
    ax.set_ylabel("F1 (phishing) por fold externo")
    ax.set_title("Validação cruzada aninhada repetida")
    ax.grid(axis="y", alpha=0.3)
    _salvar(fig, caminho)


def importancia_permutacao_fig(df, caminho, top=10):
    fig, eixos = plt.subplots(2, 2, figsize=(10, 7))
    for ax, nome in zip(eixos.ravel(), C.MODELOS):
        d = df[df.modelo == nome].nlargest(top, "queda_f1_media").iloc[::-1]
        ax.barh(d.atributo, d.queda_f1_media, xerr=d.queda_f1_dp, color=COR[nome], alpha=0.85,
                capsize=2)
        ax.set_title(nome)
        ax.set_xlabel("Queda média no F1")
    _salvar(fig, caminho)


def coeficientes_logistica_fig(df, caminho, top=12):
    d = df.reindex(df.coeficiente.abs().sort_values(ascending=False).index).head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(d.atributo, d.coeficiente, color=np.where(d.coeficiente > 0, "#2ca02c", "#d62728"))
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("Coeficiente (atributos padronizados; positivo = mais associado a Legítimo)")
    ax.set_title("Regressão Logística – maiores coeficientes")
    _salvar(fig, caminho)


def importancia_arvore_fig(df, caminho, top=12):
    d = df.nlargest(top, "importancia").iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.barh(d.atributo, d.importancia, color=COR["Árvore de Decisão"])
    ax.set_xlabel("Importância (redução de impureza)")
    ax.set_title("Árvore de Decisão – atributos mais importantes")
    _salvar(fig, caminho)


def curva_aprendizado_fig(df, caminho):
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for nome in C.MODELOS:
        g = df[df.modelo == nome].groupby("n_treino")["f1_teste"].agg(["mean", "std"]).fillna(0)
        ax.plot(g.index, g["mean"], "-o", color=COR[nome], label=nome, markersize=4)
        ax.fill_between(g.index, g["mean"] - g["std"], g["mean"] + g["std"], color=COR[nome], alpha=0.15)
    ax.set_xlabel("Número de observações de treino")
    ax.set_ylabel("F1 (phishing) no conjunto de teste")
    ax.set_title("Curva de aprendizado")
    ax.legend(); ax.grid(alpha=0.3)
    _salvar(fig, caminho)


def custo_vs_desempenho(res, caminho):
    fig, ax = plt.subplots(figsize=(6, 4))
    for nome in C.MODELOS:
        x = res[nome]["tempo_predicao_us_por_amostra"]
        y = res[nome]["metricas_teste"]["f1"]
        ax.scatter(x, y, s=90, color=COR[nome])
        ax.annotate(nome, (x, y), textcoords="offset points", xytext=(6, 6), fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Tempo de predição por amostra (µs, escala log)")
    ax.set_ylabel("F1 (phishing) no teste")
    ax.set_title("Custo de predição × desempenho")
    ax.grid(alpha=0.3)
    _salvar(fig, caminho)
