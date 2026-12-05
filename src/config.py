"""Configurações centrais do experimento (sementes, grades e nomes)."""
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
ALVO = "Result"                 # -1 = phishing, 1 = legítimo
CLASSE_POSITIVA = -1            # phishing é a classe de interesse
NOMES_CLASSES = {-1: "Phishing", 1: "Legítimo"}

SEMENTE_HOLDOUT = 42            # partição treino/teste
SEMENTE_CV_INTERNA = 123        # validação cruzada do GridSearchCV
SEMENTE_CV_EXTERNA = 1000       # base das sementes da CV aninhada
SEMENTE_GERAL = 0               # bootstrap, permutação, curva de aprendizado

N_FOLDS_HOLDOUT = 5             # 1 fold (20%) vira conjunto de teste
N_FOLDS_INTERNA_HOLDOUT = 5
N_FOLDS_EXTERNA = 5
N_FOLDS_INTERNA_ANINHADA = 3
N_REPETICOES_ANINHADA = 5       # 5 x 5 = 25 estimativas por modelo
N_BOOTSTRAP = 2000
N_REPETICOES_PERMUTACAO = 10

MODELOS = ["Regressão Logística", "KNN", "Árvore de Decisão", "SVM"]

# Grades de hiperparâmetros (prefixo "model__" refere-se ao estimador no Pipeline)
GRADES = {
    "Regressão Logística": {
        "model__C": [0.001, 0.01, 0.1, 1, 10, 100],
    },
    "KNN": {
        "model__n_neighbors": [1, 3, 5, 7, 9, 11, 15, 21, 31],
        "model__metric": ["euclidean", "manhattan"],
        "model__weights": ["uniform", "distance"],
    },
    "Árvore de Decisão": {
        "model__max_depth": [3, 5, 7, 10, 15, 20, None],
        "model__criterion": ["gini", "entropy"],
        "model__min_samples_leaf": [1, 2, 5],
    },
    "SVM": [
        {"model__kernel": ["linear"], "model__C": [0.01, 0.1, 1, 10]},
        {"model__kernel": ["rbf"], "model__C": [0.1, 1, 10, 100],
         "model__gamma": ["scale", 0.003, 0.01, 0.1, 0.3]},
    ],
}
