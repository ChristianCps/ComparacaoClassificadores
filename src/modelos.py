"""Definição dos classificadores. A padronização fica DENTRO do Pipeline,
de modo que o scaler é ajustado apenas nos dados de treino de cada fold."""
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


def construir_pipelines():
    return {
        "Regressão Logística": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000))]),
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier())]),
        # Árvores não dependem da escala dos atributos: sem padronização.
        "Árvore de Decisão": Pipeline([
            ("model", DecisionTreeClassifier(random_state=0))]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC())]),
    }


def baseline():
    """Referência trivial (sempre prevê a classe majoritária do treino)."""
    return DummyClassifier(strategy="most_frequent")
