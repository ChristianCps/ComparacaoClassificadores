"""Partições de dados e validadores cruzados (sempre estratificados por grupo)."""
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C


def particao_holdout(X, y, grupos):
    """Primeira partição de um StratifiedGroupKFold(5) = ~20% para teste."""
    sgkf = StratifiedGroupKFold(n_splits=C.N_FOLDS_HOLDOUT, shuffle=True,
                                random_state=C.SEMENTE_HOLDOUT)
    return next(sgkf.split(X, y, grupos))


def cv_interna(n_folds, semente=C.SEMENTE_CV_INTERNA):
    return StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=semente)


def cv_externa(repeticao):
    return StratifiedGroupKFold(n_splits=C.N_FOLDS_EXTERNA, shuffle=True,
                                random_state=C.SEMENTE_CV_EXTERNA + repeticao)
