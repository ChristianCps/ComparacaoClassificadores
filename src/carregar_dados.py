"""Leitura, inspeção e limpeza da base Phishing Websites."""
import numpy as np
import pandas as pd

from .config import ALVO


def carregar(caminho):
    """Lê o CSV, remove duplicatas exatas e cria grupos por vetor de atributos.

    Retorna um dicionário com a base original, a base sem duplicatas, X, y,
    os grupos e um resumo da inspeção.
    """
    original = pd.read_csv(caminho)
    atributos = [c for c in original.columns if c != ALVO]

    n_dup = int(original.duplicated().sum())
    unica = original.drop_duplicates().reset_index(drop=True)

    # Observações com o MESMO vetor de atributos (mesmo com rótulos distintos)
    # formam um grupo, para nunca ficarem separadas entre treino e teste.
    grupos = unica.groupby(atributos, sort=False).ngroup().to_numpy()
    n_rotulos = unica.groupby(atributos, sort=False)[ALVO].transform("nunique")
    vetores_conflitantes = unica.loc[n_rotulos > 1].drop_duplicates(atributos).shape[0]

    resumo = {
        "registros_originais": int(len(original)),
        "atributos": len(atributos),
        "valores_ausentes": int(original.isna().sum().sum()),
        "duplicatas_exatas": n_dup,
        "percentual_duplicatas": round(100 * n_dup / len(original), 2),
        "registros_unicos": int(len(unica)),
        "classe_phishing": int((unica[ALVO] == -1).sum()),
        "classe_legitimo": int((unica[ALVO] == 1).sum()),
        "vetores_unicos": int(len(np.unique(grupos))),
        "vetores_conflitantes": int(vetores_conflitantes),
        "linhas_em_vetores_conflitantes": int((n_rotulos > 1).sum()),
        "limite_superior_acuracia": round(1 - vetores_conflitantes / len(unica), 4),
        "valores_por_atributo": {a: sorted(map(int, original[a].unique())) for a in atributos},
    }
    return {
        "original": original,
        "unica": unica,
        "atributos": atributos,
        "X": unica[atributos].to_numpy(),
        "y": unica[ALVO].to_numpy(),
        "grupos": grupos,
        "resumo": resumo,
    }
