import numpy as np
import pandas as pd

from analytics.schema import MEASUREMENTS, SCHEMA


def deterministic_exclusions_for_target(target):
    """Retorna variáveis que têm identidade aritmética exata com o alvo (vazamento direto)."""
    exclusions = {target}
    if target == "pontos":
        exclusions.update({
            "arremessos_quadra_convertidos",
            "cestas_tres_convertidas",
            "lances_livres_convertidos",
        })
    elif target == "rebotes":
        exclusions.update({"rebotes_ofensivos", "rebotes_defensivos"})
    elif target in {"arremessos_quadra_convertidos", "cestas_tres_convertidas", "lances_livres_convertidos"}:
        exclusions.add("pontos")
    elif target in {"rebotes_ofensivos", "rebotes_defensivos"}:
        exclusions.add("rebotes")
    return exclusions


def prepare_feature_matrix(dataframe, target, exclude_deterministic=True):
    """Prepara matriz X de variáveis independentes e vetor y do alvo para um recorte."""
    if target not in SCHEMA:
        raise ValueError(f"Variável alvo inválida: {target}")

    excluded = deterministic_exclusions_for_target(target) if exclude_deterministic else {target}
    candidate_features = [col for col in MEASUREMENTS if col not in excluded]

    cols = [*candidate_features, target]
    numeric_df = dataframe[cols].apply(pd.to_numeric, errors="coerce")
    valid_df = numeric_df.dropna().astype(float)

    X = valid_df[candidate_features]
    y = valid_df[target]
    return X, y, candidate_features


def rank_rows_dataframe(rows, sort_col, ascending=False):
    """Ordena linhas e atribui o Rank (1..N) de forma determinística."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(
        by=[sort_col, "Variável"],
        ascending=[ascending, True],
        na_position="last",
    ).reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df
