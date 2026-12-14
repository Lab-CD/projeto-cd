import numpy as np
from sklearn.feature_selection import mutual_info_regression

from analytics.feature_selection.common import rank_rows_dataframe
from analytics.schema import SCHEMA

METHOD_INFO = {
    "key": "mutual_info",
    "name": "Mutual Information (Informação Mútua)",
    "criterion": "I(X; Y) em nats (dependência linear e não linear)",
    "direction": "Maior I(X; Y) -> maior prioridade (Top 1)",
    "formula": "I(X; Y) = ∬ p(x,y) · log[ p(x,y) / (p(x)p(y)) ] dx dy",
}


def evaluate(X, y, random_state=42):
    """Módulo independente: estima a Informação Mútua entre cada preditor e o alvo."""
    X_mat = X.to_numpy(dtype=float)
    y_vec = y.to_numpy(dtype=float)

    mi_scores = mutual_info_regression(
        X_mat,
        y_vec,
        n_neighbors=3,
        random_state=random_state,
    )
    total_mi = float(np.sum(mi_scores))

    rows = []
    for idx, col in enumerate(X.columns):
        score = float(mi_scores[idx])
        share = (100.0 * score / total_mi) if total_mi > 0 else 0.0
        rows.append({
            "codigo": col,
            "Variável": SCHEMA[col]["label"],
            "Sigla": SCHEMA[col]["original"],
            "Unidade": SCHEMA[col]["unit"],
            "MI (nats) (critério)": score,
            "Participação (%)": share,
        })

    table = rank_rows_dataframe(rows, sort_col="MI (nats) (critério)", ascending=False)
    return {
        **METHOD_INFO,
        "score_col": "MI (nats) (critério)",
        "table": table,
        "criteria_notes": (
            "Ordena pela estimativa não paramétrica da Informação Mútua I(X; Y) baseada em k-vizinhos "
            "próximos (Kraskov et al.). Valores maiores indicam maior redução de incerteza sobre o alvo Y "
            "ao observar X, capturando relações não lineares que passam despercebidas pelo Pearson."
        ),
    }
