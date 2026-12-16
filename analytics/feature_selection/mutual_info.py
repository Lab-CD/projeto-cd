import numpy as np
from sklearn.feature_selection import mutual_info_regression

from analytics.feature_selection.common import feature_meta, rank_rows_dataframe

METHOD_INFO = {
    "key": "mutual_info",
    "short": "Inf. mútua",
    "name": "Mutual Information (Informação Mútua)",
    "criterion": "I(X; Y) em nats (dependência linear e não linear)",
    "direction": "Maior I(X; Y) -> maior prioridade (Top 1)",
    "formula": "I(X; Y) = ∬ p(x,y) · log[ p(x,y) / (p(x)p(y)) ] dx dy",
    "criterion_short": "MI",
    "ascending": False,
    "bands": [
        ("MI ≥ 50% do maior MI", "Dependência alta com o alvo"),
        ("20% ≤ MI < 50% do maior MI", "Dependência moderada"),
        ("MI < 20% do maior MI", "Dependência baixa"),
        ("MI < 0,01 nats", "Praticamente independente do alvo"),
    ],
}


def _classify_mi(score, max_mi):
    if score < 0.01 or max_mi <= 0:
        return "Praticamente independente (MI < 0,01)"
    ratio = score / max_mi
    if ratio >= 0.5:
        return "Dependência alta (≥ 50% do maior MI)"
    if ratio >= 0.2:
        return "Dependência moderada (20–50% do maior MI)"
    return "Dependência baixa (< 20% do maior MI)"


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
    max_mi = float(np.max(mi_scores)) if len(mi_scores) else 0.0

    rows = []
    for idx, col in enumerate(X.columns):
        score = float(mi_scores[idx])
        share = (100.0 * score / total_mi) if total_mi > 0 else 0.0
        rows.append({
            **feature_meta(col),
            "MI (nats) (critério)": score,
            "Participação (%)": share,
            "Classificação": _classify_mi(score, max_mi),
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
