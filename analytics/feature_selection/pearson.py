import numpy as np
from scipy import stats

from analytics.feature_selection.common import feature_meta, rank_rows_dataframe

METHOD_INFO = {
    "key": "pearson",
    "short": "Pearson",
    "name": "Correlação de Pearson",
    "criterion": "|r| (magnitude da correlação linear)",
    "direction": "Maior |r| -> maior prioridade (Top 1)",
    "formula": "r = Σ(xᵢ − x̄)(yᵢ − ȳ) / √[Σ(xᵢ − x̄)² · Σ(yᵢ − ȳ)²]",
    "criterion_short": "|r|",
    "ascending": False,
    "bands": [
        ("r ≥ +0,5", "Relação linear positiva forte"),
        ("+0,2 ≤ r < +0,5", "Relação linear positiva fraca/moderada"),
        ("|r| < 0,2", "Ausência de relação linear significativa"),
        ("−0,5 < r ≤ −0,2", "Relação linear negativa fraca/moderada"),
        ("r ≤ −0,5", "Relação linear negativa forte"),
    ],
}


def _classify_linear(r_value):
    if not np.isfinite(r_value):
        return "Indefinida"
    abs_r = abs(r_value)
    if abs_r < 0.2:
        return "Ausência de relação linear significativa"
    if abs_r < 0.5:
        strength = "Relação linear fraca/moderada"
    else:
        strength = "Relação linear forte"
    direction = "positiva" if r_value > 0 else "negativa"
    return f"{strength} ({direction})"


def evaluate(X, y):
    """Módulo independente: avalia relação linear entre cada variável independente e o alvo via Pearson."""
    rows = []
    y_arr = y.to_numpy(dtype=float)

    for col in X.columns:
        x_arr = X[col].to_numpy(dtype=float)
        if np.std(x_arr, ddof=1) == 0 or np.std(y_arr, ddof=1) == 0:
            r_val, p_val = np.nan, np.nan
        else:
            r_val, p_val = stats.pearsonr(x_arr, y_arr)

        rows.append({
            **feature_meta(col),
            "Pearson (r)": float(r_val) if np.isfinite(r_val) else np.nan,
            "|r| (critério)": float(abs(r_val)) if np.isfinite(r_val) else np.nan,
            "p-value": float(p_val) if np.isfinite(p_val) else np.nan,
            "Classificação": _classify_linear(r_val),
        })

    table = rank_rows_dataframe(rows, sort_col="|r| (critério)", ascending=False)
    return {
        **METHOD_INFO,
        "score_col": "|r| (critério)",
        "table": table,
        "criteria_notes": (
            "Ordena pelo valor absoluto do coeficiente de correlação linear de Pearson (|r|). "
            "Valores próximos de +1 indicam relação linear positiva forte; próximos de -1 indicam "
            "relação linear negativa forte; próximos de 0 indicam ausência de relação linear significativa."
        ),
    }
