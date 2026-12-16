import numpy as np
from scipy import stats

from analytics.feature_selection.common import feature_meta, rank_rows_dataframe

METHOD_INFO = {
    "key": "spearman",
    "short": "Spearman",
    "name": "Correlação de Spearman",
    "criterion": "|ρ| (magnitude da correlação monotônica por postos)",
    "direction": "Maior |ρ| -> maior prioridade (Top 1)",
    "formula": "ρ = corr(rank(X), rank(Y))",
    "criterion_short": "|ρ|",
    "ascending": False,
    "bands": [
        ("ρ ≥ +0,5", "Associação monotônica positiva forte"),
        ("+0,2 ≤ ρ < +0,5", "Associação monotônica positiva moderada"),
        ("|ρ| < 0,2", "Associação monotônica desprezível"),
        ("−0,5 < ρ ≤ −0,2", "Associação monotônica negativa moderada"),
        ("ρ ≤ −0,5", "Associação monotônica negativa forte"),
    ],
}


def _classify_monotonic(rho_value):
    if not np.isfinite(rho_value):
        return "Indefinida"
    abs_rho = abs(rho_value)
    if abs_rho < 0.2:
        return "Associação monotônica desprezível"
    if abs_rho < 0.5:
        strength = "Associação monotônica moderada"
    else:
        strength = "Associação monotônica forte"
    direction = "positiva" if rho_value > 0 else "negativa"
    return f"{strength} ({direction})"


def evaluate(X, y):
    """Módulo independente: avalia associação monotônica por postos (ranks) via Spearman."""
    rows = []
    y_arr = y.to_numpy(dtype=float)

    for col in X.columns:
        x_arr = X[col].to_numpy(dtype=float)
        if np.std(x_arr, ddof=1) == 0 or np.std(y_arr, ddof=1) == 0:
            rho_val, p_val = np.nan, np.nan
        else:
            rho_val, p_val = stats.spearmanr(x_arr, y_arr)

        rows.append({
            **feature_meta(col),
            "Spearman (ρ)": float(rho_val) if np.isfinite(rho_val) else np.nan,
            "|ρ| (critério)": float(abs(rho_val)) if np.isfinite(rho_val) else np.nan,
            "p-value": float(p_val) if np.isfinite(p_val) else np.nan,
            "Classificação": _classify_monotonic(rho_val),
        })

    table = rank_rows_dataframe(rows, sort_col="|ρ| (critério)", ascending=False)
    return {
        **METHOD_INFO,
        "score_col": "|ρ| (critério)",
        "table": table,
        "criteria_notes": (
            "Ordena pelo módulo do coeficiente de Spearman (|ρ|), calculado sobre os postos (ranks) "
            "das observações. Captura relações monotônicas não lineares e é mais robusto a outliers "
            "do que a correlação de Pearson."
        ),
    }
