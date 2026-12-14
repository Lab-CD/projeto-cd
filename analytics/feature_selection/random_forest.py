from sklearn.ensemble import RandomForestRegressor

from analytics.feature_selection.common import rank_rows_dataframe
from analytics.schema import SCHEMA

METHOD_INFO = {
    "key": "random_forest",
    "name": "Random Forest Feature Importance",
    "criterion": "Importância MDI (redução média de variância nas árvores)",
    "direction": "Maior Importância -> maior prioridade (Top 1)",
    "formula": "Imp(Xⱼ) = (1/T) Σₜ Σ_{m ∈ nós(Xⱼ)} p(m) · ΔMSE(m)",
}


def evaluate(X, y, random_state=42):
    """Módulo independente: calcula importância não linear e interações via Random Forest."""
    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=2,
        random_state=random_state,
        n_jobs=1,
    )
    model.fit(X.to_numpy(dtype=float), y.to_numpy(dtype=float))
    importances = model.feature_importances_
    r2_train = float(model.score(X.to_numpy(dtype=float), y.to_numpy(dtype=float)))

    rows = []
    for idx, col in enumerate(X.columns):
        imp = float(importances[idx])
        rows.append({
            "codigo": col,
            "Variável": SCHEMA[col]["label"],
            "Sigla": SCHEMA[col]["original"],
            "Unidade": SCHEMA[col]["unit"],
            "Importância (critério)": imp,
            "Importância (%)": 100.0 * imp,
        })

    table = rank_rows_dataframe(rows, sort_col="Importância (critério)", ascending=False)
    return {
        **METHOD_INFO,
        "score_col": "Importância (critério)",
        "r2_fit": r2_train,
        "table": table,
        "criteria_notes": (
            f"Ordena pela importância média de redução de impureza (variância/MSE) em {model.n_estimators} "
            f"árvores de decisão (R² de ajuste na amostra = {r2_train:.3f}). Captura não linearidades "
            "e interações entre variáveis sem exigir relação linear."
        ),
    }
