from sklearn.ensemble import RandomForestRegressor

from analytics.feature_selection.common import feature_meta, rank_rows_dataframe

METHOD_INFO = {
    "key": "random_forest",
    "short": "Random Forest",
    "name": "Random Forest Feature Importance",
    "criterion": "Importância MDI (redução média de variância nas árvores)",
    "direction": "Maior Importância -> maior prioridade (Top 1)",
    "formula": "Imp(Xⱼ) = (1/T) Σₜ Σ_{m ∈ nós(Xⱼ)} p(m) · ΔMSE(m)",
    "criterion_short": "Importância",
    "ascending": False,
    "bands": [
        ("Imp ≥ 2/p", "Importância alta (mais que o dobro da média uniforme)"),
        ("1/p ≤ Imp < 2/p", "Importância acima da média uniforme"),
        ("Imp < 1/p", "Importância abaixo da média uniforme"),
    ],
}


def _classify_importance(imp, n_features):
    uniform = 1.0 / max(1, n_features)
    if imp >= 2 * uniform:
        return "Importância alta (≥ 2/p)"
    if imp >= uniform:
        return "Acima da média uniforme (≥ 1/p)"
    return "Abaixo da média uniforme (< 1/p)"


def evaluate(X, y, random_state=42, n_estimators=200):
    """Módulo independente: calcula importância não linear e interações via Random Forest."""
    X_mat = X.to_numpy(dtype=float)
    y_vec = y.to_numpy(dtype=float)
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=6,
        min_samples_leaf=2,
        oob_score=True,
        random_state=random_state,
        n_jobs=1,
    )
    model.fit(X_mat, y_vec)
    importances = model.feature_importances_
    r2_train = float(model.score(X_mat, y_vec))
    r2_oob = float(model.oob_score_)
    n_features = X.shape[1]

    rows = []
    for idx, col in enumerate(X.columns):
        imp = float(importances[idx])
        rows.append({
            **feature_meta(col),
            "Importância (critério)": imp,
            "Importância (%)": 100.0 * imp,
            "Classificação": _classify_importance(imp, n_features),
        })

    table = rank_rows_dataframe(rows, sort_col="Importância (critério)", ascending=False)
    return {
        **METHOD_INFO,
        "score_col": "Importância (critério)",
        "r2_fit": r2_train,
        "r2_oob": r2_oob,
        "table": table,
        "criteria_notes": (
            f"Ordena pela importância média de redução de impureza (variância/MSE) em {n_estimators} "
            f"árvores de decisão. R² fora da amostra (out-of-bag) = {r2_oob:.3f}; o R² no treino "
            f"({r2_train:.3f}) é otimista e não deve ser usado como desempenho. Captura não linearidades "
            "e interações sem exigir relação linear, mas a importância MDI é calculada no treino e tende "
            "a favorecer variáveis contínuas com muitos valores distintos — por isso o sistema também "
            "oferece a Permutation Importance validada fora da amostra."
        ),
    }
