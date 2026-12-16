import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold

from analytics.feature_selection.common import feature_meta, rank_rows_dataframe

METHOD_INFO = {
    "key": "permutation",
    "short": "Permutação",
    "name": "Permutation Importance (validação cruzada)",
    "criterion": "Queda média do R² fora da amostra ao embaralhar a variável",
    "direction": "Maior queda de R² -> maior prioridade (Top 1)",
    "formula": "PIⱼ = R²(teste) − R²(teste com Xⱼ permutada), média nos K folds e repetições",
    "criterion_short": "ΔR²",
    "ascending": False,
    "bands": [
        ("ΔR² ≥ 0,05", "Variável essencial: sem ela o modelo perde ≥ 5 p.p. de R² fora da amostra"),
        ("0,01 ≤ ΔR² < 0,05", "Contribuição moderada para a previsão"),
        ("0 < ΔR² < 0,01", "Contribuição marginal"),
        ("ΔR² ≤ 0", "Sem contribuição preditiva (embaralhar não piora o modelo)"),
    ],
}


def _classify_drop(value):
    if not np.isfinite(value) or value <= 0:
        return "Sem contribuição preditiva (ΔR² ≤ 0)"
    if value >= 0.05:
        return "Essencial (ΔR² ≥ 0,05)"
    if value >= 0.01:
        return "Moderada (0,01 ≤ ΔR² < 0,05)"
    return "Marginal (ΔR² < 0,01)"


def _permutation_drops(model, X_test, y_test, base_r2, n_repeats, rng):
    """Mesma definição de sklearn.inspection.permutation_importance (queda de R²), mas com todas
    as cópias permutadas empilhadas numa única chamada a predict (muito mais rápido)."""
    n_test, n_features = X_test.shape
    blocks = []
    for col in range(n_features):
        for _ in range(n_repeats):
            permuted = X_test.copy()
            permuted[:, col] = permuted[rng.permutation(n_test), col]
            blocks.append(permuted)
    predictions = model.predict(np.vstack(blocks)).reshape(n_features, n_repeats, n_test)
    drops = np.empty(n_features)
    for col in range(n_features):
        drops[col] = np.mean([base_r2 - r2_score(y_test, predictions[col, rep]) for rep in range(n_repeats)])
    return drops


def evaluate(X, y, random_state=42, n_splits=5, n_repeats=5, n_estimators=100):
    """Módulo independente: importância por permutação medida em dados de teste (K-fold)."""
    X_mat = X.to_numpy(dtype=float)
    y_vec = y.to_numpy(dtype=float)
    n_splits = min(n_splits, max(2, len(y_vec) // 10))
    folds = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    rng = np.random.default_rng(random_state)
    drops = np.zeros((n_splits, X.shape[1]))
    fold_r2 = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds.split(X_mat)):
        model = RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=6,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1,
        )
        model.fit(X_mat[train_idx], y_vec[train_idx])
        X_test, y_test = X_mat[test_idx], y_vec[test_idx]
        base_r2 = r2_score(y_test, model.predict(X_test))
        fold_r2.append(base_r2)
        drops[fold_idx] = _permutation_drops(model, X_test, y_test, base_r2, n_repeats, rng)

    mean_drop = drops.mean(axis=0)
    std_drop = drops.std(axis=0, ddof=1) if n_splits > 1 else np.zeros(X.shape[1])
    cv_r2 = float(np.mean(fold_r2))

    rows = []
    for idx, col in enumerate(X.columns):
        rows.append({
            **feature_meta(col),
            "ΔR² médio (critério)": float(mean_drop[idx]),
            "Desvio entre folds": float(std_drop[idx]),
            "Classificação": _classify_drop(float(mean_drop[idx])),
        })

    table = rank_rows_dataframe(rows, sort_col="ΔR² médio (critério)", ascending=False)
    return {
        **METHOD_INFO,
        "score_col": "ΔR² médio (critério)",
        "r2_cv": cv_r2,
        "table": table,
        "criteria_notes": (
            f"Treina um Random Forest ({n_estimators} árvores) em cada um dos {n_splits} folds e, nos jogos de teste (não vistos), "
            f"embaralha uma variável por vez ({n_repeats} repetições) medindo quanto o R² cai. "
            f"R² médio fora da amostra = {cv_r2:.3f}. Diferente da importância MDI, é avaliada em "
            "dados de teste, o que reduz o viés de overfitting; variáveis muito correlacionadas podem "
            "dividir a importância entre si (uma substitui a outra quando é embaralhada)."
        ),
    }
