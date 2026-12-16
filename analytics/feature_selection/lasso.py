import numpy as np
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import StandardScaler

from analytics.feature_selection.common import feature_meta, rank_rows_dataframe

METHOD_INFO = {
    "key": "lasso",
    "short": "LASSO",
    "name": "LASSO Regression (Regularização L1)",
    "criterion": "|β_LASSO| padronizado (penalização L1 com seleção automática)",
    "direction": "Maior |β| -> maior prioridade; β = 0 é descartada",
    "formula": "min_β [ (1/2n) ||y − Xβ||₂² + α ||β||₁ ]",
    "criterion_short": "|β|",
    "ascending": False,
    "bands": [
        ("β > 0", "Selecionada: efeito positivo sobre o alvo (padronizado)"),
        ("β = 0", "Zerada pela penalização L1 (descartada)"),
        ("β < 0", "Selecionada: efeito negativo sobre o alvo (padronizado)"),
    ],
}


def evaluate(X, y, random_state=42, max_folds=5, n_alphas=100):
    """Módulo independente: regressão LASSO com padronização Z-score e validação cruzada para alpha."""
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X.to_numpy(dtype=float))
    y_vec = y.to_numpy(dtype=float)

    n_folds = min(max_folds, max(2, len(y_vec) // 10))
    model = LassoCV(cv=n_folds, alphas=n_alphas, random_state=random_state, max_iter=50000)
    model.fit(X_scaled, y_vec)

    coefs = model.coef_
    alpha_val = float(model.alpha_)
    r2_val = float(model.score(X_scaled, y_vec))
    target_variance = float(np.var(y_vec))
    cv_mse = float(model.mse_path_.mean(axis=1).min())
    r2_cv = 1.0 - cv_mse / target_variance if target_variance > 0 else np.nan

    rows = []
    for idx, col in enumerate(X.columns):
        beta_val = float(coefs[idx])
        is_zero = abs(beta_val) <= 1e-8
        rows.append({
            **feature_meta(col),
            "Coeficiente β (LASSO)": 0.0 if is_zero else beta_val,
            "|β| (critério)": 0.0 if is_zero else float(abs(beta_val)),
            "Classificação": (
                "Zerada pela L1 (descartada)" if is_zero
                else "Selecionada (efeito positivo)" if beta_val > 0
                else "Selecionada (efeito negativo)"
            ),
        })

    table = rank_rows_dataframe(rows, sort_col="|β| (critério)", ascending=False)
    zeroed_count = int(np.sum(np.abs(coefs) <= 1e-8))
    return {
        **METHOD_INFO,
        "score_col": "|β| (critério)",
        "alpha": alpha_val,
        "r2_fit": r2_val,
        "r2_cv": r2_cv,
        "zeroed_count": zeroed_count,
        "table": table,
        "criteria_notes": (
            f"Ordena pelo módulo do coeficiente padronizado |β| obtido com penalização L1 "
            f"(α ótimo via CV {n_folds}-fold = {alpha_val:.4f}, R² na validação cruzada = {r2_cv:.3f}). "
            f"A regularização L1 zerou exatamente {zeroed_count} variáveis, controlando overfitting e colinearidade."
        ),
    }
