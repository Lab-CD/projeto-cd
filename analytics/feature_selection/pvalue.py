import numpy as np
from scipy import stats

from analytics.feature_selection.common import feature_meta, rank_rows_dataframe

METHOD_INFO = {
    "key": "pvalue",
    "short": "p-value",
    "name": "Significância Estatística (p-value)",
    "criterion": "Menor p-value (maior |t| parcial no modelo OLS)",
    "direction": "Menor p-value (maior -log10(p)) -> maior prioridade (Top 1)",
    "formula": "tⱼ = β̂ⱼ / SE(β̂ⱼ),  pⱼ = 2 · P(T_{n−p−1} > |tⱼ|)",
    "criterion_short": "p",
    "ascending": True,
    "scientific": True,
    "bands": [
        ("p < 0,001", "Contribuição muito forte, controlando as demais variáveis"),
        ("0,001 ≤ p < 0,01", "Contribuição forte"),
        ("0,01 ≤ p < 0,05", "Contribuição significativa (α = 5%)"),
        ("p ≥ 0,05", "Sem evidência de contribuição própria no modelo"),
    ],
}


def _classify_pvalue(p_val):
    if not np.isfinite(p_val):
        return "Indefinido (variável constante ou colinear perfeita)"
    if p_val < 0.001:
        return "Contribuição muito forte (p < 0,001)"
    if p_val < 0.01:
        return "Contribuição forte (p < 0,01)"
    if p_val < 0.05:
        return "Significativa (p < 0,05)"
    return "Não significativa (p ≥ 0,05)"


def evaluate(X, y):
    """Módulo independente: teste t de significância estatística em regressão múltipla OLS."""
    n_samples, n_features = X.shape
    X_mat = X.to_numpy(dtype=float)
    y_vec = y.to_numpy(dtype=float)

    # Padroniza X para estabilidade numérica na pseudoinversa, preservando invariância da estatística t
    stds = X_mat.std(axis=0, ddof=1)
    safe_stds = np.where(stds > 0, stds, 1.0)
    X_std = (X_mat - X_mat.mean(axis=0)) / safe_stds
    design = np.column_stack([np.ones(n_samples), X_std])

    df_resid = max(1, n_samples - n_features - 1)
    beta, _, _, _ = np.linalg.lstsq(design, y_vec, rcond=None)
    residuals = y_vec - design @ beta
    rss = float(np.sum(residuals ** 2))
    sigma2 = rss / df_resid

    xtx_inv = np.linalg.pinv(design.T @ design)
    se_all = np.sqrt(np.maximum(np.diag(sigma2 * xtx_inv), 0.0))

    rows = []
    for idx, col in enumerate(X.columns):
        coef_std = float(beta[idx + 1])
        se_val = float(se_all[idx + 1])
        if stds[idx] == 0 or se_val <= 1e-12:
            t_stat = np.nan
            p_val = np.nan
            neg_log_p = 0.0
        else:
            t_stat = coef_std / se_val
            p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_resid))
            neg_log_p = float(-np.log10(max(p_val, 1e-300)))

        rows.append({
            **feature_meta(col),
            "β padronizado": coef_std,
            "Estatística |t|": float(abs(t_stat)) if np.isfinite(t_stat) else np.nan,
            "p-value (critério)": p_val,
            "-log10(p)": neg_log_p,
            "Classificação": _classify_pvalue(p_val),
        })

    table = rank_rows_dataframe(rows, sort_col="p-value (critério)", ascending=True)
    return {
        **METHOD_INFO,
        "score_col": "p-value (critério)",
        "table": table,
        "criteria_notes": (
            "Ordena pelo menor p-value do teste t parcial em regressão linear múltipla (OLS) "
            "com todas as candidatas incluídas. Avalia se cada variável mantém contribuição "
            "estatisticamente significativa após controlar pelas demais (limiar α = 0,05)."
        ),
    }
