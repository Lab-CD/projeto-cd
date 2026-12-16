import numpy as np

from analytics.feature_selection.common import feature_meta, rank_rows_dataframe

METHOD_INFO = {
    "key": "vif",
    "short": "VIF",
    "name": "VIF (Variance Inflation Factor)",
    "criterion": "Menor VIF = 1 / (1 − R²ⱼ) (menor multicolinearidade)",
    "direction": "Menor VIF -> menor redundância (Top 1 mais independente)",
    "formula": "VIFⱼ = 1 / (1 − R²ⱼ)",
    "criterion_short": "VIF",
    "ascending": True,
    "bands": [
        ("VIF < 5", "Baixa multicolinearidade: variável traz informação própria"),
        ("5 ≤ VIF < 10", "Multicolinearidade moderada: exige atenção"),
        ("VIF ≥ 10", "Multicolinearidade severa: redundante com as demais X"),
    ],
}


def _classify_vif(vif_val):
    if not np.isfinite(vif_val):
        return "Indefinido (variável constante)"
    if vif_val >= 10.0:
        return "Multicolinearidade severa (VIF ≥ 10)"
    if vif_val >= 5.0:
        return "Multicolinearidade moderada (5 ≤ VIF < 10)"
    return "Baixa multicolinearidade (VIF < 5)"


def evaluate(X, y=None):
    """Módulo independente: calcula o Variance Inflation Factor (VIF) entre as variáveis independentes."""
    X_mat = X.to_numpy(dtype=float)
    n_samples, n_features = X_mat.shape
    rows = []

    for idx, col in enumerate(X.columns):
        target_x = X_mat[:, idx]
        other_cols = np.delete(X_mat, idx, axis=1)

        if np.std(target_x, ddof=1) == 0 or n_features < 2:
            r2_val = np.nan
            vif_val = np.nan
        else:
            design = np.column_stack([np.ones(n_samples), other_cols])
            beta, _, _, _ = np.linalg.lstsq(design, target_x, rcond=None)
            preds = design @ beta
            tss = float(np.sum((target_x - target_x.mean()) ** 2))
            rss = float(np.sum((target_x - preds) ** 2))
            r2_val = max(0.0, min(1.0, 1.0 - (rss / tss))) if tss > 0 else 0.0
            vif_val = 1.0 / max(1.0 - r2_val, 1e-6)

        rows.append({
            **feature_meta(col),
            "R² com demais X": float(r2_val) if np.isfinite(r2_val) else np.nan,
            "VIF (critério)": float(vif_val) if np.isfinite(vif_val) else np.nan,
            "Classificação": _classify_vif(vif_val),
        })

    table = rank_rows_dataframe(rows, sort_col="VIF (critério)", ascending=True)
    return {
        **METHOD_INFO,
        "score_col": "VIF (critério)",
        "table": table,
        "criteria_notes": (
            "Mede o quanto a variância do coeficiente de cada preditor é inflada pela colinearidade "
            "com os demais preditores (sem usar o alvo Y). Menor VIF indica menor redundância "
            "(VIF < 5 é aceitável; 5 ≤ VIF < 10 requer atenção; VIF ≥ 10 indica multicolinearidade severa)."
        ),
    }
