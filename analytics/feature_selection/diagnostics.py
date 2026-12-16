import numpy as np
import pandas as pd
from scipy import stats

from analytics.feature_selection.common import EXACT_IDENTITIES, leakage_exclusions, redundancy_exclusions
from analytics.schema import MEASUREMENTS, SCHEMA


def audit_feature_problems(dataframe, X, y, target, vif_result, exclude_deterministic=True):
    """Audita os 12 problemas clássicos de Feature Selection para o recorte e alvo ativos."""
    target_label = SCHEMA[target]["label"]
    target_orig = SCHEMA[target]["original"]
    leakage_reasons = leakage_exclusions(target)
    excluded_det = set(leakage_reasons)
    redundancy_reasons = (
        redundancy_exclusions([c for c in MEASUREMENTS if c not in excluded_det | {target}])
        if exclude_deterministic
        else {}
    )
    code_by_sigla = {SCHEMA[col]["original"]: col for col in X.columns}

    # 1. Multicolinearidade via VIF
    vif_table = vif_result["table"]
    severe_vif = vif_table.loc[vif_table["VIF (critério)"] >= 10.0, "Sigla"].tolist()
    moderate_vif = vif_table.loc[
        (vif_table["VIF (critério)"] >= 5.0) & (vif_table["VIF (critério)"] < 10.0),
        "Sigla",
    ].tolist()

    # 2. Baixa variabilidade (CV < 5% ou variância ~ 0)
    low_var_cols = []
    low_var_codes = []
    skewed_cols = []
    outlier_cols = []
    scales = {}
    for col in X.columns:
        vals = X[col].to_numpy(dtype=float)
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1))
        scales[SCHEMA[col]["original"]] = std_v
        if std_v == 0 or (mean_v > 0 and (100.0 * std_v / mean_v) < 5.0):
            low_var_cols.append(SCHEMA[col]["original"])
            low_var_codes.append(col)
        if len(vals) >= 3 and std_v > 0:
            g1 = float(stats.skew(vals, bias=False))
            if abs(g1) >= 1.0:
                skewed_cols.append(f"{SCHEMA[col]['original']} (G1={g1:.2f})")
        q1, q3 = np.percentile(vals, [25, 75])
        iqr = q3 - q1
        out_count = int(np.sum((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)))
        if out_count > 0:
            outlier_cols.append(f"{SCHEMA[col]['original']} ({out_count})")

    missing_cells = int(dataframe[list(MEASUREMENTS)].isna().sum().sum())
    max_scale = max(scales.values()) if scales else 1.0
    min_scale = min(v for v in scales.values() if v > 0) if scales else 1.0
    scale_ratio = max_scale / min_scale if min_scale > 0 else np.inf

    det_names = ", ".join(SCHEMA[c]["original"] for c in sorted(excluded_det)) or "nenhuma"
    redundant_names = ", ".join(SCHEMA[c]["original"] for c in sorted(redundancy_reasons))
    n_samples, n_features = X.shape
    if not excluded_det:
        leakage_treatment = "Nenhuma variável recompõe este alvo por identidade exata."
    elif exclude_deterministic:
        leakage_treatment = f"Removidas antes da seleção: {det_names}."
    else:
        leakage_treatment = f"Mantidas no modo exploratório: {det_names} (VIF e R² ficam inflados)."

    checklist = [
        {
            "Risco": "1. Multicolinearidade",
            "O que encontramos": (
                f"VIF ≥ 10: {', '.join(severe_vif) or 'nenhuma'}. "
                f"VIF entre 5 e 10: {', '.join(moderate_vif) or 'nenhuma'}."
            ),
            "Como tratamos": "Alerta de VIF no ranking híbrido; o LASSO penaliza coeficientes redundantes.",
        },
        {
            "Risco": "2. Redundância de variáveis",
            "O que encontramos": "O box score tem somas e razões exatas (ex.: REB = OREB + DREB; FGM = FG_PCT · FGA).",
            "Como tratamos": (
                f"Total redundante removido: {redundant_names}; as parcelas continuam."
                if redundancy_reasons else "Nenhum total redundante entre as candidatas deste alvo."
            ),
        },
        {
            "Risco": "3. Vazamento de dados",
            "O que encontramos": (
                f"Variáveis que recompõem {target_orig}: {det_names}. "
                "WL, W, L e W_PCT carregam o resultado do jogo."
            ),
            "Como tratamos": leakage_treatment + " WL, W, L e W_PCT nunca entram como candidatas.",
        },
        {
            "Risco": "4. Overfitting",
            "O que encontramos": (
                f"{n_samples} partidas para {n_features} candidatas "
                f"(cerca de {n_samples // max(1, n_features)} partidas por candidata)."
            ),
            "Como tratamos": "Validação cruzada no LASSO, R² out-of-bag no Random Forest e permutação em dados de teste.",
        },
        {
            "Risco": "5. Variáveis irrelevantes",
            "O que encontramos": "IDs, data, confronto e nome do time não medem desempenho.",
            "Como tratamos": "Ficam fora das candidatas; servem só para filtrar e auditar.",
        },
        {
            "Risco": "6. Baixa variabilidade",
            "O que encontramos": f"CV abaixo de 5%: {', '.join(low_var_cols) or 'nenhuma'}.",
            "Como tratamos": "Mantidas com alerta; os métodos tendem a deixá-las no fim do ranking.",
        },
        {
            "Risco": "7. Outliers",
            "O que encontramos": (
                "Valores além de 1,5 × IQR (quantidade): "
                f"{', '.join(outlier_cols[:6]) or 'nenhum'}{'…' if len(outlier_cols) > 6 else ''}."
            ),
            "Como tratamos": "Mantidos; Spearman, informação mútua e Random Forest são robustos a eles.",
        },
        {
            "Risco": "8. Dados ausentes",
            "O que encontramos": f"{missing_cells} células ausentes nas estatísticas deste recorte.",
            "Como tratamos": "Exclusão apenas das linhas incompletas, sem imputação.",
        },
        {
            "Risco": "9. Distribuições assimétricas",
            "O que encontramos": f"|G1| ≥ 1 em: {', '.join(skewed_cols) or 'nenhuma'}.",
            "Como tratamos": "Pearson é comparado com Spearman e informação mútua, que não supõem normalidade.",
        },
        {
            "Risco": "10. Instabilidade",
            "O que encontramos": "Com poucas partidas, o ranking pode mudar ao trocar a amostra ou a equipe.",
            "Como tratamos": "Bootstrap do ranking híbrido e comparação entre as duas equipes.",
        },
        {
            "Risco": "11. Escalas diferentes",
            "O que encontramos": f"O maior desvio padrão é {scale_ratio:.0f} vezes o menor (ex.: PTS × FG_PCT).",
            "Como tratamos": "Padronização Z-score antes do LASSO e do teste t.",
        },
        {
            "Risco": "12. Viés de seleção",
            "O que encontramos": "Uma única técnica privilegia o seu tipo de relação (linear, monotônica ou por árvores).",
            "Como tratamos": "Ranking híbrido com técnicas de famílias diferentes; o VIF atua só como alerta.",
        },
    ]

    def name(col):
        return f"{SCHEMA[col]['label']} ({SCHEMA[col]['original']})"

    problematic_vars = []
    for col in sorted(excluded_det):
        problematic_vars.append({
            "Variável": name(col),
            "Problema": "Vazamento",
            "Por quê": leakage_reasons[col],
            "Tratamento": "Removida antes da seleção" if exclude_deterministic else "Mantida (modo exploratório)",
        })
    for col, reason in sorted(redundancy_reasons.items()):
        problematic_vars.append({
            "Variável": name(col),
            "Problema": "Redundância",
            "Por quê": reason,
            "Tratamento": "Removida; as parcelas continuam",
        })
    for col_sigla in severe_vif:
        col = code_by_sigla.get(col_sigla)
        problematic_vars.append({
            "Variável": name(col) if col else col_sigla,
            "Problema": "Multicolinearidade",
            "Por quê": "VIF ≥ 10: é quase toda explicada pelas outras candidatas.",
            "Tratamento": "Mantida com alerta no ranking híbrido",
        })
    for col in low_var_codes:
        problematic_vars.append({
            "Variável": name(col),
            "Problema": "Baixa variabilidade",
            "Por quê": "CV abaixo de 5%: quase não muda entre as partidas.",
            "Tratamento": "Mantida com alerta",
        })

    return {
        "checklist_table": pd.DataFrame(checklist),
        "problematic_table": pd.DataFrame(problematic_vars),
        "excluded_deterministic": [SCHEMA[c]["original"] for c in sorted(excluded_det)],
        "excluded_redundant": [SCHEMA[c]["original"] for c in sorted(redundancy_reasons)],
        "severe_vif_count": len(severe_vif),
        "low_variability": low_var_cols,
    }
