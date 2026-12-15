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

    det_names = ", ".join(SCHEMA[c]["original"] for c in sorted(excluded_det)) or "Nenhuma"
    det_treatment = (
        f"Excluídas automaticamente antes da seleção definitiva ({det_names})."
        if (exclude_deterministic and excluded_det)
        else (
            f"Mantidas no modo exploratório para demonstrar o colapso de VIF/R² ({det_names})."
            if excluded_det
            else "Não há identidade aritmética exata com este alvo."
        )
    )

    checklist = [
        {
            "Problema / Risco": "1. Multicolinearidade",
            "Diagnóstico na base": (
                f"VIF ≥ 10 em: {', '.join(severe_vif) or 'nenhuma'}; "
                f"5 ≤ VIF < 10 em: {', '.join(moderate_vif) or 'nenhuma'}."
            ),
            "Tratamento aplicado": "Auditada pelo módulo VIF; penalizada/zerada via LASSO L1 e filtragem de identidades exatas.",
        },
        {
            "Problema / Risco": "2. Redundância de Variáveis",
            "Diagnóstico na base": (
                "Identidades exatas do box score: "
                + "; ".join(identity["formula"] for identity in EXACT_IDENTITIES)
                + f". Para o alvo {target_orig}, variáveis que o reconstroem (direta ou indiretamente): {det_names}."
            ),
            "Tratamento aplicado": det_treatment + (
                " Redundância exata entre candidatas: "
                + ", ".join(SCHEMA[c]["original"] for c in sorted(redundancy_reasons))
                + " removida(s), mantendo as parcelas (nenhuma informação perdida)."
                if redundancy_reasons else ""
            ),
        },
        {
            "Problema / Risco": "3. Data Leakage (Vazamento de Dados)",
            "Diagnóstico na base": (
                "IDs, WL (vitória/derrota) e acumulados (W, L, W_PCT) carregam o resultado final ou "
                "informação futura. Vazamento determinístico: variáveis que recompõem o alvo por identidade "
                "exata, inclusive por caminhos indiretos (ex.: FG_PCT · FGA = FGM, componente de PTS). "
                "Além disso, estatísticas do próprio jogo são contemporâneas ao alvo."
            ),
            "Tratamento aplicado": (
                "W, L, W_PCT e WL foram excluídos das candidatas. "
                + (f"Removidas por reconstruírem o alvo: {det_names}. " if (exclude_deterministic and excluded_det) else "")
                + "Em modelos preditivos pré-jogo, as variáveis selecionadas devem usar médias móveis/defasadas (t-1)."
            ),
        },
        {
            "Problema / Risco": "4. Overfitting",
            "Diagnóstico na base": (
                f"Amostra de n = {len(X)} jogos frente a {X.shape[1]} preditores (razão n/p = {len(X)/max(1, X.shape[1]):.1f})."
            ),
            "Tratamento aplicado": (
                "Validação cruzada no LASSO (LassoCV), R² out-of-bag no Random Forest, Permutation Importance "
                "medida em folds de teste, profundidade limitada nas árvores e seleção Top K."
            ),
        },
        {
            "Problema / Risco": "5. Variáveis Irrelevantes",
            "Diagnóstico na base": "Team_ID, Game_ID, GAME_DATE, MATCHUP e TEAM_NAME são identificadores/texto.",
            "Tratamento aplicado": "Removidas do conjunto candidato; mantidas apenas para recorte e auditoria.",
        },
        {
            "Problema / Risco": "6. Variáveis com Baixa Variabilidade",
            "Diagnóstico na base": (
                f"Baixo CV (< 5%) detectado em: {', '.join(low_var_cols) or 'nenhuma'} "
                "(ex.: MIN quase constante em 240 min fora prorrogações)."
            ),
            "Tratamento aplicado": "Monitoradas pelo critério de variância e ranqueadas com baixo poder explicativo pelos métodos.",
        },
        {
            "Problema / Risco": "7. Outliers",
            "Diagnóstico na base": (
                f"Outliers IQR presentes em: {', '.join(outlier_cols[:6])}{'...' if len(outlier_cols) > 6 else ''}."
            ),
            "Tratamento aplicado": "Mantidos na base válida e mitigados com Spearman (postos), Random Forest e Mutual Information.",
        },
        {
            "Problema / Risco": "8. Dados Ausentes",
            "Diagnóstico na base": f"{missing_cells} células ausentes nas variáveis de medição deste recorte.",
            "Tratamento aplicado": "Remoção listwise apenas das linhas com NaN na matriz (X, y) sem imputação artificial.",
        },
        {
            "Problema / Risco": "9. Distribuições Assimétricas",
            "Diagnóstico na base": (
                f"Assimetria forte (|G1| ≥ 1) em: {', '.join(skewed_cols) or 'nenhuma'}."
            ),
            "Tratamento aplicado": "Combinação de Pearson (linear) com Spearman e Mutual Information (não paramétricos).",
        },
        {
            "Problema / Risco": "10. Instabilidade das Variáveis",
            "Diagnóstico na base": (
                "O ranking pode mudar quando a amostra de jogos muda (n pequeno, preditores correlacionados) "
                "ou entre equipes distintas (Bulls vs. Wolves)."
            ),
            "Tratamento aplicado": (
                "Medida por bootstrap: o Ranking Híbrido é recalculado em reamostras dos jogos e cada variável "
                "recebe a frequência com que fica no Top N (aba Problemas, seção Estabilidade). Comparação "
                "explícita entre times e semente fixa para reprodutibilidade."
            ),
        },
        {
            "Problema / Risco": "11. Variáveis com Escalas Diferentes",
            "Diagnóstico na base": (
                f"Razão entre maior e menor desvio padrão = {scale_ratio:.1f}x "
                "(ex.: PTS/MIN vs. FG_PCT em [0, 1])."
            ),
            "Tratamento aplicado": "Padronização Z-score (StandardScaler) obrigatória antes da regressão LASSO e do teste t.",
        },
        {
            "Problema / Risco": "12. Viés de Seleção",
            "Diagnóstico na base": "Escolher apenas uma técnica favorece o viés dela (ex.: só linearidade ou só árvores).",
            "Tratamento aplicado": (
                "Ranking Híbrido multi-critério integrando estatística clássica, regularização L1 e modelos não "
                "lineares. O VIF não vota no ranking (não usa o alvo) e entra como alerta de redundância."
            ),
        },
    ]

    problematic_vars = []
    for col in sorted(excluded_det):
        problematic_vars.append({
            "Variável": SCHEMA[col]["label"],
            "Sigla": SCHEMA[col]["original"],
            "Motivo": f"Vazamento para o alvo {target_label} ({target_orig}): {leakage_reasons[col]}",
            "Ação": "Removida antes da seleção" if exclude_deterministic else "Mantida (modo exploratório)",
        })
    for col, reason in sorted(redundancy_reasons.items()):
        problematic_vars.append({
            "Variável": SCHEMA[col]["label"],
            "Sigla": SCHEMA[col]["original"],
            "Motivo": f"Redundância exata: {reason}",
            "Ação": "Removida antes da seleção",
        })
    for col_sigla in severe_vif:
        problematic_vars.append({
            "Variável": SCHEMA[code_by_sigla[col_sigla]]["label"] if col_sigla in code_by_sigla else col_sigla,
            "Sigla": col_sigla,
            "Motivo": "Multicolinearidade severa (VIF ≥ 10) com outras variáveis independentes.",
            "Ação": "Sinalizada como alerta no Ranking Híbrido e penalizada pelo LASSO L1",
        })
    for col in low_var_codes:
        problematic_vars.append({
            "Variável": SCHEMA[col]["label"],
            "Sigla": SCHEMA[col]["original"],
            "Motivo": "Baixíssima variabilidade relativa (CV < 5%, concentrada em valor único).",
            "Ação": "Mantida com alerta de baixa informatividade",
        })

    return {
        "checklist_table": pd.DataFrame(checklist),
        "problematic_table": pd.DataFrame(problematic_vars),
        "excluded_deterministic": [SCHEMA[c]["original"] for c in sorted(excluded_det)],
        "excluded_redundant": [SCHEMA[c]["original"] for c in sorted(redundancy_reasons)],
        "severe_vif_count": len(severe_vif),
    }
