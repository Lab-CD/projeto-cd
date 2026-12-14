import pandas as pd

from analytics.feature_selection import (
    lasso,
    mutual_info,
    pearson,
    pvalue,
    random_forest,
    spearman,
    vif,
)
from analytics.feature_selection.common import prepare_feature_matrix
from analytics.feature_selection.diagnostics import audit_feature_problems
from analytics.feature_selection.hybrid import build_hybrid_ranking
from analytics.schema import SCHEMA
from config import TEAMS

TECHNIQUE_MODULES = {
    "pearson": pearson,
    "spearman": spearman,
    "pvalue": pvalue,
    "vif": vif,
    "mutual_info": mutual_info,
    "random_forest": random_forest,
    "lasso": lasso,
}

TECHNIQUE_LABELS = {key: mod.METHOD_INFO["name"] for key, mod in TECHNIQUE_MODULES.items()}
DEFAULT_HYBRID_METHODS = ("pearson", "random_forest", "lasso", "spearman")
TOP_N_OPTIONS = (3, 5, 10)


def run_feature_selection(
    dataframe,
    target="pontos",
    selected_hybrid_methods=DEFAULT_HYBRID_METHODS,
    exclude_deterministic=True,
):
    """Executa todos os 7 módulos independentes + Ranking Híbrido + Auditoria de Problemas."""
    X, y, candidate_features = prepare_feature_matrix(
        dataframe, target, exclude_deterministic=exclude_deterministic
    )

    method_results = {}
    for key, module in TECHNIQUE_MODULES.items():
        method_results[key] = module.evaluate(X, y)

    hybrid_table = build_hybrid_ranking(method_results, selected_hybrid_methods)
    diagnostics = audit_feature_problems(
        dataframe,
        X,
        y,
        target,
        method_results["vif"],
        exclude_deterministic=exclude_deterministic,
    )

    return {
        "target": target,
        "target_label": SCHEMA[target]["label"],
        "target_original": SCHEMA[target]["original"],
        "n_samples": len(X),
        "n_candidates": len(candidate_features),
        "methods": method_results,
        "hybrid_table": hybrid_table,
        "selected_hybrid_methods": list(selected_hybrid_methods),
        "diagnostics": diagnostics,
    }


def compare_teams_for_target(
    dataframe,
    target="pontos",
    selected_hybrid_methods=DEFAULT_HYBRID_METHODS,
    exclude_deterministic=True,
    top_n=5,
):
    """Compara as variáveis selecionadas entre Chicago Bulls e Minnesota Timberwolves para o mesmo alvo."""
    team_outputs = {}
    comparison_rows = []

    for team_id, team_meta in TEAMS.items():
        team_df = dataframe.loc[dataframe["time_id"] == team_id]
        res = run_feature_selection(
            team_df,
            target=target,
            selected_hybrid_methods=selected_hybrid_methods,
            exclude_deterministic=exclude_deterministic,
        )
        team_outputs[team_id] = res

    bulls_id, wolves_id = list(TEAMS.keys())
    bulls_top = team_outputs[bulls_id]["hybrid_table"].head(top_n)
    wolves_top = team_outputs[wolves_id]["hybrid_table"].head(top_n)

    bulls_vars = bulls_top["Sigla"].tolist()
    wolves_vars = wolves_top["Sigla"].tolist()
    overlap = [v for v in bulls_vars if v in wolves_vars]
    only_bulls = [v for v in bulls_vars if v not in wolves_vars]
    only_wolves = [v for v in wolves_vars if v not in bulls_vars]

    for pos in range(min(top_n, len(bulls_top), len(wolves_top))):
        b_row = bulls_top.iloc[pos]
        w_row = wolves_top.iloc[pos]
        comparison_rows.append({
            "Posição": pos + 1,
            "Chicago Bulls (Top)": f"{b_row['Variável']} ({b_row['Sigla']})",
            "Score Bulls (%)": b_row["Score Híbrido (%)"],
            "Minnesota Timberwolves (Top)": f"{w_row['Variável']} ({w_row['Sigla']})",
            "Score Wolves (%)": w_row["Score Híbrido (%)"],
        })

    return {
        "team_outputs": team_outputs,
        "comparison_table": pd.DataFrame(comparison_rows),
        "overlap": overlap,
        "only_bulls": only_bulls,
        "only_wolves": only_wolves,
        "differs": bulls_vars != wolves_vars,
    }
