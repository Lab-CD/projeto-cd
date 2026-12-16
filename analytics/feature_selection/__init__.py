import pandas as pd

from analytics.feature_selection import (
    lasso,
    mutual_info,
    pearson,
    permutation,
    pvalue,
    random_forest,
    spearman,
    vif,
)
from analytics.feature_selection.common import (
    leakage_exclusions,
    prepare_feature_matrix,
    redundancy_exclusions,
)
from analytics.feature_selection.diagnostics import audit_feature_problems
from analytics.feature_selection.hybrid import build_hybrid_ranking, hybrid_eligible
from analytics.feature_selection.stability import bootstrap_stability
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
    "permutation": permutation,
}

TECHNIQUE_LABELS = {key: mod.METHOD_INFO["name"] for key, mod in TECHNIQUE_MODULES.items()}
TECHNIQUE_SHORT_LABELS = {key: mod.METHOD_INFO["short"] for key, mod in TECHNIQUE_MODULES.items()}
HYBRID_TECHNIQUES = {key: TECHNIQUE_LABELS[key] for key in hybrid_eligible(TECHNIQUE_MODULES)}
DEFAULT_HYBRID_METHODS = ("pearson", "spearman", "random_forest", "lasso")
TOP_N_OPTIONS = (3, 5, 10)


def compute_method_results(dataframe, target, exclude_deterministic=True, methods=None):
    """Executa os módulos independentes (todos, ou apenas `methods`) sobre um recorte."""
    X, y, candidate_features = prepare_feature_matrix(
        dataframe, target, exclude_deterministic=exclude_deterministic
    )
    keys = methods or TECHNIQUE_MODULES
    method_results = {}
    for key in keys:
        method_results[key] = TECHNIQUE_MODULES[key].evaluate(X, y)
    return X, y, candidate_features, method_results


def run_feature_selection(
    dataframe,
    target="pontos",
    selected_hybrid_methods=DEFAULT_HYBRID_METHODS,
    exclude_deterministic=True,
    precomputed=None,
):
    """Executa os 8 módulos independentes + Ranking Híbrido + Auditoria de Problemas."""
    if precomputed is None:
        precomputed = compute_method_results(dataframe, target, exclude_deterministic)
    X, y, candidate_features, method_results = precomputed

    hybrid_table = build_hybrid_ranking(method_results, selected_hybrid_methods)
    used_hybrid = [m for m in selected_hybrid_methods if m in HYBRID_TECHNIQUES] or list(HYBRID_TECHNIQUES)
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
        "selected_hybrid_methods": used_hybrid,
        "diagnostics": diagnostics,
        "X": X,
        "y": y,
    }


def run_stability(fs_result, top_n=5, n_boot=20):
    return bootstrap_stability(
        fs_result["X"],
        fs_result["y"],
        TECHNIQUE_MODULES,
        fs_result["selected_hybrid_methods"],
        top_n=top_n,
        n_boot=n_boot,
    )


def compare_teams_for_target(
    dataframe,
    target="pontos",
    selected_hybrid_methods=DEFAULT_HYBRID_METHODS,
    exclude_deterministic=True,
    top_n=5,
    team_results=None,
):
    """Compara as variáveis selecionadas entre Chicago Bulls e Minnesota Timberwolves para o mesmo alvo."""
    team_outputs = {}
    comparison_rows = []

    for team_id in TEAMS:
        if team_results and team_id in team_results:
            team_outputs[team_id] = team_results[team_id]
            continue
        team_df = dataframe.loc[dataframe["time_id"] == team_id]
        team_outputs[team_id] = run_feature_selection(
            team_df,
            target=target,
            selected_hybrid_methods=selected_hybrid_methods,
            exclude_deterministic=exclude_deterministic,
        )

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


__all__ = [
    "DEFAULT_HYBRID_METHODS",
    "HYBRID_TECHNIQUES",
    "TECHNIQUE_LABELS",
    "TECHNIQUE_MODULES",
    "TECHNIQUE_SHORT_LABELS",
    "TOP_N_OPTIONS",
    "compare_teams_for_target",
    "compute_method_results",
    "leakage_exclusions",
    "prepare_feature_matrix",
    "redundancy_exclusions",
    "run_feature_selection",
    "run_stability",
]
