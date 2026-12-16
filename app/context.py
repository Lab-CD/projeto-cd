"""Shared dataset loading and filter context for all projects."""
from analytics.clustering import CLUSTERING_ALGORITHMS, aggregate_team_profiles, prepare_full_league_dataset
from analytics.clustering_service import ClusteringAnalysis
from analytics.data import load_dataset, prepare_dataset, source_metadata
from analytics.descriptive import describe_by_team
from analytics.feature_selection import (
    DEFAULT_HYBRID_METHODS,
    HYBRID_TECHNIQUES,
    TECHNIQUE_LABELS,
    TOP_N_OPTIONS,
)
from analytics.outliers import METHODS, detect_outliers
from analytics.quality import audit_quality
from analytics.schema import SCHEMA
from config import CLUSTER_K_VALUES, IQR_FACTOR, TEAMS, VARIABLES

BOTH_TEAMS = "ambos"
BOTH_TEAMS_LABEL = "Chicago Bulls e Minnesota Timberwolves"
LEAGUE_MODES = {
    "equipes": "Equipes — médias na temporada",
    "partidas": "Partidas — todos os registros da liga",
}

MEASURES = {
    "mean": "Média",
    "median": "Mediana",
    "std": "Desvio padrão",
    "variance": "Variância",
    "cv": "CV",
    "iqr": "IQR",
    "zscore": "Média em z-score",
}


def load_project(csv_path):
    original = load_dataset(csv_path)
    raw, prepared, transformations = prepare_dataset(original, TEAMS)
    quality = audit_quality(prepared, raw, TEAMS, original)
    cleaned = quality["cleaned"]

    summaries = describe_by_team(cleaned, VARIABLES, TEAMS, IQR_FACTOR)

    detectors = {}
    for team_id in TEAMS:
        team_rows = cleaned.loc[cleaned["time_id"] == team_id]
        for variable in VARIABLES:
            for method in METHODS:
                detectors[(team_id, variable, method)] = detect_outliers(
                    team_rows[variable], method
                )

    league_raw, league_prepared = prepare_full_league_dataset(original)
    league_teams = {
        str(team_id): {"name": str(games["time"].iloc[0])}
        for team_id, games in league_prepared.groupby("time_id", observed=True)
    }
    league_quality = audit_quality(league_prepared, league_raw, league_teams, original)
    league_cleaned = league_quality["cleaned"]
    team_profiles = aggregate_team_profiles(league_cleaned)
    cluster_scopes = {"ambos": cleaned, "partidas": league_cleaned, "equipes": team_profiles}
    cluster_scopes.update({team: cleaned.loc[cleaned["time_id"].eq(team)] for team in TEAMS})

    return {
        "original": original,
        "raw": raw,
        "prepared": prepared,
        "df": cleaned,
        "league_df": league_cleaned,
        "league_source": source_metadata(csv_path, original, league_prepared),
        "team_profiles": team_profiles,
        "clustering": ClusteringAnalysis(cluster_scopes),
        "transformations": transformations,
        "quality": quality,
        "summaries": summaries,
        "detectors": detectors,
        "source": source_metadata(csv_path, original, prepared),
    }


def base_context(
    project,
    team_id,
    variable,
    method,
    measure,
    k=3,
    algorithm="kmeans",
    variable_y="assistencias",
    league_mode="equipes",
    eps=1.85,
    min_samples=3,
    technique="pearson",
    top_n=5,
    leakage_mode="sem_vazamento",
    hybrid_methods=DEFAULT_HYBRID_METHODS,
):
    if team_id == BOTH_TEAMS:
        visible_teams = TEAMS
        scope_label = BOTH_TEAMS_LABEL
    else:
        visible_teams = {team_id: TEAMS[team_id]}
        scope_label = TEAMS[team_id]["name"]

    active_rows = int(project["df"]["time_id"].isin(visible_teams).sum())

    return {
        "teams": TEAMS,
        "visible_teams": visible_teams,
        "variables": VARIABLES,
        "schema": SCHEMA,
        "methods": METHODS,
        "measures": MEASURES,
        "algorithms": CLUSTERING_ALGORITHMS,
        "k_values": CLUSTER_K_VALUES,
        "league_modes": LEAGUE_MODES,
        "techniques": TECHNIQUE_LABELS,
        "hybrid_techniques": HYBRID_TECHNIQUES,
        "top_n_options": TOP_N_OPTIONS,
        "selected_team": team_id,
        "variable": variable,
        "variable_y": variable_y,
        "method": method,
        "measure": measure,
        "k": int(k),
        "algorithm": algorithm,
        "league_mode": league_mode,
        "eps": eps,
        "min_samples": min_samples,
        "league_source": project["league_source"],
        "technique": technique,
        "top_n": int(top_n),
        "leakage_mode": leakage_mode,
        "hybrid_methods": list(hybrid_methods),
        "hybrid_is_default": tuple(hybrid_methods) == DEFAULT_HYBRID_METHODS,
        "source": project["source"],
        "scope_label": scope_label,
        "active_rows": active_rows,
    }
