"""Presentation for Project 2; analytics stay independent of Flask."""
from functools import partial

import pandas as pd

from analytics.clustering import (
    CLUSTERING_ALGORITHMS,
    analyze_league_questions,
    compare_all_algorithms,
    evaluate_across_k,
)
from analytics.clustering_charts import (
    build_algorithms_comparison_chart,
    build_cluster_boxplot,
    build_cluster_counts_bar,
    build_cluster_histogram,
    build_cluster_pca_scatter,
    build_cluster_radar,
    build_cluster_scatter,
    build_cluster_timeline,
    build_k_comparison_chart,
    build_membership_agreement_heatmap,
    build_membership_comparison_scatter,
)
from analytics.clustering_comparison import compare_cluster_results
from analytics.schema import SCHEMA
from app.formatting import chart_html, fmt, table_html
from config import VARIABLES

SHORT_ALGORITHM_NAMES = {
    "kmeans": "K-Means",
    "hierarchical": "Hierarchical",
    "dbscan": "DBSCAN",
    "gmm": "GMM",
    "spectral": "Spectral",
}
VARIABLE_CODES = {variable: SCHEMA[variable]["original"] for variable in VARIABLES}
CENTROID_MEASURES = (
    ("Média", "means", None),
    ("Mediana", "medians", None),
    ("Desvio padrão", "stds", None),
    ("IQR", "iqrs", None),
    ("Média padronizada (z)", "z_means", "desvios padrão"),
)
INTEGER_COLUMNS = ("Clusters", "Ruído", "n", "Observações comuns", "Equipes", "Jogos", "Vitórias")
MAX_LISTED_TEAMS = 4


def _short_profile(cluster):
    return cluster["profile_title"].split(" — ", 1)[-1]


def _cluster_code(cluster_id):
    return "Ruído" if cluster_id < 0 else f"C{cluster_id + 1}"


def _with_integers(dataframe):
    for column in INTEGER_COLUMNS:
        if column in dataframe.columns:
            dataframe[column] = dataframe[column].astype("Int64")
    return dataframe


def _cluster_sizes(result):
    return " · ".join(f"{_cluster_code(cluster['id'])}: {cluster['count']}" for cluster in result["clusters"])


def _centroids_dataframe(cluster_result):
    rows = []
    for variable in VARIABLES:
        for measure_name, source_key, unit in CENTROID_MEASURES:
            row = {
                "Variável": f"{SCHEMA[variable]['label']} ({VARIABLE_CODES[variable]})",
                "Medida": measure_name,
                "Unidade": unit or SCHEMA[variable]["unit"],
            }
            for summary in cluster_result["clusters"]:
                row[f"{summary['name']} · n = {summary['count']}"] = summary[source_key][variable]
            rows.append(row)
    return pd.DataFrame(rows)


def _cluster_observations_dataframe(cluster_result, is_team_profile=False):
    df = cluster_result["data"]
    rows = []
    if is_team_profile:
        ordered = df.sort_values(["cluster_id", "pontos"], ascending=[True, False])
        for _, item in ordered.iterrows():
            row = {
                "Cluster": item["cluster_name"],
                "Equipe": item["time"],
                "Jogos": int(item["jogos"]),
                "Vitórias": int(item["vitorias"]),
                "Vitórias (%)": float(item["aproveitamento_vitorias"]),
            }
            row.update({VARIABLE_CODES[variable]: float(item[variable]) for variable in VARIABLES})
            if "confianca" in item:
                row["Prob. GMM"] = float(item["confianca"])
            rows.append(row)
    else:
        ordered = df.sort_values(["cluster_id", "data_partida"], ascending=[True, False])
        for row_id, item in ordered.iterrows():
            row = {
                "Cluster": item["cluster_name"],
                "Equipe": str(item["time"]),
                "Data": item["data_partida"],
                "Confronto": str(item["confronto"]),
                "Resultado": "Vitória" if int(item["venceu"]) == 1 else "Derrota",
                "Linha CSV": int(row_id),
            }
            row.update({VARIABLE_CODES[variable]: item[variable] for variable in VARIABLES})
            if "confianca" in item:
                row["Prob. GMM"] = float(item["confianca"])
            rows.append(row)
    observations = _with_integers(pd.DataFrame(rows))
    if not is_team_profile:
        for code in VARIABLE_CODES.values():
            values = pd.to_numeric(observations[code], errors="coerce")
            if values.dropna().mod(1).eq(0).all():
                observations[code] = values.astype("Int64")
    return observations


def _configurations_dataframe(evaluation):
    rows = []
    for result in evaluation["by_k"].values():
        row = {
            "Configuração": result["configuration"],
            "Clusters": result["n_clusters_found"],
            "Ruído": result["noise_count"] if evaluation["algorithm"] == "dbscan" else None,
            "Cobertura (%)": result["coverage"],
            "Silhouette ↑": result["metrics"]["silhouette"],
            "Davies-Bouldin ↓": result["metrics"]["davies_bouldin"],
            "Calinski-Harabasz ↑": result["metrics"]["calinski_harabasz"],
            "Inércia (WCSS)": result["inertia"],
            "BIC ↓": result["bic"],
            "AIC ↓": result["aic"],
            "Tamanho dos grupos": _cluster_sizes(result),
        }
        rows.append(row)
    return _with_integers(pd.DataFrame(rows))


def _algorithms_dataframe(comparison):
    table = comparison["table"]
    return _with_integers(pd.DataFrame({
        "Algoritmo": table["Código"].map(SHORT_ALGORITHM_NAMES),
        "Configuração": table["Configuração"],
        "Clusters": table["Clusters ativos"],
        "Ruído": table["Ruído (jogos/times)"],
        "Cobertura (%)": table["Cobertura (%)"],
        "Silhouette ↑": table["Silhouette Score"],
        "Davies-Bouldin ↓": table["Davies-Bouldin (↓ melhor)"],
        "Calinski-Harabasz ↑": table["Calinski-Harabasz (↑ melhor)"],
        "Convergiu": table["Convergiu"],
    }))


def _team_cluster_dataframe(cluster_result):
    return (
        pd.crosstab(cluster_result["data"]["time"], cluster_result["data"]["cluster_name"], normalize="index")
        .mul(100).add_suffix(" (%)").rename_axis(index="Equipe", columns=None).reset_index()
    )


def _render_cluster_bundle(cluster_result, k_eval, variable, variable_y, is_team_profile=False, league_games=None):
    scatter_y = variable_y if variable_y != variable else (
        "assistencias" if variable != "assistencias" else "pontos"
    )
    return {
        "cluster_result": cluster_result,
        "is_team_profile": is_team_profile,
        "k_eval": k_eval,
        "scatter_y": scatter_y,
        "scatter_chart": chart_html(
            build_cluster_scatter(cluster_result, variable, scatter_y, is_team_profile=is_team_profile)
        ),
        "pca_chart": chart_html(
            build_cluster_pca_scatter(cluster_result, is_team_profile=is_team_profile)
        ),
        "boxplot_chart": chart_html(build_cluster_boxplot(cluster_result, variable)),
        "radar_chart": chart_html(build_cluster_radar(cluster_result)),
        "histogram_chart": chart_html(build_cluster_histogram(cluster_result, variable)),
        "timeline_chart": chart_html(
            build_cluster_timeline(cluster_result, variable, is_team_profile=is_team_profile, league_games=league_games)
        ),
        "counts_bar_chart": chart_html(build_cluster_counts_bar(cluster_result, is_team_profile=is_team_profile)),
        "k_comparison_chart": chart_html(build_k_comparison_chart(k_eval)),
        "centroids_table": table_html(_centroids_dataframe(cluster_result), group_by="Variável"),
        "k_comparison_table": table_html(_configurations_dataframe(k_eval)),
        "observations_table": table_html(
            _cluster_observations_dataframe(cluster_result, is_team_profile=is_team_profile)
        ),
        "points_assists_correlation": float(cluster_result["data"]["pontos"].corr(cluster_result["data"]["assistencias"])),
        "team_cluster_table": table_html(_team_cluster_dataframe(cluster_result)),
    }


def project2_context(project, context):
    return {"teams_total": len(project["team_profiles"]),
            "league_games_total": len(project["league_df"])}


def _evaluation(project, context, scope, compare=False):
    runner = partial(project["clustering"].run, scope)
    options = {"eps": context["eps"], "min_samples": context["min_samples"], "runner": runner}
    if compare:
        comparison = compare_all_algorithms(None, **options)
        evaluation = comparison["evaluations"][context["algorithm"]]
    else:
        comparison = None
        evaluation = evaluate_across_k(None, algorithm="kmeans", **options)
    value = context["eps"] if evaluation["algorithm"] == "dbscan" else context["k"]
    return evaluation["by_k"][value], evaluation, comparison


def _comparison_bundle(algo_comparison):
    return {
        "algo_comparison": algo_comparison,
        "algorithms_table": table_html(_algorithms_dataframe(algo_comparison), group_by="Algoritmo"),
        "algorithms_chart": chart_html(build_algorithms_comparison_chart(algo_comparison)),
        "best_algo_config": algo_comparison["best_config"],
    }


def clustering_part1_context(project, context):
    result, evaluation, _ = _evaluation(project, context, context["selected_team"])
    return _render_cluster_bundle(result, evaluation, context["variable"], context["variable_y"])


def clustering_part2_context(project, context):
    active_result, k_eval, algo_comparison = _evaluation(project, context, context["selected_team"], compare=True)
    bundle = _render_cluster_bundle(active_result, k_eval, context["variable"], context["variable_y"])
    bundle.update(_comparison_bundle(algo_comparison))
    bundle.update(_result_comparison_context(algo_comparison, context, _league_codes(project)))
    return bundle


def _league_codes(project):
    profiles = project["team_profiles"]
    return dict(zip(profiles["time"].astype(str), profiles["sigla"].astype(str)))


def _win_pct_dataframe(questions, team_result, codes):
    clusters = {cluster["name"]: cluster for cluster in team_result["clusters"]}
    rows = [
        {
            "Cluster": item["cluster_name"],
            "Perfil": _short_profile(clusters[item["cluster_name"]]),
            "Equipes": item["count"],
            "Vitórias (%)": item["mean_win_pct"],
            "PTS": item["mean_pts"],
            "AST": item["mean_ast"],
            "REB": item["mean_reb"],
            "Integrantes": ", ".join(codes.get(name, name) for name in item["teams"].split(", ") if name),
        }
        for item in questions["win_pct_by_cluster"]
    ]
    return _with_integers(pd.DataFrame(rows))


def _nearest_teams_dataframe(questions):
    return questions["nearest_pairs"].rename(columns={"Distância Euclidiana (Z)": "Distância (z)"})


def clustering_part3_context(project, context):
    variable = context["variable"]
    variable_y = context["variable_y"]
    is_team_profile = context["league_mode"] == "equipes"

    team_profiles = project["team_profiles"]
    team_active_result = project["clustering"].run(
        "equipes", algorithm=context["algorithm"], k=context["k"],
        eps=context["eps"], min_samples=context["min_samples"],
    )
    questions = analyze_league_questions(team_profiles, team_active_result)

    active_result, active_k_eval, active_algo_comparison = _evaluation(
        project, context, context["league_mode"], compare=True
    )
    bundle = _render_cluster_bundle(
        active_result, active_k_eval, variable, variable_y, is_team_profile=is_team_profile,
        league_games=project["league_df"],
    )
    bundle.update(_comparison_bundle(active_algo_comparison))
    bundle.update({
        "is_team_profile": is_team_profile,
        "questions": questions,
        "team_result": team_active_result,
        "nearest_teams_table": table_html(_nearest_teams_dataframe(questions)),
        "win_pct_cluster_table": table_html(_win_pct_dataframe(questions, team_active_result, _league_codes(project))),
        "teams_total": len(team_profiles),
        "league_games_total": len(project["league_df"]),
    })
    bundle.update(_result_comparison_context(active_algo_comparison, context, _league_codes(project), is_team_profile))
    return bundle


def _members_text(members, codes, is_team_profile):
    if is_team_profile:
        return ", ".join(codes.get(name, name) for name in sorted(members, key=lambda name: codes.get(name, name)))
    ordered = sorted(members.items(), key=lambda item: -item[1])
    listed = [f"{codes.get(name, name)} ({count})" for name, count in ordered[:MAX_LISTED_TEAMS]]
    hidden = len(ordered) - MAX_LISTED_TEAMS
    return ", ".join(listed) + (f" +{hidden} equipes" if hidden > 0 else "")


def _membership_label(alignment, cluster_id):
    if cluster_id < 0:
        return "Ruído"
    group = alignment[cluster_id]["name"].replace("Grupo ", "")
    return f"{group} · C{cluster_id + 1}"


def _result_comparison_context(evaluation, context, codes, is_team_profile=False):
    selected = {
        algorithm: evaluation["results"][(algorithm, context["eps"] if algorithm == "dbscan" else context["k"])]
        for algorithm in CLUSTERING_ALGORITHMS
    }
    comparison = compare_cluster_results(selected)
    data = comparison["data"]

    if is_team_profile:
        memberships = pd.DataFrame({"Equipe": data["time"]})
    else:
        memberships = pd.DataFrame({
            "Equipe": data["time"].astype(str),
            "Data": data["data_partida"],
            "Confronto": data["confronto"].astype(str),
            "Linha CSV": data.index,
        })
    for algorithm, name in SHORT_ALGORITHM_NAMES.items():
        alignment = comparison["alignments"][algorithm]
        memberships[name] = comparison["labels"][algorithm].map(lambda cid: _membership_label(alignment, cid))
    memberships["Diverge"] = comparison["different_assignments"]

    profiles = []
    for item in comparison["profiles"]:
        cluster = item["cluster"]
        row = {
            "Algoritmo": SHORT_ALGORITHM_NAMES[item["algorithm"]],
            "Grupo": _membership_label(comparison["alignments"][item["algorithm"]], cluster["id"]),
            "n": cluster["count"],
            "Perfil": _short_profile(cluster),
        }
        row.update({VARIABLE_CODES[var]: cluster["means"][var] for var in VARIABLES})
        row["Integrantes"] = _members_text(item["members"], codes, is_team_profile)
        profiles.append(row)

    highlights = []
    for item in selected["kmeans"]["highlights"]:
        row = {
            "Padrão": item["title"].replace("Cluster com ", "").capitalize(),
            "Unidade": "desvios padrão" if item["key"] == "equilibrado" else item["unit"],
        }
        for algorithm, name in SHORT_ALGORITHM_NAMES.items():
            match = next((value for value in selected[algorithm]["highlights"] if value["key"] == item["key"]), None)
            row[name] = (
                f"{_membership_label(comparison['alignments'][algorithm], match['cluster_id'])} · "
                f"{fmt(match['mean_value'])}"
            ) if match else "Sem grupo real"
        highlights.append(row)

    agreement = pd.DataFrame([
        {"Algoritmo A": SHORT_ALGORITHM_NAMES[pair["left"]],
         "Algoritmo B": SHORT_ALGORITHM_NAMES[pair["right"]], "ARI": pair["ari"],
         "Observações comuns": pair["count"], "Cobertura (%)": pair["coverage"]}
        for pair in comparison["pairs"]
    ]).sort_values("ARI", ascending=False, na_position="last")

    return {
        "result_comparison": comparison,
        "memberships_comparison_table": table_html(memberships),
        "profiles_comparison_table": table_html(_with_integers(pd.DataFrame(profiles)), group_by="Algoritmo"),
        "highlights_comparison_table": table_html(pd.DataFrame(highlights)),
        "membership_agreement_chart": chart_html(build_membership_agreement_heatmap(comparison)),
        "membership_agreement_table": table_html(_with_integers(agreement)),
        "membership_comparison_charts": [
            {"result": result, "chart": chart_html(build_membership_comparison_scatter(comparison, algorithm))}
            for algorithm, result in selected.items()
        ],
    }
