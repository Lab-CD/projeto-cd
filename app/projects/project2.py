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


def _centroids_dataframe(cluster_result):
    rows = []
    for variable in VARIABLES:
        meta = SCHEMA[variable]
        for measure_name, source_key, unit_label in [
            ("Média (Centroide)", "means", meta["unit"]),
            ("Mediana", "medians", meta["unit"]),
            ("Desvio padrão amostral", "stds", meta["unit"]),
            ("IQR", "iqrs", meta["unit"]),
            ("Centroide padronizado (Z-score)", "z_means", "desvios padrão (adimensional)"),
        ]:
            row = {
                "Variável": meta["label"],
                "Medida": measure_name,
                "Unidade": unit_label,
            }
            for summary in cluster_result["clusters"]:
                row[f"{summary['name']} (n={summary['count']})"] = summary[source_key][variable]
            rows.append(row)
    return pd.DataFrame(rows)


def _cluster_observations_dataframe(cluster_result, is_team_profile=False):
    df = cluster_result["data"].copy()
    rows = []
    if is_team_profile:
        ordered = df.sort_values(["cluster_id", "pontos"], ascending=[True, False])
        for _, item in ordered.iterrows():
            row = {
                "Cluster": item["cluster_name"],
                "Equipe": item["time"],
                "Sigla": item["sigla"],
                "Grupo 5": bool(item["grupo_5"]),
                "Jogos": int(item["jogos"]),
                "Vitórias": int(item["vitorias"]),
                "Aproveitamento (%)": float(item["aproveitamento_vitorias"]),
            }
            for variable in VARIABLES:
                row[f"{SCHEMA[variable]['label']} ({SCHEMA[variable]['unit']})"] = float(item[variable])
            if "confianca" in item:
                row["Probabilidade máxima (GMM)"] = float(item["confianca"])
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
            for variable in VARIABLES:
                row[f"{SCHEMA[variable]['label']} ({SCHEMA[variable]['unit']})"] = item[variable]
            if "confianca" in item:
                row["Probabilidade máxima (GMM)"] = float(item["confianca"])
            rows.append(row)
    return pd.DataFrame(rows)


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
        "boxplot_chart": chart_html(
            build_cluster_boxplot(cluster_result, variable)
        ),
        "radar_chart": chart_html(
            build_cluster_radar(cluster_result)
        ),
        "histogram_chart": chart_html(
            build_cluster_histogram(cluster_result, variable)
        ),
        "timeline_chart": chart_html(
            build_cluster_timeline(cluster_result, variable, is_team_profile=is_team_profile, league_games=league_games)
        ),
        "counts_bar_chart": chart_html(
            build_cluster_counts_bar(cluster_result, is_team_profile=is_team_profile)
        ),
        "k_comparison_chart": chart_html(
            build_k_comparison_chart(k_eval)
        ),
        "centroids_table": table_html(_centroids_dataframe(cluster_result)),
        "k_comparison_table": table_html(k_eval["table"]),
        "observations_table": table_html(
            _cluster_observations_dataframe(cluster_result, is_team_profile=is_team_profile)
        ),
        "points_assists_correlation": float(cluster_result["data"]["pontos"].corr(cluster_result["data"]["assistencias"])),
        "team_cluster_table": table_html(
            pd.crosstab(cluster_result["data"]["time"], cluster_result["data"]["cluster_name"],
                        normalize="index").mul(100).add_suffix(" (%)")
              .rename_axis(index="Equipe", columns=None).reset_index()
        ),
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


def clustering_part1_context(project, context):
    result, evaluation, _ = _evaluation(project, context, context["selected_team"])
    return _render_cluster_bundle(result, evaluation, context["variable"], context["variable_y"])


def clustering_part2_context(project, context):
    active_result, k_eval, algo_comparison = _evaluation(project, context, context["selected_team"], compare=True)
    bundle = _render_cluster_bundle(active_result, k_eval, context["variable"], context["variable_y"])
    bundle.update({
        "algo_comparison": algo_comparison,
        "algorithms_table": table_html(algo_comparison["table"]),
        "algorithms_chart": chart_html(build_algorithms_comparison_chart(algo_comparison)),
        "best_algo_config": algo_comparison["best_config"],
    })
    bundle.update(_result_comparison_context(algo_comparison, context))
    return bundle


def clustering_part3_context(project, context):
    k = context["k"]
    algorithm = context["algorithm"]
    variable = context["variable"]
    variable_y = context["variable_y"]
    league_mode = context["league_mode"]
    is_team_profile = league_mode == "equipes"

    team_profiles = project["team_profiles"]
    team_active_result = project["clustering"].run("equipes", algorithm=algorithm, k=k,
                                                 eps=context["eps"], min_samples=context["min_samples"])
    questions = analyze_league_questions(team_profiles, team_active_result)

    active_result, active_k_eval, active_algo_comparison = _evaluation(project, context, league_mode, compare=True)

    bundle = _render_cluster_bundle(
        active_result, active_k_eval, variable, variable_y, is_team_profile=is_team_profile,
        league_games=project["league_df"],
    )

    win_pct_rows = [
        {
            "Cluster": item["cluster_name"],
            "Perfil identificado": item["profile_title"],
            "Equipes (n)": item["count"],
            "Aproveitamento médio de vitórias (%)": item["mean_win_pct"],
            "Pontos médios (pontos/jogo)": item["mean_pts"],
            "Assistências médias (assistências/jogo)": item["mean_ast"],
            "Rebotes médios (rebotes/jogo)": item["mean_reb"],
            "Equipes no grupo": item["teams"],
        }
        for item in questions["win_pct_by_cluster"]
    ]

    bundle.update({
        "is_team_profile": is_team_profile,
        "questions": questions,
        "team_result": team_active_result,
        "nearest_teams_table": table_html(questions["nearest_pairs"]),
        "algo_comparison": active_algo_comparison,
        "algorithms_table": table_html(active_algo_comparison["table"]),
        "algorithms_chart": chart_html(build_algorithms_comparison_chart(active_algo_comparison)),
        "best_algo_config": active_algo_comparison["best_config"],
        "win_pct_cluster_table": table_html(pd.DataFrame(win_pct_rows)),
        "teams_total": len(team_profiles),
        "league_games_total": len(project["league_df"]),
    })
    bundle.update(_result_comparison_context(active_algo_comparison, context, is_team_profile))
    return bundle


def _result_comparison_context(evaluation, context, is_team_profile=False):
    selected = {
        algorithm: evaluation["results"][(algorithm, context["eps"] if algorithm == "dbscan" else context["k"])]
        for algorithm in CLUSTERING_ALGORITHMS
    }
    comparison = compare_cluster_results(selected)
    data = comparison["data"]
    if is_team_profile:
        memberships = data[["time", "sigla"]].rename(columns={"time": "Equipe", "sigla": "Sigla"}).copy()
    else:
        memberships = data[["time", "data_partida", "confronto"]].rename(columns={
            "time": "Equipe", "data_partida": "Data", "confronto": "Confronto",
        }).copy()
        memberships.insert(0, "Linha CSV", data.index)
    for algorithm, name in CLUSTERING_ALGORITHMS.items():
        alignment = comparison["alignments"][algorithm]
        memberships[name] = comparison["labels"][algorithm].map(
            lambda cid: "Ruído" if cid < 0 else f"{alignment[cid]['name']} · Cluster {cid + 1}"
        )
    memberships["Atribuições distintas após pareamento"] = comparison["different_assignments"]

    profiles = []
    for item in comparison["profiles"]:
        cluster = item["cluster"]
        row = {
            "Algoritmo": CLUSTERING_ALGORITHMS[item["algorithm"]], "Cluster original": cluster["name"],
            "Grupo comparativo": item["group"], "Observações": cluster["count"],
            "Perfil": cluster["profile_title"],
            "Interseção com o grupo do K-Means": item["overlap_count"] if not cluster["is_noise"] else None,
            "Interseção / tamanho do grupo (%)": item["overlap_percentage"],
        }
        row.update({SCHEMA[var]["original"] + " (média)": cluster["means"][var] for var in VARIABLES})
        row["Equipes integrantes" if is_team_profile else "Equipes (quantidade de partidas)"] = ", ".join(
            name if is_team_profile else f"{name} ({count})" for name, count in item["members"].items()
        )
        profiles.append(row)

    highlights = []
    for item in selected["kmeans"]["highlights"]:
        row = {"Padrão": item["title"], "Unidade da média": item["unit"]}
        for algorithm, name in CLUSTERING_ALGORITHMS.items():
            match = next((value for value in selected[algorithm]["highlights"] if value["key"] == item["key"]), None)
            row[name] = (
                f"{comparison['alignments'][algorithm][match['cluster_id']]['name']} · "
                f"Cluster {match['cluster_id'] + 1}: {fmt(match['mean_value'])}"
            ) if match else "Sem grupo real"
        highlights.append(row)

    return {
        "result_comparison": comparison,
        "memberships_comparison_table": table_html(memberships),
        "profiles_comparison_table": table_html(pd.DataFrame(profiles)),
        "highlights_comparison_table": table_html(pd.DataFrame(highlights)),
        "membership_agreement_chart": chart_html(build_membership_agreement_heatmap(comparison)),
        "membership_agreement_table": table_html(pd.DataFrame([
            {"Algoritmo A": CLUSTERING_ALGORITHMS[pair["left"]],
             "Algoritmo B": CLUSTERING_ALGORITHMS[pair["right"]], "ARI": fmt(pair["ari"], 4),
             "Observações comuns sem ruído": pair["count"], "Cobertura comum (%)": pair["coverage"]}
            for pair in comparison["pairs"]
        ])),
        "membership_comparison_charts": [
            {"result": result, "chart": chart_html(build_membership_comparison_scatter(comparison, algorithm))}
            for algorithm, result in selected.items()
        ],
    }
