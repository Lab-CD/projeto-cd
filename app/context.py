"""Shared dataset loading and filter context for all projects."""
from collections import OrderedDict

from analytics.clustering import CLUSTERING_ALGORITHMS, aggregate_team_profiles, prepare_full_league_dataset
from analytics.clustering_service import ClusteringAnalysis
from analytics.data import load_dataset, prepare_dataset, source_metadata
from analytics.descriptive import describe_by_team
from analytics.feature_selection import (
    DEFAULT_HYBRID_METHODS,
    HYBRID_TECHNIQUES,
    TECHNIQUE_LABELS,
    TOP_N_OPTIONS,
    compare_teams_for_target,
    compute_method_results,
    run_feature_selection,
    run_stability,
)
from analytics.feature_selection_charts import (
    build_hybrid_rank_heatmap,
    build_hybrid_score_chart,
    build_stability_chart,
    build_teams_target_comparison_chart,
    build_technique_bar_chart,
    build_vif_chart,
)
from analytics.outliers import METHODS, detect_outliers
from analytics.quality import audit_quality
from analytics.schema import SCHEMA
from app.formatting import chart_html, fmt_pvalue, table_html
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
        "source": project["source"],
        "scope_label": scope_label,
        "active_rows": active_rows,
    }


def overview_context(project, context):
    visible_teams = context["visible_teams"]
    dataframe = project["df"]

    team_cards = []
    for team_id, team in visible_teams.items():
        team_games = dataframe.loc[dataframe["time_id"] == team_id]
        team_cards.append({
            **team,
            "id": team_id,
            "games": len(team_games),
            "wins": int(team_games["venceu"].sum()),
            "summary": project["summaries"][(team_id, "pontos")],
        })

    boxplot = build_boxplot(
        dataframe, context["variable"], project["summaries"], visible_teams
    )
    return {
        "cards": team_cards,
        "timeline": chart_html(build_timeline(dataframe, visible_teams)),
        "overview_box": chart_html(boxplot),
    }


def preparation_context(project):
    return {"transformations_table": table_html(project["transformations"])}


def dictionary_context(project):
    return {"dictionary_table": table_html(pd.DataFrame(dictionary_rows(project["prepared"])))}


def _unit_for_statistic(statistic_key, variable_unit):
    if statistic_key in COUNT_STATISTICS:
        return "jogos"
    if statistic_key == "cv":
        return "%"
    if statistic_key in DIMENSIONLESS_STATISTICS:
        return "adimensional"
    if statistic_key == "variance":
        return f"({variable_unit})²"
    return variable_unit


def _statistics_rows(summaries_by_team, variable_unit):
    rows = []
    for label, statistic_key in DESCRIPTIVE_STATISTICS:
        row = {
            "Medida": label,
            "Unidade": _unit_for_statistic(statistic_key, variable_unit),
        }
        for team_name, summary in summaries_by_team.items():
            row[team_name] = summary[statistic_key]
        rows.append(row)
    return rows


def _extreme_rows(team, summary, dataframe, value_column):
    rows = []
    for row_id, value in summary["outliers"].items():
        game = dataframe.loc[row_id]
        rows.append({
            "Equipe": team["name"],
            "Data": game["data_partida"],
            "Confronto": game["confronto"],
            "Partida": game["partida_id"],
            "Linha CSV": int(row_id),
            value_column: value,
            "Extremo": "Inferior" if value < summary["lower"] else "Superior",
        })
    return rows


def _sensitivity_rows(team, summary, series, unit):
    series_without_outliers = series.drop(index=summary["outliers"].index)
    summary_without_outliers = describe_series(series_without_outliers)

    def scenario_row(scenario, scenario_summary):
        return {
            "Equipe": team["name"],
            "Cenário": scenario,
            "n": scenario_summary["n"],
            f"Desvio ({unit})": scenario_summary["std"],
            f"IQR ({unit})": scenario_summary["iqr"],
            f"Média ({unit})": scenario_summary["mean"],
        }

    return [
        scenario_row("Todos os valores válidos", summary),
        scenario_row("Sem sinalizados IQR (sensibilidade)", summary_without_outliers),
    ]


def descriptive_context(project, context):
    variable = context["variable"]
    dataframe = project["df"]
    visible_teams = context["visible_teams"]
    unit = SCHEMA[variable]["unit"]

    summaries_by_team = {}
    distribution_cards = []
    extreme_rows = []
    sensitivity_rows = []

    for team_id, team in visible_teams.items():
        summary = project["summaries"][(team_id, variable)]
        series = dataframe.loc[dataframe["time_id"] == team_id, variable]
        summaries_by_team[team["name"]] = summary

        distribution_cards.append({
            "team": team,
            "summary": summary,
            "histogram": chart_html(build_histogram(series, variable, team)),
        })
        extreme_rows += _extreme_rows(team, summary, dataframe, f"Valor ({unit})")
        sensitivity_rows += _sensitivity_rows(team, summary, series, unit)

    boxplot = build_boxplot(dataframe, variable, project["summaries"], visible_teams)
    return {
        "statistics_table": table_html(pd.DataFrame(_statistics_rows(summaries_by_team, unit))),
        "distributions": distribution_cards,
        "boxplot": chart_html(boxplot),
        "extremes_table": table_html(pd.DataFrame(extreme_rows)),
        "sensitivity_table": table_html(pd.DataFrame(sensitivity_rows)),
    }


def _unit_for_comparison_matrix(statistic_key, variable):
    if statistic_key == "cv":
        return "%"
    if statistic_key == "skew":
        return "adimensional"
    return SCHEMA[variable]["unit"]


def matrix_table(project, statistic_key, visible_teams):
    rows = []
    for variable in VARIABLES:
        row = {
            "Variável": SCHEMA[variable]["label"],
            "Unidade": _unit_for_comparison_matrix(statistic_key, variable),
        }
        for team_id, team in visible_teams.items():
            row[team["name"]] = project["summaries"][(team_id, variable)][statistic_key]
        rows.append(row)
    return table_html(pd.DataFrame(rows))


def _unit_for_measure(measure, variable):
    unit = SCHEMA[variable]["unit"]
    if measure == "cv":
        return "%"
    if measure == "variance":
        return f"({unit})²"
    return unit


def _team_detail_rows(project, variable, visible_teams):
    rows = []
    for team_id, team in visible_teams.items():
        summary = project["summaries"][(team_id, variable)]
        rows.append({
            "Variável": SCHEMA[variable]["label"],
            "Equipe": team["short"],
            "Unidade": SCHEMA[variable]["unit"],
            "n válido": summary["n"],
            "Média": summary["mean"],
            "Desvio": summary["std"],
            "Amplitude": summary["range"],
            "Q1": summary["q1"],
            "Q3": summary["q3"],
            "IQR": summary["iqr"],
            "CV (%)": summary["cv"],
            "G1 (adimensional)": summary["skew"],
        })
    return rows


def _compare_two_teams(project, variable, visible_teams):
    cv_by_team = [
        (team_id, project["summaries"][(team_id, variable)]["cv"])
        for team_id in visible_teams
        if np.isfinite(project["summaries"][(team_id, variable)]["cv"])
    ]
    if len(cv_by_team) != 2:
        return None

    lowest_cv, highest_cv = sorted(cv_by_team, key=lambda pair: pair[1])
    iqr_by_team = sorted(
        ((team_id, project["summaries"][(team_id, variable)]["iqr"]) for team_id in visible_teams),
        key=lambda pair: pair[1],
    )
    narrowest_iqr, widest_iqr = iqr_by_team

    return {
        "variable": variable,
        "label": SCHEMA[variable]["label"],
        "low": visible_teams[lowest_cv[0]]["name"],
        "low_cv": lowest_cv[1],
        "high": visible_teams[highest_cv[0]]["name"],
        "high_cv": highest_cv[1],
        "tie": bool(np.isclose(lowest_cv[1], highest_cv[1])),
        "iqr_low_team": visible_teams[narrowest_iqr[0]]["name"],
        "iqr_low": narrowest_iqr[1],
        "iqr_high_team": visible_teams[widest_iqr[0]]["name"],
        "iqr_high": widest_iqr[1],
        "iqr_tie": bool(np.isclose(narrowest_iqr[1], widest_iqr[1])),
    }


def comparison_context(project, context):
    variable = context["variable"]
    measure = context["measure"]
    visible_teams = context["visible_teams"]

    zscore_reference = None
    if measure == "zscore":
        values_by_team, zscore_reference = standardized_team_means(
            project["df"], variable, TEAMS
        )
        unit = "desvios padrão (adimensional)"
    else:
        values_by_team = {
            team_id: project["summaries"][(team_id, variable)][measure]
            for team_id in visible_teams
        }
        unit = _unit_for_measure(measure, variable)

    detail_rows = []
    team_comparisons = []
    for each_variable in VARIABLES:
        detail_rows += _team_detail_rows(project, each_variable, visible_teams)
        comparison = _compare_two_teams(project, each_variable, visible_teams)
        if comparison:
            team_comparisons.append(comparison)

    bar_chart = build_bars(values_by_team, variable, visible_teams, MEASURES[measure], unit)
    measure_values = [
        {"team": team, "value": values_by_team.get(team_id, np.nan)}
        for team_id, team in visible_teams.items()
    ]
    return {
        "measure_values": measure_values,
        "measure_label": MEASURES[measure],
        "measure_unit": unit,
        "bar_chart": chart_html(bar_chart),
        "reference": zscore_reference,
        "cv_table": matrix_table(project, "cv", visible_teams),
        "iqr_table": matrix_table(project, "iqr", visible_teams),
        "skew_table": matrix_table(project, "skew", visible_teams),
        "comparison_details": table_html(pd.DataFrame(detail_rows)),
        "comparisons": team_comparisons,
    }


def _audit_for_selection(project, context):
    if context["selected_team"] == BOTH_TEAMS:
        return project["quality"]

    selected_rows = project["prepared"]["time_id"].isin(context["visible_teams"])
    return audit_quality(
        project["prepared"].loc[selected_rows],
        project["raw"].loc[selected_rows],
        TEAMS,
        project["original"],
    )


def _detector_overview(project, visible_teams):
    summary_rows = []
    flag_counts = []

    for variable in VARIABLES:
        counts_for_variable = []
        for method, method_name in METHODS.items():
            total_flagged = 0
            results = []
            for team_id, team in visible_teams.items():
                result = project["detectors"][(team_id, variable, method)]
                results.append(result)
                summary_rows.append({
                    "Equipe": team["short"],
                    "Variável": SCHEMA[variable]["label"],
                    "Método": method_name,
                    "n válido": result["n"],
                    "Sinalizados": result["count"],
                    "Estado": result["status"],
                })
                total_flagged += result["count"] or 0

            method_not_applicable_everywhere = all(
                result["count"] is None for result in results
            )
            counts_for_variable.append(
                None if method_not_applicable_everywhere else total_flagged
            )
        flag_counts.append(counts_for_variable)

    return summary_rows, flag_counts


def _flagged_rows(result):
    return result["rows"].loc[result["rows"]["sinalizado"]]


def quality_context(project, context):
    visible_teams = context["visible_teams"]
    variable = context["variable"]
    method = context["method"]
    unit = SCHEMA[variable]["unit"]
    audit = _audit_for_selection(project, context)

    detector_summary_rows, flag_counts = _detector_overview(project, visible_teams)

    detector_details = []
    occurrence_rows = []
    for team_id, team in visible_teams.items():
        result = project["detectors"][(team_id, variable, method)]
        detector_details.append({"team": team, "result": result})

        for row_id, flagged in _flagged_rows(result).iterrows():
            game = project["df"].loc[row_id]
            occurrence_rows.append({
                "Equipe": team["name"],
                "Data": game["data_partida"],
                "Confronto": game["confronto"],
                "Partida": game["partida_id"],
                "Linha CSV": int(row_id),
                f"Valor ({unit})": flagged["valor"],
                "Escore": flagged["escore"],
                "Método": result["name"],
                "Limiar": result["threshold"],
            })

    audit_summary = audit["summary"]
    issues = audit["issues"]
    heatmap = build_detection_heatmap(flag_counts, VARIABLES, METHODS.values())

    return {
        "audit_table": table_html(audit_summary),
        "issues_table": table_html(issues),
        "missing_count": int(audit_summary["Ausentes na leitura"].sum()),
        "invalid_count": int(issues["Linha CSV"].nunique()) if len(issues) else 0,
        "duplicate_count": audit["exact_duplicates"],
        "duplicate_key_rows": audit["duplicate_key_rows"],
        "detector_details": detector_details,
        "outlier_occurrences": table_html(pd.DataFrame(occurrence_rows)),
        "detectors_table": table_html(pd.DataFrame(detector_summary_rows)),
        "detection_heatmap": chart_html(heatmap),
    }


def _team_insight(team, summaries_by_variable):
    with_valid_skew = [
        (variable, summary) for variable, summary in summaries_by_variable
        if np.isfinite(summary["skew"])
    ]
    with_valid_cv = [
        (variable, summary) for variable, summary in summaries_by_variable
        if np.isfinite(summary["cv"])
    ]

    return {
        "team": team,
        "skewed": max(with_valid_skew, key=lambda pair: abs(pair[1]["skew"])) if with_valid_skew else None,
        "stable": min(with_valid_cv, key=lambda pair: pair[1]["cv"]) if with_valid_cv else None,
        "variable": max(with_valid_cv, key=lambda pair: pair[1]["cv"]) if with_valid_cv else None,
        "summaries": summaries_by_variable,
    }


def _percentage_change(original_value, new_value):
    if original_value > 0:
        return 100 * (original_value - new_value) / original_value
    return np.nan


def _outlier_sensitivity(team, variable, summary, series):
    without_outliers = describe_series(series.drop(index=summary["outliers"].index))
    std_drop = _percentage_change(summary["std"], without_outliers["std"])
    iqr_change = _percentage_change(summary["iqr"], without_outliers["iqr"])
    iqr_change = abs(iqr_change) if np.isfinite(iqr_change) else iqr_change

    row = {
        "Equipe": team["short"],
        "Variável": SCHEMA[variable]["label"],
        "Unidade": SCHEMA[variable]["unit"],
        "Sinalizados IQR": summary["outlier_count"],
        "Desvio completo": summary["std"],
        "Desvio sem sinalizados": without_outliers["std"],
        "IQR completo": summary["iqr"],
        "IQR sem sinalizados": without_outliers["iqr"],
        "Queda do desvio (%)": std_drop,
        "Mudança absoluta do IQR (%)": iqr_change,
    }
    return row, std_drop, iqr_change


def synthesis_context(project, context):
    visible_teams = context["visible_teams"]
    dataframe = project["df"]

    team_insights = []
    sensitivity_rows = []
    std_inflated_by_extremes = []

    for team_id, team in visible_teams.items():
        summaries_by_variable = [
            (variable, project["summaries"][(team_id, variable)]) for variable in VARIABLES
        ]
        team_insights.append(_team_insight(team, summaries_by_variable))

        for variable, summary in summaries_by_variable:
            series = dataframe.loc[dataframe["time_id"] == team_id, variable]
            row, std_drop, iqr_change = _outlier_sensitivity(team, variable, summary, series)
            sensitivity_rows.append(row)

            std_dropped_more_than_iqr = (
                summary["outlier_count"]
                and np.isfinite(std_drop)
                and np.isfinite(iqr_change)
                and std_drop > iqr_change
            )
            if std_dropped_more_than_iqr:
                std_inflated_by_extremes.append({
                    "team": team["name"],
                    "variable": SCHEMA[variable]["label"],
                    "std_drop": std_drop,
                    "iqr_change": iqr_change,
                })

    most_skewed_variables = [
        insight["skewed"][0] for insight in team_insights if insight["skewed"]
    ]
    same_skew_pattern_in_both_teams = (
        len(most_skewed_variables) == 2 and len(set(most_skewed_variables)) == 1
    )

    return {
        "team_insights": team_insights,
        "comparisons": comparison_context(project, context)["comparisons"],
        "cv_table": matrix_table(project, "cv", visible_teams),
        "iqr_table": matrix_table(project, "iqr", visible_teams),
        "repeated_skew": same_skew_pattern_in_both_teams,
        "influence": std_inflated_by_extremes,
        "sensitivity_all": table_html(pd.DataFrame(sensitivity_rows)),
    }


def _all_flagged_occurrences(project, variable, visible_teams):
    occurrences = []
    for team_id, team in visible_teams.items():
        for method, method_name in METHODS.items():
            result = project["detectors"][(team_id, variable, method)]
            for row_id, flagged in _flagged_rows(result).iterrows():
                game = project["df"].loc[row_id]
                occurrences.append({
                    "Equipe": team["name"],
                    "Data": game["data_partida"],
                    "Partida": game["partida_id"],
                    "Confronto": game["confronto"],
                    "Variável": SCHEMA[variable]["label"],
                    "Unidade": SCHEMA[variable]["unit"],
                    "Método": method_name,
                    "Valor": flagged["valor"],
                    "Escore": flagged["escore"],
                    "Limiar": result["threshold"],
                })
    return occurrences


def full_report_context(project, context):
    visible_teams = context["visible_teams"]

    report = {
        **dictionary_context(project),
        **preparation_context(project),
        **quality_context(project, context),
        **comparison_context(project, context),
        **synthesis_context(project, context),
    }

    variable_chapters = []
    all_occurrences = []
    for variable in VARIABLES:
        chapter_context = {**context, "variable": variable}
        mean_by_team = {
            team_id: project["summaries"][(team_id, variable)]["mean"]
            for team_id in visible_teams
        }
        mean_bar_chart = build_bars(
            mean_by_team, variable, visible_teams, "Média", SCHEMA[variable]["unit"]
        )
        variable_chapters.append({
            "variable": variable,
            **descriptive_context(project, chapter_context),
            "bar_chart": chart_html(mean_bar_chart),
        })
        all_occurrences += _all_flagged_occurrences(project, variable, visible_teams)

    report["variable_chapters"] = variable_chapters
    report["all_outlier_occurrences"] = table_html(pd.DataFrame(all_occurrences))
    return report


def _centroids_dataframe(cluster_result):
    rows = []
    for variable in VARIABLES:
        meta = SCHEMA[variable]
        for measure_name, source_key, unit_label in [
            ("Média (Centroide)", "means", meta["unit"]),
            ("Mediana", "medians", meta["unit"]),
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
            rows.append(row)
    return pd.DataFrame(rows)


def _render_cluster_bundle(cluster_result, k_eval, variable, variable_y, is_team_profile=False):
    scatter_y = variable_y if variable_y != variable else (
        "assistencias" if variable != "assistencias" else "pontos"
    )
    return {
        "cluster_result": cluster_result,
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
            build_cluster_timeline(cluster_result, variable, is_team_profile=is_team_profile)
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
    }


def clustering_part1_context(project, context):
    visible_teams = context["visible_teams"]
    scope_df = project["df"].loc[project["df"]["time_id"].isin(visible_teams)].copy()
    k = context["k"]
    variable = context["variable"]
    variable_y = context["variable_y"]

    k_eval = evaluate_across_k(scope_df, VARIABLES, algorithm="kmeans", k_values=CLUSTER_K_VALUES)
    active_result = k_eval["by_k"][k]
    return _render_cluster_bundle(active_result, k_eval, variable, variable_y, is_team_profile=False)


def clustering_part2_context(project, context):
    visible_teams = context["visible_teams"]
    scope_df = project["df"].loc[project["df"]["time_id"].isin(visible_teams)].copy()
    k = context["k"]
    algorithm = context["algorithm"]
    variable = context["variable"]
    variable_y = context["variable_y"]

    algo_comparison = compare_all_algorithms(scope_df, VARIABLES, k_values=CLUSTER_K_VALUES)
    k_eval = evaluate_across_k(scope_df, VARIABLES, algorithm=algorithm, k_values=CLUSTER_K_VALUES)
    active_result = algo_comparison["results"][(algorithm, k)]

    bundle = _render_cluster_bundle(active_result, k_eval, variable, variable_y, is_team_profile=False)
    bundle.update({
        "algo_comparison": algo_comparison,
        "algorithms_table": table_html(algo_comparison["table"]),
        "algorithms_chart": chart_html(build_algorithms_comparison_chart(algo_comparison)),
        "best_algo_config": algo_comparison["best_config"],
    })
    return bundle


def clustering_part3_context(project, context):
    k = context["k"]
    algorithm = context["algorithm"]
    variable = context["variable"]
    variable_y = context["variable_y"]
    league_mode = context["league_mode"]
    is_team_profile = league_mode == "equipes"

    team_profiles = project["team_profiles"]
    team_algo_comparison = compare_all_algorithms(team_profiles, VARIABLES, k_values=CLUSTER_K_VALUES)
    team_k_eval = evaluate_across_k(team_profiles, VARIABLES, algorithm=algorithm, k_values=CLUSTER_K_VALUES)
    team_active_result = team_algo_comparison["results"][(algorithm, k)]
    questions = analyze_league_questions(team_profiles, team_active_result)

    if is_team_profile:
        active_result = team_active_result
        active_k_eval = team_k_eval
        active_algo_comparison = team_algo_comparison
    else:
        league_df = project["league_df"]
        active_algo_comparison = compare_all_algorithms(league_df, VARIABLES, k_values=CLUSTER_K_VALUES)
        active_k_eval = evaluate_across_k(league_df, VARIABLES, algorithm=algorithm, k_values=CLUSTER_K_VALUES)
        active_result = active_algo_comparison["results"][(algorithm, k)]

    bundle = _render_cluster_bundle(
        active_result, active_k_eval, variable, variable_y, is_team_profile=is_team_profile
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
        "algo_comparison": active_algo_comparison,
        "algorithms_table": table_html(active_algo_comparison["table"]),
        "algorithms_chart": chart_html(build_algorithms_comparison_chart(active_algo_comparison)),
        "best_algo_config": active_algo_comparison["best_config"],
        "win_pct_cluster_table": table_html(pd.DataFrame(win_pct_rows)),
        "teams_total": len(team_profiles),
        "league_games_total": len(project["league_df"]),
    })
    return bundle


FS_CACHE_SIZE = 96


def _fs_cache_get(project, key, compute):
    """Cache LRU por processo: os modelos (RF, LassoCV, permutação, bootstrap) só rodam uma vez
    por combinação recorte × alvo × tratamento de vazamento."""
    cache = project.setdefault("_feature_selection_cache", OrderedDict())
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    value = compute()
    cache[key] = value
    if len(cache) > FS_CACHE_SIZE:
        cache.popitem(last=False)
    return value


def _cached_method_results(project, team_ids, target, exclude_det):
    def compute():
        scope_df = project["df"].loc[project["df"]["time_id"].isin(team_ids)]
        return compute_method_results(scope_df, target, exclude_deterministic=exclude_det)

    return _fs_cache_get(project, ("methods", tuple(sorted(team_ids)), target, exclude_det), compute)


def _cached_feature_selection(project, team_ids, target, exclude_det, hybrid_methods):
    scope_df = project["df"].loc[project["df"]["time_id"].isin(team_ids)]
    return run_feature_selection(
        scope_df,
        target=target,
        selected_hybrid_methods=hybrid_methods,
        exclude_deterministic=exclude_det,
        precomputed=_cached_method_results(project, team_ids, target, exclude_det),
    )


def _clean_ranking_table(df):
    clean = df.drop(columns=["codigo"], errors="ignore").copy()
    for column in clean.columns:
        if "p-value" in column:
            clean[column] = clean[column].map(fmt_pvalue)
    return clean


def feature_selection_context(project, context):
    visible_teams = list(context["visible_teams"])
    target = context["variable"]
    technique = context["technique"]
    top_n = context["top_n"]
    exclude_det = context["leakage_mode"] == "sem_vazamento"
    hybrid_methods = tuple(context["hybrid_methods"])

    fs_result = _cached_feature_selection(project, visible_teams, target, exclude_det, hybrid_methods)
    active_method = fs_result["methods"][technique]
    hybrid_df = fs_result["hybrid_table"]
    used_hybrid = tuple(fs_result["selected_hybrid_methods"])

    team_results = {
        team_id: _cached_feature_selection(project, [team_id], target, exclude_det, hybrid_methods)
        for team_id in TEAMS
    }
    team_comparison = compare_teams_for_target(
        project["df"],
        target=target,
        selected_hybrid_methods=hybrid_methods,
        exclude_deterministic=exclude_det,
        top_n=top_n,
        team_results=team_results,
    )

    stability = _fs_cache_get(
        project,
        ("stability", tuple(sorted(visible_teams)), target, exclude_det, used_hybrid, top_n),
        lambda: run_stability(fs_result, top_n=top_n),
    )

    method_cards = []
    for key, method_res in fs_result["methods"].items():
        clean_df = _clean_ranking_table(method_res["table"])
        method_cards.append({
            "key": key,
            "name": method_res["name"],
            "criterion": method_res["criterion"],
            "direction": method_res["direction"],
            "formula": method_res["formula"],
            "criteria_notes": method_res["criteria_notes"],
            "criteria_table": table_html(method_res["criteria_table"]),
            "bands_table": table_html(method_res["bands_table"]),
            "top3_table": table_html(clean_df.head(3)),
            "top5_table": table_html(clean_df.head(5)),
            "top10_table": table_html(clean_df.head(10)),
            "full_table": table_html(clean_df),
            "top3_siglas": clean_df.head(3)["Sigla"].tolist(),
            "top5_siglas": clean_df.head(5)["Sigla"].tolist(),
            "top10_siglas": clean_df.head(10)["Sigla"].tolist(),
        })

    clean_active = _clean_ranking_table(active_method["table"])
    clean_hybrid = _clean_ranking_table(hybrid_df)
    stability_df = stability["table"]

    return {
        "fs": fs_result,
        "active_method": active_method,
        "active_criteria_table": table_html(active_method["criteria_table"]),
        "active_bands_table": table_html(active_method["bands_table"]),
        "method_cards": method_cards,
        "used_hybrid_labels": [TECHNIQUE_LABELS[key] for key in used_hybrid],
        "active_top3_table": table_html(clean_active.head(3)),
        "active_top5_table": table_html(clean_active.head(5)),
        "active_top10_table": table_html(clean_active.head(10)),
        "active_full_table": table_html(clean_active),
        "hybrid_top3_table": table_html(clean_hybrid.head(3)),
        "hybrid_top5_table": table_html(clean_hybrid.head(5)),
        "hybrid_top10_table": table_html(clean_hybrid.head(10)),
        "hybrid_full_table": table_html(clean_hybrid),
        "technique_bar_chart": chart_html(
            build_technique_bar_chart(active_method, fs_result["target_label"], top_n=top_n)
        ),
        "hybrid_score_chart": chart_html(
            build_hybrid_score_chart(hybrid_df, fs_result["target_label"], top_n=top_n)
        ),
        "hybrid_heatmap_chart": chart_html(
            build_hybrid_rank_heatmap(hybrid_df, fs_result["target_label"], top_n=top_n)
        ),
        "vif_chart": chart_html(build_vif_chart(fs_result["methods"]["vif"])),
        "stability": stability,
        "stability_table": table_html(_clean_ranking_table(stability_df)),
        "stability_chart": chart_html(
            build_stability_chart(stability, fs_result["target_label"])
        ),
        "stable_siglas": stability_df.loc[stability_df[stability["freq_col"]] >= 80, "Sigla"].tolist(),
        "unstable_top_siglas": [
            sigla for sigla in hybrid_df.head(top_n)["Sigla"]
            if float(stability_df.loc[stability_df["Sigla"] == sigla, stability["freq_col"]].iloc[0]) < 50
        ],
        "team_comparison": team_comparison,
        "team_comparison_table": table_html(team_comparison["comparison_table"]),
        "team_comparison_chart": chart_html(
            build_teams_target_comparison_chart(
                team_comparison, fs_result["target_label"], top_n=top_n
            )
        ),
        "checklist_table": table_html(fs_result["diagnostics"]["checklist_table"]),
        "problematic_table": table_html(fs_result["diagnostics"]["problematic_table"]),
    }
