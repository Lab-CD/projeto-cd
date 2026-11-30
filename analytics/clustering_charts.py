import numpy as np
import plotly.graph_objects as go

from analytics.charts import (
    BOXPLOT_HEIGHT,
    LIMIT_LINE_COLOR,
    MEAN_COLOR,
    MODE_COLOR,
    style_figure,
)
from analytics.descriptive import valid_values
from analytics.schema import SCHEMA
from config import CLUSTER_COLORS, VARIABLES


def _hex_to_rgba(hex_color, alpha=0.22):
    clean = hex_color.lstrip("#")
    if len(clean) != 6:
        return f"rgba(28, 112, 92, {alpha})"
    r = int(clean[0:2], 16)
    g = int(clean[2:4], 16)
    b = int(clean[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha})"


def build_cluster_scatter(cluster_result, x_variable, y_variable, is_team_profile=False):
    figure = go.Figure()
    df = cluster_result["data"]
    x_meta = SCHEMA[x_variable]
    y_meta = SCHEMA[y_variable]

    for summary in cluster_result["clusters"]:
        cid = summary["id"]
        sub = df.loc[df["cluster_id"] == cid]
        if sub.empty:
            continue

        if is_team_profile:
            custom_data = np.column_stack([
                sub["time"].astype(str),
                sub["sigla"].astype(str),
                sub["aproveitamento_vitorias"].round(2),
            ])
            hover_template = (
                "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                f"{x_meta['label']}: %{{x:.2f}} {x_meta['unit']}<br>"
                f"{y_meta['label']}: %{{y:.2f}} {y_meta['unit']}<br>"
                "Aproveitamento: %{customdata[2]:.2f}%<extra>"
                + summary["name"]
                + "</extra>"
            )
            text_labels = sub["sigla"].astype(str).tolist()
            mode = "markers+text"
        else:
            dates = [
                d.strftime("%d/%m/%Y") if hasattr(d, "strftime") and str(d) != "NaT" else "—"
                for d in sub["data_partida"]
            ]
            custom_data = np.column_stack([
                sub["time"].astype(str),
                dates,
                sub["confronto"].astype(str),
            ])
            hover_template = (
                "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                "%{customdata[2]}<br>"
                f"{x_meta['label']}: %{{x:.0f}} {x_meta['unit']}<br>"
                f"{y_meta['label']}: %{{y:.0f}} {y_meta['unit']}<extra>"
                + summary["name"]
                + "</extra>"
            )
            text_labels = None
            mode = "markers"

        figure.add_trace(go.Scatter(
            x=sub[x_variable].astype(float),
            y=sub[y_variable].astype(float),
            mode=mode,
            text=text_labels,
            textposition="top center",
            name=f"{summary['name']} (n={summary['count']})",
            customdata=custom_data,
            marker={
                "color": summary["color"],
                "size": 11 if is_team_profile else 9,
                "opacity": 0.82,
                "line": {"width": 1, "color": "white"},
            },
            hovertemplate=hover_template,
        ))

        if not summary["is_noise"]:
            figure.add_trace(go.Scatter(
                x=[summary["means"][x_variable]],
                y=[summary["means"][y_variable]],
                mode="markers",
                name=f"Centroide · {summary['name']}",
                marker={
                    "color": summary["color"],
                    "size": 16,
                    "symbol": "star-diamond",
                    "line": {"width": 2, "color": "#192d3d"},
                },
                hovertemplate=(
                    f"<b>Centroide {summary['name']}</b><br>"
                    f"{x_meta['label']} médio: %{{x:.2f}} {x_meta['unit']}<br>"
                    f"{y_meta['label']} médio: %{{y:.2f}} {y_meta['unit']}<extra></extra>"
                ),
            ))

    if is_team_profile and "grupo_5" in df.columns:
        g5 = df.loc[df["grupo_5"]]
        if not g5.empty:
            figure.add_trace(go.Scatter(
                x=g5[x_variable].astype(float),
                y=g5[y_variable].astype(float),
                mode="markers",
                name="Destaque Grupo 5 (CHI / MIN)",
                marker={
                    "color": "rgba(0,0,0,0)",
                    "size": 20,
                    "symbol": "circle-open",
                    "line": {"width": 3, "color": "#192d3d"},
                },
                hoverinfo="skip",
            ))

    return style_figure(
        figure,
        f"Dispersão por cluster · {x_meta['label']} vs. {y_meta['label']} ({cluster_result['algorithm_name']}, {cluster_result['configuration']})",
        f"{x_meta['label']} ({x_meta['unit']})",
        f"{y_meta['label']} ({y_meta['unit']})",
        440,
    )


def build_cluster_pca_scatter(cluster_result, is_team_profile=False):
    figure = go.Figure()
    df = cluster_result["data"]
    var1, var2 = cluster_result["pca_variance"]

    for summary in cluster_result["clusters"]:
        cid = summary["id"]
        sub = df.loc[df["cluster_id"] == cid]
        if sub.empty:
            continue

        if is_team_profile:
            custom_data = np.column_stack([
                sub["time"].astype(str),
                sub["sigla"].astype(str),
                sub["pontos"].round(2),
            ])
            hover_template = (
                "<b>%{customdata[0]} (%{customdata[1]})</b><br>"
                "PC1: %{x:.2f} · PC2: %{y:.2f}<br>"
                "Pontos médios: %{customdata[2]:.2f}<extra>"
                + summary["name"]
                + "</extra>"
            )
            text_labels = sub["sigla"].astype(str).tolist()
            mode = "markers+text"
        else:
            custom_data = np.column_stack([
                sub["time"].astype(str),
                sub["confronto"].astype(str),
                sub["pontos"].astype(float),
            ])
            hover_template = (
                "<b>%{customdata[0]}</b> · %{customdata[1]}<br>"
                "PC1: %{x:.2f} · PC2: %{y:.2f}<br>"
                "Pontos: %{customdata[2]:.0f}<extra>"
                + summary["name"]
                + "</extra>"
            )
            text_labels = None
            mode = "markers"

        figure.add_trace(go.Scatter(
            x=sub["pca_1"].astype(float),
            y=sub["pca_2"].astype(float),
            mode=mode,
            text=text_labels,
            textposition="top center",
            name=f"{summary['name']} (n={summary['count']})",
            customdata=custom_data,
            marker={
                "color": summary["color"],
                "size": 11 if is_team_profile else 9,
                "opacity": 0.82,
                "line": {"width": 1, "color": "white"},
            },
            hovertemplate=hover_template,
        ))

    return style_figure(
        figure,
        f"Projeção multivariada (PCA 2D das 7 variáveis) · {cluster_result['algorithm_name']} ({cluster_result['configuration']})",
        f"Componente Principal 1 ({var1:.1f}% da variância)",
        f"Componente Principal 2 ({var2:.1f}% da variância)",
        430,
    )


def build_cluster_boxplot(cluster_result, variable):
    figure = go.Figure()
    df = cluster_result["data"]
    metadata = SCHEMA[variable]
    legends_shown = set()

    for position, summary in enumerate(cluster_result["clusters"]):
        cid = summary["id"]
        stats_summary = summary["variable_stats"][variable]
        if not stats_summary["n"]:
            continue

        figure.add_trace(go.Box(
            x=[position],
            q1=[stats_summary["q1"]],
            median=[stats_summary["median"]],
            q3=[stats_summary["q3"]],
            lowerfence=[stats_summary["whisker_low"]],
            upperfence=[stats_summary["whisker_high"]],
            width=0.36,
            name=summary["name"],
            marker_color=summary["color"],
            fillcolor=summary["color"],
            opacity=0.62,
            boxpoints=False,
        ))

        markers = [
            ("Média", [stats_summary["mean"]], "diamond", MEAN_COLOR),
            ("Moda(s)", stats_summary["modes"], "x", MODE_COLOR),
        ]
        for marker_name, marker_vals, symbol, color in markers:
            if not marker_vals:
                continue
            show_leg = marker_name not in legends_shown
            figure.add_trace(go.Scatter(
                x=[position] * len(marker_vals),
                y=marker_vals,
                mode="markers",
                name=marker_name,
                marker={"symbol": symbol, "size": 10, "color": color},
                showlegend=show_leg,
                hovertemplate=f"{summary['name']} · {marker_name}: %{{y:.2f}}<extra></extra>",
            ))
            legends_shown.add(marker_name)

        for label, limit_val in [
            ("Limite inferior", stats_summary["lower"]),
            ("Limite superior", stats_summary["upper"]),
        ]:
            show_leg = "Limites teóricos (1,5 × IQR)" not in legends_shown
            figure.add_trace(go.Scatter(
                x=[position - 0.22, position + 0.22],
                y=[limit_val, limit_val],
                mode="lines",
                line={"color": LIMIT_LINE_COLOR, "dash": "dot", "width": 1.5},
                name="Limites teóricos (1,5 × IQR)",
                showlegend=show_leg,
                hovertemplate=f"{summary['name']} · {label}: %{{y:.2f}}<extra></extra>",
            ))
            legends_shown.add("Limites teóricos (1,5 × IQR)")

        sub_values = valid_values(df.loc[df["cluster_id"] == cid, variable])
        for ext_label, mask, symbol in [
            ("Outliers inferiores", sub_values < stats_summary["lower"], "triangle-down"),
            ("Outliers superiores", sub_values > stats_summary["upper"], "triangle-up"),
        ]:
            ext_vals = sub_values.loc[mask]
            if ext_vals.empty:
                continue
            show_leg = ext_label not in legends_shown
            figure.add_trace(go.Scatter(
                x=[position] * len(ext_vals),
                y=ext_vals.tolist(),
                mode="markers",
                name=ext_label,
                marker={"color": summary["color"], "size": 10, "symbol": symbol},
                showlegend=show_leg,
                hovertemplate=f"{summary['name']} · %{{y:.2f}} {metadata['unit']}<extra>{ext_label}</extra>",
            ))
            legends_shown.add(ext_label)

    figure.update_xaxes(
        tickmode="array",
        tickvals=list(range(len(cluster_result["clusters"]))),
        ticktext=[c["name"] for c in cluster_result["clusters"]],
    )
    return style_figure(
        figure,
        f"BoxPlot por cluster · {metadata['label']} ({cluster_result['algorithm_name']}, {cluster_result['configuration']})",
        "Cluster",
        metadata["unit"],
        BOXPLOT_HEIGHT,
    )


def build_cluster_radar(cluster_result):
    figure = go.Figure()
    labels = [SCHEMA[var]["label"] for var in VARIABLES]
    theta = labels + [labels[0]]
    # Polar radii cannot faithfully represent negative Z-scores. Shift every
    # radius by the same amount and label ticks with the original Z values.
    values = [c["z_means"][v] for c in cluster_result["clusters"] for v in VARIABLES]
    lower = min(-1, int(np.floor(min(values))))
    upper = max(1, int(np.ceil(max(values))))
    offset = -lower

    figure.add_trace(go.Scatterpolar(
        r=[offset] * len(theta),
        theta=theta,
        mode="lines",
        name="Média global (Z = 0)",
        line={"color": "#7a8a83", "dash": "dot", "width": 1.5},
        hoverinfo="skip",
    ))

    for summary in cluster_result["clusters"]:
        z_values = [summary["z_means"][var] for var in VARIABLES]
        r_closed = z_values + [z_values[0]]
        raw_means = [summary["means"][var] for var in VARIABLES]
        raw_closed = raw_means + [raw_means[0]]

        figure.add_trace(go.Scatterpolar(
            r=[z + offset for z in r_closed],
            theta=theta,
            mode="lines+markers",
            name=f"{summary['name']} (n={summary['count']})",
            fill="toself",
            fillcolor=_hex_to_rgba(summary["color"], 0.16),
            line={"color": summary["color"], "width": 2.4},
            marker={"size": 7, "color": summary["color"]},
            customdata=np.column_stack([r_closed, raw_closed]),
            hovertemplate=(
                "<b>%{theta}</b><br>"
                "Z-score médio: %{customdata[0]:.2f}<br>"
                "Média na escala original: %{customdata[1]:.2f}<extra>"
                + summary["name"]
                + "</extra>"
            ),
        ))

    figure.update_layout(
        polar={
            "radialaxis": {
                "visible": True,
                "gridcolor": "#e3e8df",
                "linecolor": "#d9e1dd",
                "range": [0, upper + offset + 0.2],
                "tickvals": [z + offset for z in range(lower, upper + 1)],
                "ticktext": [str(z) for z in range(lower, upper + 1)],
            },
            "angularaxis": {"gridcolor": "#e3e8df"},
            "bgcolor": "white",
        }
    )
    return style_figure(
        figure,
        f"Radar Chart — Perfil estatístico padronizado (Z-score) dos clusters · {cluster_result['algorithm_name']} ({cluster_result['configuration']})",
        "",
        "",
        460,
    )


def build_cluster_histogram(cluster_result, variable):
    figure = go.Figure()
    df = cluster_result["data"]
    metadata = SCHEMA[variable]
    edges = np.histogram_bin_edges(valid_values(df[variable]), bins="fd")
    bins = {"start": float(edges[0]), "end": float(edges[-1]), "size": float(edges[1] - edges[0])}

    for summary in cluster_result["clusters"]:
        cid = summary["id"]
        values = valid_values(df.loc[df["cluster_id"] == cid, variable])
        if values.empty:
            continue

        figure.add_trace(go.Histogram(
            x=values,
            xbins=bins,
            name=f"{summary['name']} (n={summary['count']})",
            marker_color=summary["color"],
            opacity=0.62,
            hovertemplate=(
                f"{summary['name']}<br>"
                f"Faixa de {metadata['label'].lower()}: %{{x}}<br>"
                "Frequência: %{y}<extra></extra>"
            ),
        ))

    figure.update_layout(barmode="overlay")
    return style_figure(
        figure,
        f"Histograma por cluster · Distribuição de {metadata['label'].lower()} ({cluster_result['algorithm_name']}, {cluster_result['configuration']})",
        metadata["unit"],
        "Quantidade de observações",
        410,
    )


def build_cluster_timeline(cluster_result, variable, is_team_profile=False, league_games=None):
    figure = go.Figure()
    df = cluster_result["data"].copy()
    metadata = SCHEMA[variable]

    if is_team_profile and league_games is not None:
        # Fixed season-level team memberships, observed game means by month.
        games = league_games.merge(df[["time_id", "cluster_id"]], on="time_id", how="inner")
        games["mes"] = games["data_partida"].dt.to_period("M").dt.to_timestamp()
        # Equal team weights within a month match the team-level unit of analysis.
        monthly_teams = games.groupby(["mes", "time_id", "cluster_id"], observed=True)[variable].mean().reset_index()
        monthly = monthly_teams.groupby(["mes", "cluster_id"], observed=True)[variable].mean().reset_index()
        for summary in cluster_result["clusters"]:
            sub = monthly.loc[monthly["cluster_id"].eq(summary["id"])].sort_values("mes")
            figure.add_trace(go.Scatter(x=sub["mes"], y=sub[variable].astype(float),
                                       mode="lines+markers", name=summary["name"],
                                       line={"color": summary["color"]}))
        figure.update_xaxes(tickformat="%m/%Y")
        return style_figure(figure, f"Evolução mensal das equipes por cluster · {metadata['label']}",
                            "Mês da temporada (grupos fixos da temporada)", metadata["unit"], 420)

    ordered = df.sort_values("data_partida")
    for team_name, team_games in ordered.groupby("time", observed=True):
        figure.add_trace(go.Scatter(
            x=team_games["data_partida"],
            y=team_games[variable].astype(float),
            mode="lines",
            name=f"Série · {team_name}",
            line={"color": "#cbd5d0", "width": 1.3},
            hoverinfo="skip",
        ))

    for summary in cluster_result["clusters"]:
        sub = ordered.loc[ordered["cluster_id"] == summary["id"]]
        if sub.empty:
            continue
        custom_data = np.column_stack([
            sub["time"].astype(str),
            sub["confronto"].astype(str),
        ])
        figure.add_trace(go.Scatter(
            x=sub["data_partida"],
            y=sub[variable].astype(float),
            mode="markers",
            name=f"{summary['name']} (n={summary['count']})",
            marker={
                "color": summary["color"],
                "size": 9,
                "line": {"width": 1, "color": "white"},
            },
            customdata=custom_data,
            hovertemplate=(
                "<b>%{customdata[0]}</b> · %{x|%d/%m/%Y}<br>"
                "%{customdata[1]}<br>"
                f"{metadata['label']}: %{{y:.0f}} {metadata['unit']}<extra>"
                + summary["name"]
                + "</extra>"
            ),
        ))

    figure.update_xaxes(tickformat="%d/%m/%Y", nticks=7)
    return style_figure(
        figure,
        f"Evolução dos clusters ao longo da temporada · {metadata['label']} ({cluster_result['algorithm_name']}, {cluster_result['configuration']})",
        "Data da partida",
        metadata["unit"],
        420,
    )


def build_cluster_counts_bar(cluster_result, is_team_profile=False):
    figure = go.Figure()
    df = cluster_result["data"]
    unit_label = "equipes" if is_team_profile else "jogos"

    has_multiple_teams = (
        not is_team_profile
        and "time" in df.columns
        and df["time"].nunique() > 1
        and df["time"].nunique() <= 3
    )

    if has_multiple_teams:
        team_colors = {"Chicago Bulls": "#bc3545", "Minnesota Timberwolves": "#137b69"}
        cluster_names = [c["name"] for c in cluster_result["clusters"]]
        for team_name, team_df in df.groupby("time", observed=True):
            counts = [
                int((team_df["cluster_id"] == c["id"]).sum())
                for c in cluster_result["clusters"]
            ]
            figure.add_trace(go.Bar(
                x=cluster_names,
                y=counts,
                name=str(team_name),
                marker_color=team_colors.get(str(team_name), "#24745c"),
                text=[str(c) for c in counts],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=f"<b>{team_name}</b><br>%{{x}}: %{{y}} {unit_label}<extra></extra>",
            ))
        figure.update_layout(barmode="group")
    else:
        for summary in cluster_result["clusters"]:
            figure.add_trace(go.Bar(
                x=[summary["name"]],
                y=[summary["count"]],
                name=summary["name"],
                marker_color=summary["color"],
                width=0.45,
                text=[f"{summary['count']} ({summary['percentage']:.1f}%)".replace(".", ",")],
                textposition="outside",
                cliponaxis=False,
                hovertemplate=(
                    f"<b>{summary['name']}</b><br>"
                    f"Quantidade: %{{y}} {unit_label} ({summary['percentage']:.2f}%)<extra></extra>"
                ),
            ))

    return style_figure(
        figure,
        f"Quantidade de {unit_label} por cluster ({cluster_result['algorithm_name']}, {cluster_result['configuration']})",
        "Cluster",
        f"Quantidade de {unit_label}",
        400,
    )


def build_k_comparison_chart(k_evaluation):
    figure = go.Figure()
    table = k_evaluation["table"]
    k_labels = table["Configuração"].tolist()
    silhouettes = table["Silhouette Score"].to_numpy(dtype=float)

    bar_colors = [
        "#1c705c" if label == k_evaluation["best_configuration"] else "#8eb8a5"
        for label in k_labels
    ]
    labels_text = [
        f"{val:.4f}".replace(".", ",") if np.isfinite(val) else "Indisponível"
        for val in silhouettes
    ]

    figure.add_trace(go.Bar(
        x=k_labels,
        y=silhouettes,
        name="Silhouette Score",
        marker_color=bar_colors,
        width=0.42,
        text=labels_text,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{x}</b><br>Silhouette Score: %{y:.4f}<extra></extra>",
    ))

    algo_name = table["Algoritmo"].iloc[0] if not table.empty else "Clustering"
    return style_figure(
        figure,
        f"Comparação de configurações · Silhouette Score ({algo_name})",
        "Configuração (raio eps no DBSCAN; K nos demais)",
        "Silhouette Score (adimensional, maior é melhor)",
        400,
    )


def build_algorithms_comparison_chart(algorithms_comparison):
    figure = go.Figure()
    df = algorithms_comparison["table"]
    for index, configuration in enumerate(df["Configuração"].unique()):
        sub = df.loc[df["Configuração"] == configuration]
        vals = sub["Silhouette Score"].to_numpy(dtype=float)
        text_labels = [
            f"{v:.3f}".replace(".", ",") if np.isfinite(v) else "—"
            for v in vals
        ]
        figure.add_trace(go.Bar(
            x=sub["Algoritmo"],
            y=vals,
            name=configuration,
            marker_color=CLUSTER_COLORS[index % len(CLUSTER_COLORS)],
            text=text_labels,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{x}</b><br>" + configuration + "<br>Silhouette Score: %{y:.4f}<extra></extra>",
        ))

    figure.update_layout(barmode="group")
    return style_figure(
        figure,
        "Silhouette Score dos 5 algoritmos · DBSCAN avaliado sem ruído",
        "Algoritmo de clustering",
        "Silhouette Score (adimensional)",
        430,
    )


def build_membership_comparison_scatter(comparison, algorithm):
    """Identical points and axes; only model assignments and matched colors change."""
    figure = go.Figure()
    data = comparison["data"]
    labels = comparison["labels"][algorithm]
    for cluster in comparison["results"][algorithm]["clusters"]:
        cid = cluster["id"]
        subset = data.loc[labels.eq(cid)]
        display = comparison["alignments"][algorithm][cid]
        figure.add_trace(go.Scatter(
            x=subset["pca_1"], y=subset["pca_2"], mode="markers",
            name=f"{display['name']} ({len(subset)})",
            text=subset["time"].astype(str),
            customdata=subset.index.astype(str),
            marker={"color": display["color"], "size": 7, "opacity": 0.8},
            hovertemplate="%{text}<br>Observação: %{customdata}<br>"
                          + cluster["name"] + " · " + display["name"] + "<extra></extra>",
        ))
    style_figure(figure, "", "PC1", "PC2", 340)
    figure.update_layout(margin={"l": 45, "r": 15, "t": 15, "b": 90},
                         legend={"font": {"size": 10}})
    for axis, variable in (("x", "pca_1"), ("y", "pca_2")):
        low, high = float(data[variable].min()), float(data[variable].max())
        padding = max(0.25, (high - low) * 0.06)
        figure.update_layout(**{f"{axis}axis": {"range": [low - padding, high + padding]}})
    return figure


def build_membership_agreement_heatmap(comparison):
    matrix = comparison["agreement"]
    short_names = {"kmeans": "K-Means", "hierarchical": "Ward", "dbscan": "DBSCAN",
                   "gmm": "GMM", "spectral": "Spectral"}
    names = [short_names.get(key, key) for key in matrix.index]
    scores = matrix.to_numpy(dtype=float)
    figure = go.Figure(go.Heatmap(
        x=names, y=names, z=scores, zmin=-1, zmax=1,
        text=[[f"{score:.3f}" if np.isfinite(score) else "—" for score in row] for row in scores],
        texttemplate="%{text}", hovertemplate="%{y} × %{x}<br>ARI: %{text}<extra></extra>",
        colorscale=[[0, "#bc3545"], [0.5, "#f2f6f3"], [1, "#1c705c"]], colorbar={"title": "ARI"},
        hoverongaps=False,
    ))
    style_figure(figure, "Concordância entre os agrupamentos (ARI)", "", "", 420)
    figure.update_layout(margin={"l": 85, "r": 30, "t": 55, "b": 65})
    figure.update_yaxes(autorange="reversed")
    return figure
