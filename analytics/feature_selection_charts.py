import numpy as np
import plotly.graph_objects as go

from analytics.charts import style_figure
from config import TEAMS


def build_technique_bar_chart(method_result, target_label, top_n=5):
    table = method_result["table"].head(top_n).iloc[::-1]
    score_col = method_result["score_col"]
    key = method_result["key"]

    y_labels = [f"#{int(row['Rank'])} {row['Variável']} ({row['Sigla']})" for _, row in table.iterrows()]
    if key == "pvalue":
        x_values = table["-log10(p)"].to_numpy(dtype=float)
        x_title = "-log10(p-value) (maior = mais significativa)"
        text_labels = [
            f"p={val:.2e}" if np.isfinite(val) else "—"
            for val in table["p-value (critério)"]
        ]
    else:
        x_values = table[score_col].to_numpy(dtype=float)
        x_title = method_result["criterion"]
        text_labels = [
            f"{val:.3f}".replace(".", ",") if np.isfinite(val) else "—"
            for val in x_values
        ]

    figure = go.Figure(go.Bar(
        x=x_values,
        y=y_labels,
        orientation="h",
        name=method_result["name"],
        marker_color="#1c705c",
        text=text_labels,
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>" + x_title + ": %{x:.4f}<extra></extra>",
    ))

    return style_figure(
        figure,
        f"Top {len(table)} variáveis para prever {target_label} · {method_result['name']}",
        x_title,
        "Variável independente (Rank)",
        max(360, 140 + 36 * len(table)),
    )


def build_hybrid_score_chart(hybrid_df, target_label, top_n=5):
    sub = hybrid_df.head(top_n).iloc[::-1]
    y_labels = [f"#{int(row['Rank Híbrido'])} {row['Variável']} ({row['Sigla']})" for _, row in sub.iterrows()]
    scores = sub["Score Híbrido (%)"].to_numpy(dtype=float)

    figure = go.Figure(go.Bar(
        x=scores,
        y=y_labels,
        orientation="h",
        name="Score Híbrido (%)",
        marker_color="#24745c",
        text=[f"{s:.1f}%".replace(".", ",") for s in scores],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Score Híbrido: %{x:.2f}%<extra></extra>",
    ))

    figure.update_xaxes(range=[0, 115])
    return style_figure(
        figure,
        f"Ranking Híbrido (Top {len(sub)}) · Alvo: {target_label}",
        "Score Híbrido normalizado (%)",
        "Variável independente",
        max(360, 140 + 36 * len(sub)),
    )


def build_hybrid_rank_heatmap(hybrid_df, selected_methods, method_labels, target_label, top_n=10):
    sub = hybrid_df.head(top_n).iloc[::-1]
    rank_cols = [col for col in sub.columns if col.startswith("Rank ") and col != "Rank Médio"]

    z_matrix = sub[rank_cols].to_numpy(dtype=float)
    y_labels = [f"{row['Variável']} ({row['Sigla']})" for _, row in sub.iterrows()]
    x_labels = [col.replace("Rank ", "") for col in rank_cols]

    figure = go.Figure(go.Heatmap(
        z=z_matrix,
        x=x_labels,
        y=y_labels,
        text=z_matrix.astype(int),
        texttemplate="Pos. %{text}",
        colorscale=[[0, "#1c705c"], [0.5, "#9ac8ad"], [1, "#f2f6f3"]],
        colorbar={"title": {"text": "Posição<br>(1 = Top)"}},
        hovertemplate="%{y}<br>%{x}: %{z:.0f}º lugar<extra></extra>",
    ))

    return style_figure(
        figure,
        f"Consistência entre técnicas (Top {len(sub)} Híbrido) · Alvo: {target_label}",
        "Técnica selecionada",
        "Variável independente",
        max(390, 160 + 34 * len(sub)),
    )


def build_vif_chart(vif_result):
    table = vif_result["table"].sort_values("VIF (critério)", ascending=True)
    y_labels = [f"{row['Variável']} ({row['Sigla']})" for _, row in table.iterrows()]
    vif_vals = table["VIF (critério)"].to_numpy(dtype=float)

    colors = [
        "#bc3545" if val >= 10 else "#d97724" if val >= 5 else "#1c705c"
        for val in vif_vals
    ]

    figure = go.Figure(go.Bar(
        x=vif_vals,
        y=y_labels,
        orientation="h",
        name="VIF",
        marker_color=colors,
        text=[f"{v:.2f}".replace(".", ",") if np.isfinite(v) else "∞" for v in vif_vals],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>VIF: %{x:.2f}<extra></extra>",
    ))

    figure.add_vline(x=5, line_dash="dash", line_color="#d97724", annotation_text="VIF = 5 (atenção)")
    figure.add_vline(x=10, line_dash="dot", line_color="#bc3545", annotation_text="VIF = 10 (severo)")

    return style_figure(
        figure,
        "Diagnóstico de Multicolinearidade · Variance Inflation Factor (VIF)",
        "VIF = 1 / (1 − R²) (adimensional)",
        "Variável independente",
        max(420, 160 + 26 * len(table)),
    )


def build_teams_target_comparison_chart(team_comparison, target_label, top_n=5):
    figure = go.Figure()
    team_outputs = team_comparison["team_outputs"]
    bulls_id, wolves_id = list(TEAMS.keys())

    bulls_df = team_outputs[bulls_id]["hybrid_table"]
    wolves_df = team_outputs[wolves_id]["hybrid_table"]

    top_union = []
    for sigla in bulls_df.head(top_n)["Sigla"].tolist() + wolves_df.head(top_n)["Sigla"].tolist():
        if sigla not in top_union:
            top_union.append(sigla)

    bulls_map = dict(zip(bulls_df["Sigla"], bulls_df["Score Híbrido (%)"]))
    wolves_map = dict(zip(wolves_df["Sigla"], wolves_df["Score Híbrido (%)"]))

    for team_id, score_map in [(bulls_id, bulls_map), (wolves_id, wolves_map)]:
        team = TEAMS[team_id]
        vals = [score_map.get(sigla, 0.0) for sigla in top_union]
        figure.add_trace(go.Bar(
            x=top_union,
            y=vals,
            name=team["name"],
            marker_color=team["color"],
            text=[f"{v:.1f}%".replace(".", ",") for v in vals],
            textposition="outside",
            cliponaxis=False,
            hovertemplate=f"<b>{team['name']}</b><br>%{{x}}: Score Híbrido %{{y:.2f}}%<extra></extra>",
        ))

    figure.update_layout(barmode="group")
    figure.update_yaxes(range=[0, 115])
    return style_figure(
        figure,
        f"Comparação entre times (OBS-2) · Top variáveis para prever {target_label}",
        "Variável independente (Sigla)",
        "Score Híbrido (%)",
        430,
    )
