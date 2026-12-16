import numpy as np
import plotly.graph_objects as go

from analytics.charts import style_figure
from analytics.feature_selection.hybrid import hybrid_rank_columns
from config import TEAMS

SUPERSCRIPTS = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def _decimal(value, decimals=2):
    return f"{value:.{decimals}f}".replace(".", ",")


def _pvalue_text(value):
    if not np.isfinite(value):
        return "—"
    if value >= 0.001:
        return f"p = {_decimal(value, 3)}"
    mantissa, exponent = f"{max(value, 1e-300):.2e}".split("e")
    return f"p = {mantissa.replace('.', ',')} × 10{str(int(exponent)).translate(SUPERSCRIPTS)}"


def _banded_bar_figure(values, y_labels, bands, value_text, hover_suffix):
    """Barras horizontais divididas em séries por faixa, para que a legenda explique as cores."""
    figure = go.Figure()
    for band_name, color, predicate in bands:
        mask = [predicate(v) for v in values]
        if not any(mask):
            continue
        figure.add_trace(go.Bar(
            x=[v for v, m in zip(values, mask) if m],
            y=[lab for lab, m in zip(y_labels, mask) if m],
            orientation="h",
            name=band_name,
            marker_color=color,
            text=[value_text(v) for v, m in zip(values, mask) if m],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>" + hover_suffix + "<extra>" + band_name + "</extra>",
        ))
    figure.update_layout(showlegend=True, barmode="overlay")
    figure.update_yaxes(categoryorder="array", categoryarray=list(y_labels))
    return figure


def build_technique_bar_chart(method_result, target_label, top_n=5):
    table = method_result["table"].head(top_n).iloc[::-1]
    score_col = method_result["score_col"]
    key = method_result["key"]

    y_labels = [f"{int(row['Rank'])}º {row['Variável']} ({row['Sigla']})" for _, row in table.iterrows()]
    if key == "pvalue":
        x_values = table["-log10(p)"].to_numpy(dtype=float)
        x_title = "−log₁₀(p-value) (adimensional; maior = mais significativa)"
        text_labels = [_pvalue_text(val) for val in table["p-value (critério)"]]
    else:
        x_values = table[score_col].to_numpy(dtype=float)
        x_title = method_result["criterion"]
        text_labels = [_decimal(val) if np.isfinite(val) else "—" for val in x_values]
    title = (
        f"Top {len(table)} variáveis menos redundantes · {method_result['name']} (não usa o alvo)"
        if key == "vif"
        else f"Top {len(table)} variáveis para prever {target_label} · {method_result['short']}"
    )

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
    figure.update_layout(showlegend=True)

    return style_figure(
        figure,
        title,
        x_title,
        "Variável independente (posição)",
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
        name="Score Híbrido (Borda, %)",
        marker_color="#24745c",
        text=[f"{s:.1f}%".replace(".", ",") for s in scores],
        textposition="outside",
        cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>Score Híbrido: %{x:.2f}%<extra></extra>",
    ))
    figure.update_layout(showlegend=True)

    figure.update_xaxes(range=[0, 115])
    return style_figure(
        figure,
        f"Ranking Híbrido (Top {len(sub)}) · Alvo: {target_label}",
        "Score Híbrido normalizado (%)",
        "Variável independente",
        max(360, 140 + 36 * len(sub)),
    )


def build_hybrid_rank_heatmap(hybrid_df, target_label, top_n=10):
    sub = hybrid_df.head(top_n).iloc[::-1]
    rank_cols = hybrid_rank_columns(sub)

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
        f"Posição de cada variável por técnica (Top {len(sub)} híbrido) · Alvo: {target_label}",
        "Técnica",
        "Variável independente",
        max(390, 160 + 34 * len(sub)),
    )


def build_vif_chart(vif_result):
    table = vif_result["table"].sort_values("VIF (critério)", ascending=True)
    y_labels = [f"{row['Variável']} ({row['Sigla']})" for _, row in table.iterrows()]
    vif_vals = [float(v) if np.isfinite(v) else 1e6 for v in table["VIF (critério)"]]

    figure = _banded_bar_figure(
        vif_vals,
        y_labels,
        [
            ("Baixa (VIF < 5)", "#1c705c", lambda v: v < 5),
            ("Moderada (5 ≤ VIF < 10)", "#d97724", lambda v: 5 <= v < 10),
            ("Severa (VIF ≥ 10)", "#bc3545", lambda v: v >= 10),
        ],
        lambda v: f"{v:.2f}".replace(".", ",") if v < 1e6 else "∞",
        "VIF: %{x:.2f}",
    )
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


def build_stability_chart(stability, target_label):
    table = stability["table"].head(12).iloc[::-1]
    freq_col = stability["freq_col"]
    freqs = table[freq_col].to_numpy(dtype=float).tolist()
    y_labels = [f"{row['Variável']} ({row['Sigla']})" for _, row in table.iterrows()]

    figure = _banded_bar_figure(
        freqs,
        y_labels,
        [
            ("Estável (≥ 80%)", "#1c705c", lambda f: f >= 80),
            ("Moderada (50–80%)", "#d97724", lambda f: 50 <= f < 80),
            ("Instável (< 50%)", "#bc3545", lambda f: f < 50),
        ],
        lambda f: f"{f:.1f}%".replace(".", ","),
        "No Top " + str(stability["top_n"]) + " em %{x:.1f}% das reamostras",
    )
    figure.add_vline(x=80, line_dash="dash", line_color="#1c705c")
    figure.add_vline(x=50, line_dash="dot", line_color="#bc3545")
    figure.update_xaxes(range=[0, 115])
    return style_figure(
        figure,
        f"Estabilidade bootstrap ({stability['n_boot']} reamostras) · Top {stability['top_n']} híbrido · Alvo: {target_label}",
        f"Frequência no Top {stability['top_n']} híbrido (% das reamostras)",
        "Variável independente",
        max(400, 160 + 30 * len(table)),
    )
