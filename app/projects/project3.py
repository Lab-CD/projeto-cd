import re
from collections import OrderedDict

import numpy as np
import pandas as pd

from analytics.feature_selection import (
    TECHNIQUE_LABELS,
    TECHNIQUE_SHORT_LABELS,
    compare_teams_for_target,
    compute_method_results,
    leakage_exclusions,
    prepare_feature_matrix,
    redundancy_exclusions,
    run_feature_selection,
    run_stability,
)
from analytics.feature_selection.hybrid import hybrid_rank_columns
from analytics.feature_selection_charts import (
    build_hybrid_rank_heatmap,
    build_stability_chart,
    build_teams_target_comparison_chart,
    build_technique_bar_chart,
    build_vif_chart,
)
from analytics.schema import MEASUREMENTS, SCHEMA
from app.formatting import chart_html, fmt, fmt_pvalue, table_html
from config import TEAMS

CACHE_SIZE = 96
CUTS = (3, 5, 10)
STABLE_FREQUENCY = 80.0
FRAGILE_FREQUENCY = 50.0

FAMILIES = (
    ("Estatísticos", "Testes e medidas sobre os próprios dados.", ("pvalue", "vif", "mutual_info")),
    ("Correlação", "Força da associação entre cada variável e o alvo.", ("pearson", "spearman")),
    ("Seleção de modelos", "Regressão que escolhe as variáveis enquanto ajusta.", ("lasso",)),
    ("Machine Learning", "Importância medida por modelos de árvores.", ("random_forest", "permutation")),
    ("Híbrido", "Combina as posições de várias técnicas em um só ranking.", ()),
)

METHOD_VIEWS = {
    "pearson": {
        "family": "Correlação",
        "columns": (("Pearson (r)", "r", "num"), ("p-value", "p-value", "pvalue")),
        "criterion": ("|r| (critério)", "|r|", "num"),
        "measures": "A relação linear entre a variável e o alvo, de −1 a +1.",
        "ranks": "Pelo maior |r|: quanto mais perto de 1, mais forte a relação.",
        "caution": "Só enxerga relações em linha reta e é sensível a outliers.",
    },
    "spearman": {
        "family": "Correlação",
        "columns": (("Spearman (ρ)", "ρ", "num"), ("p-value", "p-value", "pvalue")),
        "criterion": ("|ρ| (critério)", "|ρ|", "num"),
        "measures": "Se as duas crescem (ou uma cai) juntas, mesmo sem ser em linha reta.",
        "ranks": "Pelo maior |ρ|, calculado sobre as posições (postos) das partidas.",
        "caution": "Não capta relações que sobem e depois descem.",
    },
    "pvalue": {
        "family": "Estatístico",
        "columns": (
            ("β padronizado", "β padronizado", "num"),
            ("Estatística |t|", "|t|", "num"),
            ("p-value (critério)", "p-value", "pvalue"),
        ),
        "criterion": ("p-value (critério)", "p-value", "pvalue"),
        "measures": "Se a variável ainda explica o alvo com todas as outras no mesmo modelo de regressão.",
        "ranks": "Pelo menor p-value do teste t; p < 0,05 indica contribuição significativa.",
        "caution": "Variáveis parecidas dividem o efeito e podem perder significância juntas.",
    },
    "vif": {
        "family": "Estatístico",
        "columns": (("R² com demais X", "R² com as demais", "num"), ("VIF (critério)", "VIF", "num")),
        "criterion": ("VIF (critério)", "VIF", "num"),
        "measures": "O quanto cada variável é explicada pelas outras candidatas. Não usa o alvo.",
        "ranks": "Pelo menor VIF: no topo ficam as variáveis mais independentes das demais.",
        "caution": "Não indica relevância para o alvo; por isso não vota no ranking híbrido.",
    },
    "mutual_info": {
        "family": "Estatístico",
        "columns": (("MI (nats) (critério)", "MI (nats)", "num"), ("Participação (%)", "Participação (%)", "num")),
        "criterion": ("MI (nats) (critério)", "MI", "num"),
        "measures": "Quanto conhecer a variável reduz a incerteza sobre o alvo, inclusive em relações não lineares.",
        "ranks": "Pela maior informação mútua, em nats.",
        "caution": "É uma estimativa por vizinhos próximos e oscila um pouco com a amostra.",
    },
    "random_forest": {
        "family": "Machine Learning",
        "columns": (("Importância (%)", "Importância (%)", "num"),),
        "criterion": ("Importância (%)", "importância", "num"),
        "measures": "Quanto cada variável reduz o erro das 200 árvores de decisão do modelo.",
        "ranks": "Pela maior importância; a soma entre as candidatas é 100%.",
        "caution": "É medida no treino e favorece variáveis com muitos valores distintos.",
    },
    "lasso": {
        "family": "Seleção de modelos",
        "columns": (("Coeficiente β (LASSO)", "β padronizado", "num"),),
        "criterion": ("|β| (critério)", "|β|", "num"),
        "measures": "Uma regressão com penalidade L1, que zera os coeficientes das variáveis dispensáveis.",
        "ranks": "Pelo maior |β| padronizado; β = 0 significa variável descartada.",
        "caution": "Entre variáveis muito parecidas, tende a manter só uma.",
    },
    "permutation": {
        "family": "Machine Learning",
        "columns": (("ΔR² médio (critério)", "Queda de R² (p.p.)", "pp"), ("Desvio entre folds", "Desvio (p.p.)", "pp")),
        "criterion": ("ΔR² médio (critério)", "queda de R²", "pp"),
        "measures": "Quanto o R² de um Random Forest cai, em partidas de teste, ao embaralhar a variável.",
        "ranks": "Pela maior queda de R², em pontos percentuais.",
        "caution": "Variáveis parecidas podem se substituir e dividir a importância.",
    },
}

LIMITATIONS = (
    "As estatísticas são da mesma partida do alvo. Para prever jogos futuros, o modelo deve usar médias dos jogos anteriores.",
    "Técnicas lineares (Pearson, p-value, LASSO) não captam interações; as de árvores captam, mas explicam menos o porquê.",
    "Relevância não é causa: uma variável bem ranqueada acompanha o alvo, mas não necessariamente o provoca.",
    "Não há variáveis de contexto, como adversário, mando de quadra ou desfalques, que também influenciam o alvo.",
)


def _cache(project, key, compute):
    cache = project.setdefault("_feature_selection_cache", OrderedDict())
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    value = compute()
    cache[key] = value
    if len(cache) > CACHE_SIZE:
        cache.popitem(last=False)
    return value


def _settings(context):
    return {
        "team_ids": tuple(sorted(context["visible_teams"])),
        "target": context["variable"],
        "exclude": context["leakage_mode"] == "sem_vazamento",
        "hybrid": tuple(context["hybrid_methods"]),
        "top_n": context["top_n"],
    }


def _scope(project, team_ids):
    return project["df"].loc[project["df"]["time_id"].isin(team_ids)]


def _selection(project, team_ids, target, exclude, hybrid):
    methods = _cache(
        project,
        ("methods", team_ids, target, exclude),
        lambda: compute_method_results(_scope(project, team_ids), target, exclude_deterministic=exclude),
    )
    return run_feature_selection(
        _scope(project, team_ids),
        target=target,
        selected_hybrid_methods=hybrid,
        exclude_deterministic=exclude,
        precomputed=methods,
    )


def _stability(project, settings, selection):
    key = ("stability", settings["team_ids"], settings["target"], settings["exclude"],
           tuple(selection["selected_hybrid_methods"]), settings["top_n"])
    return _cache(project, key, lambda: run_stability(selection, top_n=settings["top_n"]))


def _cut_label(position):
    return next((f"Top {cut}" for cut in CUTS if position <= cut), "Demais")


def _name(col):
    return f"{SCHEMA[col]['label']} ({SCHEMA[col]['original']})"


def _variable_names(table):
    return table["Variável"] + " (" + table["Sigla"] + ")"


def _display_values(series, kind):
    if kind == "pvalue":
        return series.map(fmt_pvalue)
    if kind == "pp":
        return series * 100
    return series


def _format_value(value, kind):
    if kind == "pvalue":
        return fmt_pvalue(value)
    return fmt(value * 100 if kind == "pp" else value)


THRESHOLD_NOTE = re.compile(r" \((?=[^)]*[0-9<>≤≥])[^)]*\)$")


def _short_reading(label):
    return THRESHOLD_NOTE.sub("", label) if isinstance(label, str) else label


def _ranking_dataframe(result):
    view = METHOD_VIEWS[result["key"]]
    table = result["table"]
    data = {
        "Corte": table["Rank"].map(_cut_label),
        "Posição": table["Rank"],
        "Variável": _variable_names(table),
    }
    for source, label, kind in view["columns"]:
        data[label] = _display_values(table[source], kind)
    data["Leitura"] = table["Classificação"].map(_short_reading)
    return pd.DataFrame(data)


def _criteria_dataframe(result):
    source, label, kind = METHOD_VIEWS[result["key"]]["criterion"]
    table = result["table"]
    best = "Menor" if result["ascending"] else "Maior"
    operator = "≤" if result["ascending"] else "≥"
    rows = []
    for cut in (1, *CUTS):
        if cut > len(table):
            continue
        row = table.iloc[cut - 1]
        value = _format_value(row[source], kind)
        rows.append({
            "Corte": f"Top {cut}",
            "Variável na posição": f"{row['Variável']} ({row['Sigla']})",
            "Valor": value,
            "Regra para entrar": (
                f"{best} {label} entre as {len(table)} candidatas" if cut == 1 else f"{label} {operator} {value}"
            ),
            "Leitura": _short_reading(row["Classificação"]),
        })
    return pd.DataFrame(rows)


def _bands_dataframe(result):
    return pd.DataFrame(result["bands"], columns=["Faixa", "Interpretação"])


def _top_matrix_dataframe(method_results):
    size = min(CUTS[-1], len(next(iter(method_results.values()))["table"]))
    rows = []
    for position in range(1, size + 1):
        row = {"Corte": _cut_label(position), "Posição": position}
        for key, result in method_results.items():
            row[TECHNIQUE_SHORT_LABELS[key]] = result["table"]["Sigla"].iloc[position - 1]
        rows.append(row)
    return pd.DataFrame(rows)


def _technique_highlight(key, result):
    table = result["table"]
    if key in ("pearson", "spearman"):
        column = "Pearson (r)" if key == "pearson" else "Spearman (ρ)"
        return "Relações fortes", int(table[column].abs().ge(0.5).sum()), "|valor| ≥ 0,5"
    if key == "pvalue":
        return "Significativas", int(table["p-value (critério)"].lt(0.05).sum()), "p < 0,05 no modelo completo"
    if key == "vif":
        return "VIF ≥ 10", int(table["VIF (critério)"].ge(10).sum()), "multicolinearidade severa"
    if key == "mutual_info":
        return "Dependência alta", int(table["Classificação"].str.startswith("Dependência alta").sum()), "≥ 50% do maior valor"
    if key == "random_forest":
        return "R² out-of-bag", fmt(result["r2_oob"]), "estimado fora da amostra"
    if key == "lasso":
        return "Zeradas pela L1", result["zeroed_count"], f"R² na validação cruzada: {fmt(result['r2_cv'])}"
    return "R² fora da amostra", fmt(result["r2_cv"]), "média dos folds de teste"


def _vif_alert(label):
    return _short_reading(label) if isinstance(label, str) else None


def _hybrid_dataframe(hybrid_df):
    data = {
        "Corte": hybrid_df["Rank Híbrido"].map(_cut_label),
        "Posição": hybrid_df["Rank Híbrido"],
        "Variável": _variable_names(hybrid_df),
    }
    for column in hybrid_rank_columns(hybrid_df):
        data[column.removeprefix("Rank ")] = hybrid_df[column]
    data["Posição média"] = hybrid_df["Rank Médio"]
    data["Score (%)"] = hybrid_df["Score Híbrido (%)"]
    if "Alerta de redundância" in hybrid_df:
        data["Alerta VIF"] = hybrid_df["Alerta de redundância"].map(_vif_alert)
    return pd.DataFrame(data)


def _top_lists(table, name_column="Variável"):
    return [
        {"cut": cut, "items": [
            {"sigla": row["Sigla"], "name": row[name_column]} for _, row in table.head(cut).iterrows()
        ]}
        for cut in CUTS
    ]


def _team_comparison_dataframe(comparison):
    return comparison["comparison_table"].rename(columns={
        "Chicago Bulls (Top)": "Chicago Bulls",
        "Score Bulls (%)": "Score CHI (%)",
        "Minnesota Timberwolves (Top)": "Minnesota Timberwolves",
        "Score Wolves (%)": "Score MIN (%)",
    })


def _stability_dataframe(stability):
    table = stability["table"]
    return pd.DataFrame({
        "Variável": _variable_names(table),
        f"No Top {stability['top_n']} (%)": table[stability["freq_col"]],
        "Posição mediana": table["Posição mediana"],
        "Faixa de posições": table["Intervalo de posições (P5–P95)"],
        "Estabilidade": table["Estabilidade"].map(_short_reading),
    })


def _final_selection(hybrid_df, stability, top_n):
    frequency = dict(zip(stability["table"]["codigo"], stability["table"][stability["freq_col"]]))
    rows = []
    for _, row in hybrid_df.head(top_n).iterrows():
        share = float(frequency.get(row["codigo"], np.nan))
        alert = _vif_alert(row.get("Alerta de redundância"))
        keep = share >= FRAGILE_FREQUENCY and alert != "Redundante"
        rows.append({
            "Posição": row["Rank Híbrido"],
            "Variável": f"{row['Variável']} ({row['Sigla']})",
            "Score (%)": row["Score Híbrido (%)"],
            f"No Top {top_n} (%)": share,
            "Alerta VIF": alert,
            "Decisão": "Selecionar" if keep else "Revisar",
            "sigla": row["Sigla"],
        })
    return rows


def _target_info(settings):
    target = settings["target"]
    return {"code": target, "sigla": SCHEMA[target]["original"], "label": SCHEMA[target]["label"],
            "unit": SCHEMA[target]["unit"]}


def project3_context(project, context):
    settings = _settings(context)
    target = settings["target"]
    X, _, candidates = prepare_feature_matrix(
        _scope(project, settings["team_ids"]), target, exclude_deterministic=settings["exclude"]
    )
    leakage = leakage_exclusions(target)
    redundancy = (
        redundancy_exclusions([col for col in MEASUREMENTS if col not in {target, *leakage}])
        if settings["exclude"] else {}
    )
    removed = [
        {"sigla": SCHEMA[col]["original"], "name": _name(col), "reason": reason, "kind": "Vazamento"}
        for col, reason in leakage.items()
    ] + [
        {"sigla": SCHEMA[col]["original"], "name": _name(col), "reason": reason, "kind": "Redundância"}
        for col, reason in redundancy.items()
    ]
    return {
        "target_info": _target_info(settings),
        "candidates": [{"sigla": SCHEMA[col]["original"], "name": _name(col)} for col in candidates],
        "removed": removed,
        "kept_leakage": not settings["exclude"] and bool(leakage),
        "n_samples": len(X),
        "families": [
            {"name": name, "description": description,
             "techniques": [TECHNIQUE_LABELS[key] for key in keys]}
            for name, description, keys in FAMILIES
        ],
    }


def feature_selection_context(project, context):
    settings = _settings(context)
    selection = _selection(project, settings["team_ids"], settings["target"], settings["exclude"], settings["hybrid"])
    technique = context["technique"]
    result = selection["methods"][technique]
    label, value, note = _technique_highlight(technique, result)
    return {
        "target_info": _target_info(settings),
        "fs": selection,
        "technique_result": result,
        "technique_view": METHOD_VIEWS[technique],
        "technique_highlight": {"label": label, "value": value, "note": note},
        "technique_chart": chart_html(build_technique_bar_chart(result, selection["target_label"], top_n=settings["top_n"])),
        "criteria_table": table_html(_criteria_dataframe(result), numeric_columns=("Valor",)),
        "bands_table": table_html(_bands_dataframe(result)),
        "ranking_table": table_html(_ranking_dataframe(result), group_by="Corte", numeric_columns=("p-value",)),
        "top_matrix_table": table_html(_top_matrix_dataframe(selection["methods"]), group_by="Corte"),
        "technique_short_labels": TECHNIQUE_SHORT_LABELS,
    }


def hybrid_ranking_context(project, context):
    settings = _settings(context)
    selection = _selection(project, settings["team_ids"], settings["target"], settings["exclude"], settings["hybrid"])
    hybrid_df = selection["hybrid_table"]
    team_results = {
        team_id: _selection(project, (team_id,), settings["target"], settings["exclude"], settings["hybrid"])
        for team_id in TEAMS
    }
    comparison = compare_teams_for_target(
        project["df"], target=settings["target"], selected_hybrid_methods=settings["hybrid"],
        exclude_deterministic=settings["exclude"], top_n=settings["top_n"], team_results=team_results,
    )
    top = hybrid_df.head(settings["top_n"])
    return {
        "target_info": _target_info(settings),
        "fs": selection,
        "used_hybrid_labels": [TECHNIQUE_SHORT_LABELS[key] for key in selection["selected_hybrid_methods"]],
        "hybrid_table": table_html(_hybrid_dataframe(hybrid_df), group_by="Corte"),
        "hybrid_heatmap_chart": chart_html(
            build_hybrid_rank_heatmap(hybrid_df, selection["target_label"], top_n=CUTS[-1])
        ),
        "hybrid_top_lists": _top_lists(hybrid_df),
        "top_alerts": int(top["Alerta de redundância"].str.startswith("Redundante").sum()),
        "team_comparison": comparison,
        "team_comparison_table": table_html(_team_comparison_dataframe(comparison)),
        "team_comparison_chart": chart_html(
            build_teams_target_comparison_chart(comparison, selection["target_label"], top_n=settings["top_n"])
        ),
    }


def feature_problems_context(project, context):
    settings = _settings(context)
    selection = _selection(project, settings["team_ids"], settings["target"], settings["exclude"], settings["hybrid"])
    stability = _stability(project, settings, selection)
    table = stability["table"]
    frequency = table[stability["freq_col"]]
    diagnostics = selection["diagnostics"]
    top_codes = selection["hybrid_table"].head(settings["top_n"])["codigo"]
    fragile = table.loc[table["codigo"].isin(top_codes) & frequency.lt(FRAGILE_FREQUENCY), "Sigla"].tolist()
    return {
        "target_info": _target_info(settings),
        "fs": selection,
        "diagnostics": diagnostics,
        "problematic_table": table_html(diagnostics["problematic_table"]),
        "checklist_table": table_html(diagnostics["checklist_table"]),
        "vif_chart": chart_html(build_vif_chart(selection["methods"]["vif"])),
        "stability": stability,
        "stability_chart": chart_html(build_stability_chart(stability, selection["target_label"])),
        "stability_table": table_html(_stability_dataframe(stability)),
        "stable_siglas": table.loc[frequency.ge(STABLE_FREQUENCY), "Sigla"].tolist(),
        "fragile_siglas": fragile,
    }


def feature_report_context(project, context):
    settings = _settings(context)
    selection = _selection(project, settings["team_ids"], settings["target"], settings["exclude"], settings["hybrid"])
    stability = _stability(project, settings, selection)
    final_rows = _final_selection(selection["hybrid_table"], stability, settings["top_n"])
    criteria_rows = [
        {
            "Técnica": TECHNIQUE_LABELS[key],
            "Família": METHOD_VIEWS[key]["family"],
            "Critério": METHOD_VIEWS[key]["ranks"],
            "Fórmula": result["formula"],
            "Top 3 neste recorte": ", ".join(result["table"]["Sigla"].head(3)),
        }
        for key, result in selection["methods"].items()
    ]
    return {
        "target_info": _target_info(settings),
        "fs": selection,
        "stability": stability,
        "final_table": table_html(pd.DataFrame(final_rows).drop(columns="sigla")),
        "recommended": [row["sigla"] for row in final_rows if row["Decisão"] == "Selecionar"],
        "to_review": [row["sigla"] for row in final_rows if row["Decisão"] == "Revisar"],
        "criteria_summary_table": table_html(pd.DataFrame(criteria_rows)),
        "used_hybrid_labels": [TECHNIQUE_SHORT_LABELS[key] for key in selection["selected_hybrid_methods"]],
        "limitations": LIMITATIONS,
        "lasso": selection["methods"]["lasso"],
        "permutation": selection["methods"]["permutation"],
        "random_forest": selection["methods"]["random_forest"],
    }
