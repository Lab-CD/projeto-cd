from pathlib import Path

import plotly
from flask import (
    Blueprint,
    abort,
    current_app,
    redirect,
    render_template,
    request,
    send_file,
    url_for,
)

from analytics.clustering import CLUSTERING_ALGORITHMS
from analytics.feature_selection import (
    DEFAULT_HYBRID_METHODS,
    HYBRID_TECHNIQUES,
    TECHNIQUE_LABELS,
    TOP_N_OPTIONS,
)
from analytics.outliers import METHODS
from analytics.schema import MEASUREMENTS
from app.context import (
    LEAGUE_MODES,
    MEASURES,
    base_context,
)
from app.projects.project1 import (
    comparison_context,
    descriptive_context,
    dictionary_context,
    full_report_context,
    overview_context,
    preparation_context,
    quality_context,
)
from app.projects.project2 import (
    clustering_part1_context, clustering_part2_context, clustering_part3_context, project2_context,
)
from app.projects.project3 import (
    feature_problems_context,
    feature_report_context,
    feature_selection_context,
    hybrid_ranking_context,
    project3_context,
)
from config import CLUSTER_K_VALUES, CLUSTER_DBSCAN_EPS, CLUSTER_DBSCAN_MIN_SAMPLES, TEAMS, VARIABLES

report = Blueprint("report", __name__)

PLOTLY_CACHE_SECONDS = 86400
FILTER_PARAMETERS = (
    "time",
    "variavel",
    "variavel_y",
    "metodo",
    "medida",
    "k",
    "algoritmo",
    "modo_liga",
    "eps",
    "min_samples",
    "tecnica",
    "top_n",
    "vazamento",
    "hibrido",
)
INVALID_SELECTION_MESSAGE = (
    "Seleção inválida. Confira as equipes, variáveis e parâmetros disponíveis."
)


def dictionary_page_context(project, context):
    return dictionary_context(project)


def preparation_page_context(project, context):
    return preparation_context(project)


PAGES = {
    "overview": ("/", "Visão geral", overview_context),
    "dictionary": ("/dicionario", "Dicionário de dados", dictionary_page_context),
    "preparation": ("/preparacao", "Preparação dos dados", preparation_page_context),
    "quality": ("/qualidade", "Qualidade dos dados", quality_context),
    "descriptive": ("/descritiva", "Análise univariada", descriptive_context),
    "comparison": ("/comparacao", "Comparação dos times", comparison_context),
    "full_report": ("/relatorio", "Relatório completo", full_report_context),
    "project2": ("/projeto-2", "Projeto 2", project2_context),
    "clustering_part1": ("/clustering", "Parte 1 · K-Means", clustering_part1_context),
    "clustering_part2": ("/algoritmos", "Parte 2 · 5 Algoritmos", clustering_part2_context),
    "clustering_part3": ("/liga", "Parte 3 · Todos os Times", clustering_part3_context),
    "project3": ("/projeto-3", "Projeto 3", project3_context),
    "feature_selection": ("/selecao-variaveis", "Técnicas de seleção", feature_selection_context),
    "hybrid_ranking": ("/ranking-hibrido", "Ranking híbrido", hybrid_ranking_context),
    "feature_problems": ("/problemas-variaveis", "Problemas e estabilidade", feature_problems_context),
    "feature_report": ("/relatorio-tecnico", "Relatório técnico", feature_report_context),
}


def project_entry(label, code, subtitle, status, groups):
    return {
        "label": label,
        "code": code,
        "subtitle": subtitle,
        "status": status,
        "groups": groups,
        "home": groups[0][1][0],
        "pages": tuple(page for _, group_pages in groups for page in group_pages),
    }


# Register each project's pages here; navigation and step order follow this map.
PROJECTS = {
    "project1": project_entry("Projeto 1", "01", "Análise descritiva", "Análise univariada", (
        ("Conhecer a base", ("overview", "dictionary", "preparation")),
        ("Avaliar a qualidade", ("quality",)),
        ("Analisar", ("descriptive", "comparison")),
        ("Concluir", ("full_report",)),
    )),
    "project2": project_entry("Projeto 2", "02", "Clustering", "Descoberta de padrões", (
        ("Apresentação", ("project2",)),
        ("Clustering", ("clustering_part1", "clustering_part2", "clustering_part3")),
    )),
    "project3": project_entry("Projeto 3", "03", "Seleção de variáveis", "Variáveis preditoras", (
        ("Apresentação", ("project3",)),
        ("Selecionar", ("feature_selection", "hybrid_ranking")),
        ("Avaliar", ("feature_problems", "feature_report")),
    )),
}


def read_selection(page_name=None):
    requested_hybrid = request.args.getlist("hibrido")
    if any(key not in HYBRID_TECHNIQUES for key in requested_hybrid):
        abort(400, description=INVALID_SELECTION_MESSAGE)
    hybrid_methods = tuple(key for key in HYBRID_TECHNIQUES if key in requested_hybrid) or DEFAULT_HYBRID_METHODS

    selection = {
        "team_id": request.args.get("time", "ambos"),
        "variable": request.args.get("variavel", "pontos"),
        "variable_y": request.args.get("variavel_y", "assistencias"),
        "method": request.args.get("metodo", "iqr"),
        "measure": request.args.get("medida", "mean"),
        "k": request.args.get("k", "3"),
        "algorithm": request.args.get("algoritmo", "kmeans"),
        "league_mode": request.args.get("modo_liga", "equipes"),
        "technique": request.args.get("tecnica", "pearson"),
        "top_n": request.args.get("top_n", "5"),
        "leakage_mode": request.args.get("vazamento", "sem_vazamento"),
    }
    allowed_values = {
        "team_id": {"ambos", *TEAMS},
        "variable": set(VARIABLES),
        "variable_y": set(VARIABLES),
        "method": set(METHODS),
        "measure": set(MEASURES),
        "k": {str(val) for val in CLUSTER_K_VALUES},
        "algorithm": set(CLUSTERING_ALGORITHMS),
        "league_mode": set(LEAGUE_MODES),
        "technique": set(TECHNIQUE_LABELS),
        "top_n": {str(val) for val in TOP_N_OPTIONS},
        "leakage_mode": {"sem_vazamento", "exploratorio"},
    }

    if page_name in PROJECTS["project3"]["pages"]:
        allowed_values["variable"] = set(MEASUREMENTS)
    elif selection["variable"] in MEASUREMENTS and selection["variable"] not in VARIABLES:
        selection["variable"] = "pontos"

    for field, chosen_value in selection.items():
        if chosen_value not in allowed_values[field]:
            abort(400, description=INVALID_SELECTION_MESSAGE)

    selection["k"] = int(selection["k"])
    try:
        selection["eps"] = float(request.args.get("eps", CLUSTER_DBSCAN_EPS))
        selection["min_samples"] = int(request.args.get("min_samples", CLUSTER_DBSCAN_MIN_SAMPLES))
    except (ValueError, TypeError):
        abort(400, description="eps deve ser numérico e min_samples deve ser um inteiro.")
    if not 0 < selection["eps"] <= 10 or not 2 <= selection["min_samples"] <= 100:
        abort(400, description="Escolha 0 < eps ≤ 10 e 2 ≤ min_samples ≤ 100.")
    selection["top_n"] = int(selection["top_n"])
    selection["hybrid_methods"] = hybrid_methods
    return selection


def render_report(page_name):
    project = current_app.extensions["project"]
    _, page_title, build_page_context = PAGES[page_name]

    context = base_context(project, **read_selection(page_name))
    if page_name in PROJECTS["project3"]["pages"]:
        context["variables"] = MEASUREMENTS
    if page_name == "clustering_part3":
        context["source"] = project["league_source"]
    try:
        context.update(build_page_context(project, context))
    except ValueError as error:
        abort(400, description=str(error))
    active_project = next(key for key, value in PROJECTS.items() if page_name in value["pages"])
    context.update(page=page_name, page_title=page_title, pages=PAGES,
                   projects=PROJECTS, active_project=active_project)
    return render_template(f"report/{page_name}.html", **context)


def register_page_routes():
    for page_name, (path, _, _) in PAGES.items():
        report.add_url_rule(
            path,
            endpoint=page_name,
            view_func=lambda page_name=page_name: render_report(page_name),
        )


register_page_routes()


def redirect_to_full_report(section_anchor):
    active_filters = {
        parameter: request.args.getlist(parameter)
        for parameter in FILTER_PARAMETERS
        if parameter in request.args
    }
    return redirect(url_for("report.full_report", _anchor=section_anchor, **active_filters))


@report.get("/metodologia")
def methodology():
    return redirect_to_full_report("metodologia")


@report.get("/sintese")
def synthesis():
    return redirect_to_full_report("sintese")


@report.get("/assets/plotly.min.js")
def plotly_asset():
    plotly_script = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
    return send_file(plotly_script, max_age=PLOTLY_CACHE_SECONDS)


@report.app_errorhandler(400)
@report.app_errorhandler(404)
def error_page(error):
    return render_template("error.html", error=error), error.code
