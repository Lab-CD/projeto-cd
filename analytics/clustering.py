import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from analytics.data import prepare_dataset
from analytics.descriptive import describe_series
from analytics.schema import SCHEMA
from config import (
    CLUSTER_COLORS,
    CLUSTER_DBSCAN_EPS,
    CLUSTER_DBSCAN_EPS_VALUES,
    CLUSTER_DBSCAN_MIN_SAMPLES,
    CLUSTER_K_VALUES,
    CLUSTER_RANDOM_STATE,
    GMM_N_INIT,
    KMEANS_INIT,
    KMEANS_N_INIT,
    TEAMS,
    VARIABLES,
)

CLUSTERING_ALGORITHMS = {
    "kmeans": "K-Means",
    "hierarchical": "Hierarchical Clustering",
    "dbscan": "DBSCAN",
    "gmm": "Gaussian Mixture Model (GMM)",
    "spectral": "Spectral Clustering",
}

HIGHLIGHT_SPECS = (
    (
        "pontos",
        "Cluster com maior pontuação",
        "Partidas nas quais a equipe apresentou maior produção ofensiva.",
        "Partidas que apresentaram médias mais elevadas de pontos e volume ofensivo.",
    ),
    (
        "assistencias",
        "Cluster com maior número de assistências",
        "Partidas caracterizadas por maior distribuição de bola e participação coletiva.",
        "Jogos com forte movimentação de bola e criação coletiva de arremessos.",
    ),
    (
        "rebotes",
        "Cluster com maior número de rebotes",
        "Partidas em que a equipe apresentou maior desempenho nos rebotes.",
        "Domínio de garrafão na recuperação de posses ofensivas e defensivas.",
    ),
    (
        "cestas_tres_convertidas",
        "Cluster com maior número de cestas de três pontos",
        "Partidas com maior produção de arremessos de longa distância.",
        "Jogos de espaçamento de quadra e alto aproveitamento no perímetro.",
    ),
    (
        "faltas_pessoais",
        "Cluster com maior número de faltas",
        "Partidas com maior produção de faltas pessoais e contato físico.",
        "Jogos de maior intensidade física e disputas defensivas.",
    ),
)


def prepare_full_league_dataset(original_dataset):
    all_team_ids = set(original_dataset["Team_ID"].str.strip().unique())
    raw_league, prepared_league, _ = prepare_dataset(original_dataset, all_team_ids)
    return raw_league, prepared_league


def extract_team_code(matchup_series, fallback_name):
    valid_matchups = matchup_series.dropna().astype(str)
    if not valid_matchups.empty:
        first_token = valid_matchups.iloc[0].split()[0].strip()
        if len(first_token) in (2, 3) and first_token.isalpha():
            return first_token.upper()
    return str(fallback_name)[:3].upper()


def aggregate_team_profiles(league_dataframe):
    # Use the same complete games for all seven means, without imputing values.
    numeric = league_dataframe[list(VARIABLES)].apply(pd.to_numeric, errors="coerce").astype(float)
    league_dataframe = league_dataframe.loc[np.isfinite(numeric).all(axis=1)]
    rows = []
    grouped = league_dataframe.groupby("time_id", observed=True)

    for team_id, team_games in grouped:
        team_id_str = str(team_id)
        team_name = str(team_games["time"].dropna().iloc[0]) if not team_games["time"].dropna().empty else team_id_str
        team_code = extract_team_code(team_games["confronto"], team_name)
        games_count = len(team_games)
        wins_count = int(pd.to_numeric(team_games["venceu"], errors="coerce").fillna(0).sum())
        win_pct = (100.0 * wins_count / games_count) if games_count else np.nan

        row = {
            "time_id": team_id_str,
            "time": team_name,
            "sigla": team_code,
            "jogos": games_count,
            "vitorias": wins_count,
            "aproveitamento_vitorias": win_pct,
            "grupo_5": team_id_str in TEAMS,
        }
        for variable in VARIABLES:
            series = pd.to_numeric(team_games[variable], errors="coerce").dropna()
            row[variable] = float(series.mean()) if len(series) else np.nan
        rows.append(row)

    profiles = pd.DataFrame(rows).sort_values("time").reset_index(drop=True)
    return profiles


def _order_cluster_labels(raw_labels, reference_values):
    raw_series = pd.Series(raw_labels)
    positive_labels = sorted(label for label in raw_series.unique() if label >= 0)

    if not positive_labels:
        return np.full(len(raw_labels), -1, dtype=int)

    means_by_label = []
    ref_array = np.asarray(reference_values, dtype=float)
    for label in positive_labels:
        mask = (raw_series == label).to_numpy()
        mean_val = float(np.nanmean(ref_array[mask])) if mask.any() else -np.inf
        means_by_label.append((label, mean_val))

    ordered_old_labels = [
        pair[0]
        for pair in sorted(means_by_label, key=lambda item: (-item[1], item[0]))
    ]
    mapping = {old_label: new_index for new_index, old_label in enumerate(ordered_old_labels)}
    mapping[-1] = -1
    return np.array([mapping.get(int(lbl), -1) for lbl in raw_labels], dtype=int)


def _fit_algorithm(scaled_matrix, algorithm, k, eps, min_samples):
    n_samples = len(scaled_matrix)
    extra_info = {}

    if algorithm == "kmeans":
        model = KMeans(
            n_clusters=k,
            init=KMEANS_INIT,
            n_init=KMEANS_N_INIT,
            random_state=CLUSTER_RANDOM_STATE,
        )
        raw_labels = model.fit_predict(scaled_matrix)
        extra_info = {
            "inertia": float(model.inertia_),
            "n_iter": int(model.n_iter_),
            "parameters": {
                "n_clusters": k,
                "init": KMEANS_INIT,
                "n_init": KMEANS_N_INIT,
                "random_state": CLUSTER_RANDOM_STATE,
                "max_iter": model.max_iter,
                "tol": model.tol,
                "escala": "StandardScaler (Z-score)",
            },
        }
        return raw_labels, extra_info

    if algorithm == "hierarchical":
        model = AgglomerativeClustering(
            n_clusters=k,
            metric="euclidean",
            linkage="ward",
        )
        raw_labels = model.fit_predict(scaled_matrix)
        extra_info = {
            "inertia": np.nan,
            "n_iter": None,
            "parameters": {
                "n_clusters": k,
                "linkage": "ward",
                "metric": "euclidean",
                "escala": "StandardScaler (Z-score)",
            },
        }
        return raw_labels, extra_info

    if algorithm == "gmm":
        model = GaussianMixture(
            n_components=k,
            covariance_type="full",
            n_init=GMM_N_INIT,
            random_state=CLUSTER_RANDOM_STATE,
        )
        raw_labels = model.fit_predict(scaled_matrix)
        probabilities = model.predict_proba(scaled_matrix)
        extra_info = {
            "inertia": np.nan,
            "n_iter": int(model.n_iter_),
            "bic": float(model.bic(scaled_matrix)),
            "aic": float(model.aic(scaled_matrix)),
            "mean_confidence": float(np.max(probabilities, axis=1).mean()),
            "confidence": probabilities.max(axis=1),
            "converged": bool(model.converged_),
            "parameters": {
                "n_components": k,
                "covariance_type": "full",
                "n_init": GMM_N_INIT,
                "random_state": CLUSTER_RANDOM_STATE,
                "reg_covar": model.reg_covar,
                "escala": "StandardScaler (Z-score)",
            },
        }
        return raw_labels, extra_info

    if algorithm == "spectral":
        n_neighbors = min(10, max(2, n_samples - 1))
        model = SpectralClustering(
            n_clusters=k,
            affinity="nearest_neighbors",
            n_neighbors=n_neighbors,
            assign_labels="kmeans",
            n_init=KMEANS_N_INIT,
            random_state=CLUSTER_RANDOM_STATE,
        )
        raw_labels = model.fit_predict(scaled_matrix)
        extra_info = {
            "inertia": np.nan,
            "n_iter": None,
            "parameters": {
                "n_clusters": k,
                "affinity": f"nearest_neighbors (k={n_neighbors})",
                "assign_labels": "kmeans",
                "n_init": KMEANS_N_INIT,
                "random_state": CLUSTER_RANDOM_STATE,
                "escala": "StandardScaler (Z-score)",
            },
        }
        return raw_labels, extra_info

    if algorithm == "dbscan":
        model = DBSCAN(eps=eps, min_samples=min_samples, metric="euclidean")
        raw_labels = model.fit_predict(scaled_matrix)
        extra_info = {
            "inertia": np.nan,
            "n_iter": None,
            "parameters": {
                "eps": eps,
                "min_samples": min_samples,
                "metric": "euclidean",
                "escala": "StandardScaler (Z-score)",
            },
        }
        return raw_labels, extra_info

    raise ValueError(f"Algoritmo de clustering desconhecido: {algorithm}")


def _compute_validation_metrics(scaled_matrix, labels):
    # Noise is not a group: evaluate only observations assigned to real clusters.
    mask = labels >= 0
    scaled_matrix, labels = scaled_matrix[mask], labels[mask]
    unique_labels = set(labels)
    n_samples = len(scaled_matrix)

    metrics = {
        "silhouette": np.nan,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "silhouette_clean": np.nan,
    }

    if 2 <= len(unique_labels) <= n_samples - 1:
        metrics["silhouette"] = float(silhouette_score(scaled_matrix, labels))
        metrics["davies_bouldin"] = float(davies_bouldin_score(scaled_matrix, labels))
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(scaled_matrix, labels))

    metrics["silhouette_clean"] = metrics["silhouette"]

    return metrics


def _cluster_label_name(cluster_id):
    if cluster_id == -1:
        return "Ruído / Atípicos"
    return f"Cluster {cluster_id + 1}"


def _cluster_color(cluster_id):
    if cluster_id == -1:
        return "#6c7a80"
    return CLUSTER_COLORS[cluster_id % len(CLUSTER_COLORS)]


def _build_cluster_summaries(valid_df, scaled_df, labels, variables):
    summaries = []
    total_count = len(valid_df)
    unique_clusters = sorted(set(labels), key=lambda c: (c == -1, c))

    for cluster_id in unique_clusters:
        mask = labels == cluster_id
        cluster_rows = valid_df.loc[mask]
        cluster_scaled = scaled_df.loc[mask]
        count = int(mask.sum())

        means = {}
        medians = {}
        stds = {}
        iqrs = {}
        z_means = {}
        variable_stats = {}

        for variable in variables:
            desc = describe_series(cluster_rows[variable])
            means[variable] = float(desc["mean"])
            medians[variable] = float(desc["median"])
            stds[variable] = float(desc["std"])
            iqrs[variable] = float(desc["iqr"])
            z_means[variable] = float(cluster_scaled[variable].mean())
            variable_stats[variable] = desc

        z_vector = np.array([z_means[var] for var in variables], dtype=float)
        balance_distance = float(np.linalg.norm(z_vector) / np.sqrt(len(variables)))

        top_positive_var = max(variables, key=lambda var: z_means[var])
        top_negative_var = min(variables, key=lambda var: z_means[var])

        summaries.append({
            "id": int(cluster_id),
            "name": _cluster_label_name(int(cluster_id)),
            "color": _cluster_color(int(cluster_id)),
            "count": count,
            "percentage": (100.0 * count / total_count) if total_count else 0.0,
            "means": means,
            "medians": medians,
            "stds": stds,
            "iqrs": iqrs,
            "z_means": z_means,
            "variable_stats": variable_stats,
            "balance_distance": balance_distance,
            "top_positive_var": top_positive_var,
            "top_negative_var": top_negative_var,
            "is_noise": int(cluster_id) == -1,
        })

    return summaries


def _identify_semantic_highlights(cluster_summaries):
    non_noise = [c for c in cluster_summaries if not c["is_noise"]]
    candidates = non_noise

    if not candidates:
        return [], {}

    highlights = []
    badges_by_cluster = {c["id"]: [] for c in cluster_summaries}

    for variable, title, description, example_text in HIGHLIGHT_SPECS:
        best_cluster = max(candidates, key=lambda c: c["means"][variable])
        highlights.append({
            "key": variable,
            "title": title,
            "description": description,
            "example_text": example_text,
            "cluster_id": best_cluster["id"],
            "cluster_name": best_cluster["name"],
            "cluster_color": best_cluster["color"],
            "mean_value": best_cluster["means"][variable],
            "median_value": best_cluster["medians"][variable],
            "z_value": best_cluster["z_means"][variable],
            "unit": SCHEMA[variable]["unit"],
            "variable_label": SCHEMA[variable]["label"],
            "count": best_cluster["count"],
        })
        badges_by_cluster[best_cluster["id"]].append(title.replace("Cluster com ", "").capitalize())

    balanced_cluster = min(candidates, key=lambda c: c["balance_distance"])
    highlights.append({
        "key": "equilibrado",
        "title": "Cluster com características equilibradas",
        "description": (
            "Partidas com comportamento intermediário ou relativamente equilibrado "
            "nas variáveis analisadas (centroide mais próximo da média global)."
        ),
        "example_text": "Partidas com valores intermediários ou distribuição mais equilibrada das métricas.",
        "cluster_id": balanced_cluster["id"],
        "cluster_name": balanced_cluster["name"],
        "cluster_color": balanced_cluster["color"],
        "mean_value": balanced_cluster["balance_distance"],
        "median_value": balanced_cluster["means"]["pontos"],
        "z_value": balanced_cluster["balance_distance"],
        "unit": "desvios padrão (raiz da média dos Z²)",
        "variable_label": "Equilíbrio multivariado",
        "count": balanced_cluster["count"],
    })
    badges_by_cluster[balanced_cluster["id"]].append("Características equilibradas")

    for summary in cluster_summaries:
        cid = summary["id"]
        if summary["is_noise"]:
            summary["profile_title"] = f"{summary['name']} — Observações sem grupo de densidade"
            summary["profile_description"] = (
                "Observações isoladas em regiões de baixa densidade no espaço das sete variáveis."
            )
            continue

        top_var_label = SCHEMA[summary["top_positive_var"]]["label"].lower()
        if cid == balanced_cluster["id"] and summary["balance_distance"] < 0.45:
            summary["profile_title"] = f"{summary['name']} — Perfil próximo da média"
            summary["profile_description"] = (
                f"Perfil médio nas métricas (média de {summary['means']['pontos']:.2f} "
                f"pontos, {summary['means']['rebotes']:.2f} rebotes e {summary['means']['assistencias']:.2f} assistências)."
            )
        elif summary["top_positive_var"] in ("roubos_bola", "tocos") and max(summary["z_means"].values()) >= 0.5:
            summary["profile_title"] = f"{summary['name']} — Destaque em ações defensivas"
            summary["profile_description"] = (
                f"Média de {summary['means']['roubos_bola']:.2f} roubos e {summary['means']['tocos']:.2f} tocos. "
                "Esse volume de ações não mede, por si só, eficiência defensiva."
            )
        elif summary["z_means"]["pontos"] >= 0.35:
            summary["profile_title"] = f"{summary['name']} — Maior pontuação relativa"
            summary["profile_description"] = (
                f"Média de {summary['means']['pontos']:.2f} pontos (Z={summary['z_means']['pontos']:.2f}), "
                f"{summary['means']['assistencias']:.2f} assistências e {summary['means']['cestas_tres_convertidas']:.2f} cestas de três."
            )
        else:
            summary["profile_title"] = f"{summary['name']} — Destaque relativo em {top_var_label}"
            summary["profile_description"] = (
                f"Partidas com destaque relativo em {top_var_label} e média de {summary['means']['pontos']:.2f} pontos/jogo, "
                f"{summary['means']['rebotes']:.2f} rebotes/jogo e {summary['means']['faltas_pessoais']:.2f} faltas/jogo."
            )
        summary["badges"] = badges_by_cluster.get(cid, [])

    return highlights, badges_by_cluster


def run_clustering(dataframe, variables=VARIABLES, algorithm="kmeans", k=3,
                   eps=CLUSTER_DBSCAN_EPS, min_samples=CLUSTER_DBSCAN_MIN_SAMPLES):
    if algorithm not in CLUSTERING_ALGORITHMS:
        raise ValueError(f"Algoritmo inválido: {algorithm}")
    if k not in CLUSTER_K_VALUES:
        raise ValueError(f"Valor de K inválido: {k}")
    if not np.isfinite(eps) or not 0 < eps <= 10:
        raise ValueError("eps deve estar entre 0 (exclusivo) e 10.")
    if not isinstance(min_samples, (int, np.integer)) or not 2 <= min_samples <= 100:
        raise ValueError("min_samples deve ser um inteiro entre 2 e 100.")

    variables = tuple(variables)
    if not variables or "pontos" not in variables or not set(VARIABLES).issubset(variables):
        raise ValueError("O agrupamento requer as sete variáveis do estudo.")
    numeric_cols = dataframe[list(variables)].apply(pd.to_numeric, errors="coerce").astype(float)
    valid_mask = np.isfinite(numeric_cols).all(axis=1)

    valid_df = dataframe.loc[valid_mask].copy()
    valid_numeric = numeric_cols.loc[valid_mask].astype(float)
    required = 2 if algorithm == "dbscan" else k + 1
    if len(valid_df) < required:
        raise ValueError(f"São necessárias ao menos {required} observações completas neste recorte.")
    if len(valid_numeric.drop_duplicates()) < (2 if algorithm == "dbscan" else k):
        raise ValueError("Não há perfis distintos suficientes para esta configuração.")

    scaler = StandardScaler()
    scaled_matrix = scaler.fit_transform(valid_numeric.to_numpy(dtype=float))
    scaled_df = pd.DataFrame(scaled_matrix, index=valid_df.index, columns=variables)

    pca = PCA(n_components=2, random_state=CLUSTER_RANDOM_STATE)
    pca_coords = pca.fit_transform(scaled_matrix)

    with warnings.catch_warnings(record=True) as model_warnings:
        warnings.simplefilter("always", UserWarning)
        warnings.simplefilter("always", ConvergenceWarning)
        raw_labels, extra_info = _fit_algorithm(scaled_matrix, algorithm, k, eps, min_samples)
    ordered_labels = _order_cluster_labels(raw_labels, valid_numeric["pontos"].to_numpy())

    valid_df["cluster_id"] = ordered_labels
    valid_df["cluster_name"] = [_cluster_label_name(int(c)) for c in ordered_labels]
    valid_df["pca_1"] = pca_coords[:, 0]
    valid_df["pca_2"] = pca_coords[:, 1]
    if "confidence" in extra_info:
        valid_df["confianca"] = extra_info["confidence"]

    scaled_df["cluster_id"] = ordered_labels
    scaled_df["cluster_name"] = valid_df["cluster_name"]
    scaled_df["pca_1"] = pca_coords[:, 0]
    scaled_df["pca_2"] = pca_coords[:, 1]

    metrics = _compute_validation_metrics(scaled_matrix, ordered_labels)
    cluster_summaries = _build_cluster_summaries(valid_df, scaled_df, ordered_labels, variables)
    highlights, badges_by_cluster = _identify_semantic_highlights(cluster_summaries)
    if not highlights:
        for summary in cluster_summaries:
            summary["profile_title"] = summary["name"]
            summary["profile_description"] = "Nenhum grupo de densidade foi encontrado nesta configuração."

    positive_clusters = [c for c in cluster_summaries if not c["is_noise"]]
    noise_count = int((ordered_labels == -1).sum())

    return {
        "algorithm": algorithm,
        "algorithm_name": CLUSTERING_ALGORITHMS[algorithm],
        "k": None if algorithm == "dbscan" else int(k),
        "configuration": f"eps = {eps:g}; min_samples = {min_samples}" if algorithm == "dbscan" else f"K = {k}",
        "n": len(valid_df),
        "excluded_count": int((~valid_mask).sum()),
        "coverage": 100.0 * (len(valid_df) - noise_count) / len(valid_df),
        "n_clusters_found": len(positive_clusters),
        "noise_count": noise_count,
        "noise_percentage": (100.0 * noise_count / len(valid_df)) if len(valid_df) else 0.0,
        "data": valid_df,
        "scaled_data": scaled_df,
        "labels": ordered_labels,
        "clusters": cluster_summaries,
        "highlights": highlights,
        "badges_by_cluster": badges_by_cluster,
        "metrics": metrics,
        "inertia": extra_info.get("inertia", np.nan),
        "n_iter": extra_info.get("n_iter"),
        "bic": extra_info.get("bic", np.nan),
        "aic": extra_info.get("aic", np.nan),
        "converged": extra_info.get("converged", True),
        "warnings": list(dict.fromkeys(str(w.message) for w in model_warnings)),
        "parameters": extra_info.get("parameters", {}),
        "pca_variance": [
            float(pca.explained_variance_ratio_[0] * 100),
            float(pca.explained_variance_ratio_[1] * 100),
        ],
        "scaler_mean": dict(zip(variables, scaler.mean_.tolist())),
        "scaler_std": dict(zip(variables, scaler.scale_.tolist())),
    }


def evaluate_across_k(dataframe, variables=VARIABLES, algorithm="kmeans", k_values=CLUSTER_K_VALUES,
                      eps=CLUSTER_DBSCAN_EPS, min_samples=CLUSTER_DBSCAN_MIN_SAMPLES, runner=None):
    """Compare K for partitioning methods; compare radii, independently of K, for DBSCAN."""
    results_by_k = {}
    comparison_rows = []
    configurations = sorted({*CLUSTER_DBSCAN_EPS_VALUES, eps}) if algorithm == "dbscan" else k_values
    for value in configurations:
        params = {"eps": value, "min_samples": min_samples} if algorithm == "dbscan" else {"k": value}
        res = runner(algorithm=algorithm, **params) if runner else run_clustering(
            dataframe, variables=variables, algorithm=algorithm, **params
        )
        results_by_k[value] = res

        cluster_sizes = ", ".join(
            f"{c['name']}: {c['count']}" for c in res["clusters"]
        )
        comparison_rows.append({
            "Configuração": res["configuration"],
            "K configurado": res["k"],
            "Algoritmo": res["algorithm_name"],
            "Clusters formados": res["n_clusters_found"],
            "Ruído (DBSCAN)": res["noise_count"],
            "Cobertura (%)": res["coverage"],
            "Silhouette Score": res["metrics"]["silhouette"],
            "Davies-Bouldin": res["metrics"]["davies_bouldin"],
            "Calinski-Harabasz": res["metrics"]["calinski_harabasz"],
            "Inércia (WCSS)": res["inertia"],
            "BIC (GMM)": res["bic"],
            "AIC (GMM)": res["aic"],
            "Distribuição": cluster_sizes,
        })

    valid_candidates = [
        (k, res["metrics"]["silhouette"])
        for k, res in results_by_k.items()
        if np.isfinite(res["metrics"]["silhouette"]) and res["converged"]
    ]
    if valid_candidates:
        best_k, best_silhouette = max(valid_candidates, key=lambda item: item[1])
    else:
        best_k, best_silhouette = None, np.nan

    return {
        "by_k": results_by_k,
        "table": pd.DataFrame(comparison_rows),
        "best_k": best_k,
        "best_silhouette": best_silhouette,
        "best_configuration": results_by_k[best_k]["configuration"] if best_k is not None else None,
        "algorithm": algorithm,
    }


def compare_all_algorithms(dataframe, variables=VARIABLES, k_values=CLUSTER_K_VALUES,
                           eps=CLUSTER_DBSCAN_EPS, min_samples=CLUSTER_DBSCAN_MIN_SAMPLES, runner=None):
    all_rows = []
    by_algo_and_k = {}
    evaluations = {}

    for algorithm, algo_name in CLUSTERING_ALGORITHMS.items():
        evaluation = evaluate_across_k(dataframe, variables, algorithm, k_values, eps, min_samples, runner)
        evaluations[algorithm] = evaluation
        for value, res in evaluation["by_k"].items():
            by_algo_and_k[(algorithm, value)] = res
            all_rows.append({
                "Algoritmo": algo_name,
                "Código": algorithm,
                "Configuração": res["configuration"],
                "K solicitado": res["k"],
                "Clusters ativos": res["n_clusters_found"],
                "Ruído (jogos/times)": res["noise_count"],
                "Cobertura (%)": res["coverage"],
                "Silhouette Score": res["metrics"]["silhouette"],
                "Davies-Bouldin (↓ melhor)": res["metrics"]["davies_bouldin"],
                "Calinski-Harabasz (↑ melhor)": res["metrics"]["calinski_harabasz"],
                "Inércia / WCSS": res["inertia"],
                "BIC (GMM)": res["bic"],
                "AIC (GMM)": res["aic"],
                "Convergiu": res["converged"],
            })

    summary_df = pd.DataFrame(all_rows)
    # Full-coverage methods are directly comparable on the same population.
    valid_rows = summary_df.loc[
        np.isfinite(summary_df["Silhouette Score"]) & summary_df["Convergiu"]
        & summary_df["Cobertura (%)"].eq(100)
    ]
    if not valid_rows.empty:
        best_idx = valid_rows["Silhouette Score"].idxmax()
        best_config = valid_rows.loc[best_idx].to_dict()
    else:
        best_config = None

    return {
        "results": by_algo_and_k,
        "table": summary_df,
        "best_config": best_config,
        "evaluations": evaluations,
    }


def analyze_league_questions(team_profiles, team_cluster_result):
    clustered_teams = team_cluster_result["data"].copy()
    scaled_teams = team_cluster_result["scaled_data"].copy()
    scaled_teams["time_id"] = clustered_teams["time_id"]
    scaled_teams["time"] = clustered_teams["time"]
    scaled_teams["sigla"] = clustered_teams["sigla"]

    pts_ast_corr = float(clustered_teams["pontos"].corr(clustered_teams["assistencias"]))
    pts_fg3_corr = float(clustered_teams["pontos"].corr(clustered_teams["cestas_tres_convertidas"]))
    pts_reb_corr = float(clustered_teams["pontos"].corr(clustered_teams["rebotes"]))

    group_team_peers = []
    for team_id, team_meta in TEAMS.items():
        row = clustered_teams.loc[clustered_teams["time_id"] == team_id]
        if row.empty:
            continue
        team_row = row.iloc[0]
        cluster_id = int(team_row["cluster_id"])
        same_cluster = clustered_teams.loc[
            (clustered_teams["cluster_id"] == cluster_id) & (clustered_teams["time_id"] != team_id)
        ] if cluster_id >= 0 else clustered_teams.iloc[:0]

        target_vec = scaled_teams.loc[scaled_teams["time_id"] == team_id, list(VARIABLES)].iloc[0].to_numpy(dtype=float)
        distances = []
        for idx, other_row in scaled_teams.iterrows():
            if other_row["time_id"] == team_id:
                continue
            other_vec = other_row[list(VARIABLES)].to_numpy(dtype=float)
            dist = float(np.linalg.norm(target_vec - other_vec))
            distances.append((other_row["time"], other_row["sigla"], dist))
        distances.sort(key=lambda item: item[2])
        nearest_3 = [f"{name} ({sigla}, d = {dist:.2f})" for name, sigla, dist in distances[:3]]

        group_team_peers.append({
            "team_id": team_id,
            "team_name": team_meta["name"],
            "short": team_meta["short"],
            "cluster_id": cluster_id,
            "cluster_name": team_row["cluster_name"],
            "peers": same_cluster["time"].tolist(),
            "peers_count": len(same_cluster),
            "nearest_teams": nearest_3,
            "points": float(team_row["pontos"]),
            "rebounds": float(team_row["rebotes"]),
            "assists": float(team_row["assistencias"]),
            "win_pct": float(team_row["aproveitamento_vitorias"]),
        })

    rebound_specialists = []
    for idx, z_row in scaled_teams.iterrows():
        raw_row = clustered_teams.loc[idx]
        if z_row["rebotes"] > 0.25 and z_row["pontos"] < 0.15:
            rebound_specialists.append({
                "time": raw_row["time"],
                "sigla": raw_row["sigla"],
                "rebotes": float(raw_row["rebotes"]),
                "pontos": float(raw_row["pontos"]),
                "cluster": raw_row["cluster_name"],
            })
    rebound_specialists.sort(key=lambda item: -item["rebotes"])

    high_pts_low_ast = []
    for idx, z_row in scaled_teams.iterrows():
        raw_row = clustered_teams.loc[idx]
        if z_row["pontos"] > 0.35 and z_row["assistencias"] < 0.0:
            high_pts_low_ast.append({
                "time": raw_row["time"],
                "sigla": raw_row["sigla"],
                "pontos": float(raw_row["pontos"]),
                "assistencias": float(raw_row["assistencias"]),
            })

    win_pct_by_cluster = []
    for summary in team_cluster_result["clusters"]:
        cid = summary["id"]
        sub = clustered_teams.loc[clustered_teams["cluster_id"] == cid]
        win_pct_by_cluster.append({
            "cluster_name": summary["name"],
            "profile_title": summary["profile_title"],
            "count": len(sub),
            "mean_win_pct": float(sub["aproveitamento_vitorias"].mean()) if len(sub) else np.nan,
            "mean_pts": float(sub["pontos"].mean()) if len(sub) else np.nan,
            "mean_ast": float(sub["assistencias"].mean()) if len(sub) else np.nan,
            "mean_reb": float(sub["rebotes"].mean()) if len(sub) else np.nan,
            "teams": ", ".join(sub["time"].tolist()),
        })

    return {
        "pts_ast_corr": pts_ast_corr,
        "pts_fg3_corr": pts_fg3_corr,
        "pts_reb_corr": pts_reb_corr,
        "group_team_peers": group_team_peers,
        "rebound_specialists": rebound_specialists,
        "high_pts_low_ast": high_pts_low_ast,
        "win_pct_by_cluster": win_pct_by_cluster,
        "offensive_cluster": max(
            (c for c in team_cluster_result["clusters"] if not c["is_noise"]),
            key=lambda c: c["means"]["pontos"], default=None,
        ),
        "nearest_pairs": _nearest_team_pairs(clustered_teams, scaled_teams),
    }


def _nearest_team_pairs(teams, scaled):
    pairs = []
    for pos, (_, team) in enumerate(teams.iterrows()):
        distances = np.linalg.norm(
            scaled[list(VARIABLES)].to_numpy(dtype=float)
            - scaled.iloc[pos][list(VARIABLES)].to_numpy(dtype=float), axis=1
        )
        distances[pos] = np.inf
        nearest = teams.iloc[int(distances.argmin())]
        pairs.append({"Equipe": team["time"], "Mais semelhante": nearest["time"],
                      "Distância Euclidiana (Z)": float(distances.min()),
                      "Cluster": team["cluster_name"]})
    return pd.DataFrame(pairs)
