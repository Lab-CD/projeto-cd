import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from analytics.clustering import (
    CLUSTERING_ALGORITHMS,
    aggregate_team_profiles,
    analyze_league_questions,
    compare_all_algorithms,
    evaluate_across_k,
    prepare_full_league_dataset,
    run_clustering,
)
from analytics.clustering_charts import build_cluster_histogram, build_cluster_radar, build_cluster_timeline
from analytics.clustering_service import ClusteringAnalysis
from app import create_app
from config import CLUSTER_K_VALUES, VARIABLES


class ClusteringTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app({"TESTING": True})
        cls.client = cls.app.test_client()
        cls.project = cls.app.extensions["project"]

    def test_kmeans_part1_runs_for_all_k_and_identifies_six_highlights(self):
        k_eval = evaluate_across_k(self.project["df"], VARIABLES, algorithm="kmeans")
        self.assertIn(k_eval["best_k"], CLUSTER_K_VALUES)
        self.assertTrue(np.isfinite(k_eval["best_silhouette"]))

        for k in CLUSTER_K_VALUES:
            with self.subTest(k=k):
                res = k_eval["by_k"][k]
                self.assertEqual(res["n"], 148)
                self.assertEqual(res["n_clusters_found"], k)
                self.assertEqual(len(res["highlights"]), 6)
                self.assertTrue(np.isfinite(res["inertia"]))
                self.assertTrue(np.isfinite(res["metrics"]["silhouette"]))
                # Clusters are ordered by descending points average
                points_means = [c["means"]["pontos"] for c in res["clusters"]]
                self.assertEqual(points_means, sorted(points_means, reverse=True))

    def test_all_five_algorithms_part2_execute_validly(self):
        comparison = compare_all_algorithms(self.project["df"], VARIABLES)
        self.assertEqual(len(comparison["table"]), len(CLUSTERING_ALGORITHMS) * len(CLUSTER_K_VALUES))
        for algorithm in CLUSTERING_ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                res = run_clustering(self.project["df"], VARIABLES, algorithm=algorithm, k=3)
                self.assertEqual(res["n"], 148)
                self.assertGreaterEqual(len(res["clusters"]), 1)
                self.assertEqual(len(res["highlights"]), 6)

    def test_part3_full_league_30_teams_and_questions(self):
        _, league_df = prepare_full_league_dataset(self.project["original"])
        self.assertEqual(len(league_df), 2238)

        profiles = aggregate_team_profiles(league_df)
        self.assertEqual(len(profiles), 30)
        self.assertEqual(int(profiles["grupo_5"].sum()), 2)

        res = run_clustering(profiles, VARIABLES, algorithm="kmeans", k=3)
        questions = analyze_league_questions(profiles, res)
        self.assertEqual(len(questions["group_team_peers"]), 2)
        self.assertGreater(questions["pts_ast_corr"], 0.3)
        self.assertEqual(len(questions["nearest_pairs"]), 30)
        self.assertFalse(questions["nearest_pairs"]["Equipe"].eq(questions["nearest_pairs"]["Mais semelhante"]).any())

    def test_dbscan_has_no_k_and_never_scores_noise_as_a_cluster(self):
        service = self.project["clustering"]
        for scope in ("ambos", "equipes"):
            with self.subTest(scope=scope):
                first = service.run(scope, algorithm="dbscan", k=2, eps=1.6)
                second = service.run(scope, algorithm="dbscan", k=4, eps=1.6)
                self.assertIs(first, second)
                self.assertIsNone(first["k"])
                clean = first["labels"] >= 0
                self.assertEqual(first["n"], sum(c["count"] for c in first["clusters"]))
                self.assertAlmostEqual(first["coverage"], 100 * float(clean.mean()))
                if first["n_clusters_found"] >= 2:
                    matrix = first["scaled_data"].loc[clean, list(VARIABLES)].to_numpy(dtype=float)
                    self.assertAlmostEqual(first["metrics"]["silhouette"], silhouette_score(matrix, first["labels"][clean]))
                else:
                    self.assertTrue(np.isnan(first["metrics"]["silhouette"]))

        all_noise = service.run("ambos", algorithm="dbscan", eps=0.01)
        self.assertEqual(all_noise["noise_count"], 148)
        self.assertEqual(all_noise["highlights"], [])
        self.assertTrue(np.isnan(all_noise["metrics"]["silhouette"]))
        one_group = service.run("ambos", algorithm="dbscan", eps=10)
        self.assertEqual(one_group["n_clusters_found"], 1)
        self.assertTrue(np.isnan(one_group["metrics"]["silhouette"]))

    def test_noise_metrics_on_a_known_two_group_geometry(self):
        from analytics.clustering import _compute_validation_metrics
        matrix = np.array([[0., 0.], [0., 1.], [8., 8.], [8., 9.], [100., -100.]])
        labels = np.array([0, 0, 1, 1, -1])
        metrics = _compute_validation_metrics(matrix, labels)
        self.assertAlmostEqual(metrics["silhouette"], silhouette_score(matrix[:-1], labels[:-1]))
        self.assertTrue(np.isnan(_compute_validation_metrics(matrix, np.array([0, 0, 0, 0, -1]))["silhouette"]))

    def test_standardization_reproducibility_and_complete_case_policy(self):
        original = self.project["df"]
        snapshot = original.copy(deep=True)
        for algorithm in CLUSTERING_ALGORITHMS:
            with self.subTest(algorithm=algorithm):
                first = self.project["clustering"].run("ambos", algorithm=algorithm)
                repeated = run_clustering(original, algorithm=algorithm)
                np.testing.assert_array_equal(first["labels"], repeated["labels"])
                scaled = first["scaled_data"][list(VARIABLES)].to_numpy(dtype=float)
                np.testing.assert_allclose(scaled.mean(axis=0), 0, atol=1e-12)
                np.testing.assert_allclose(scaled.std(axis=0), 1, atol=1e-12)
        pd.testing.assert_frame_equal(original, snapshot)
        invalid = original.astype({"pontos": "Float64"}).copy()
        invalid.loc[invalid.index[0], "pontos"] = np.nan
        invalid.loc[invalid.index[1], "pontos"] = np.inf
        result = run_clustering(invalid)
        self.assertEqual(result["n"], 146)
        self.assertEqual(result["excluded_count"], 2)
        self.assertNotIn(invalid.index[0], result["data"].index)
        for data in (original.iloc[:3], original.iloc[:0], pd.concat([original.iloc[:1]] * 5)):
            with self.assertRaises(ValueError):
                run_clustering(data, k=4)

    def test_team_aggregation_uses_the_same_complete_games_for_all_means(self):
        games = self.project["df"].copy()
        games.loc[games.index[0], "rebotes"] = pd.NA
        profiles = aggregate_team_profiles(games)
        team_id = games.iloc[0]["time_id"]
        profile = profiles.loc[profiles["time_id"].eq(team_id)].iloc[0]
        eligible = games.loc[games["time_id"].eq(team_id)].dropna(subset=list(VARIABLES))
        self.assertEqual(profile["jogos"], 73)
        self.assertAlmostEqual(profile["pontos"], float(eligible["pontos"].mean()))

    def test_models_are_cached_per_dataset_and_configuration(self):
        project = self.project
        service = ClusteringAnalysis({"ambos": project["df"], "equipes": project["team_profiles"]})
        with patch("analytics.clustering_service.run_clustering", wraps=run_clustering) as fit:
            first = service.run("ambos", k=2)
            self.assertIs(first, service.run("ambos", k=2, eps=3))
            self.assertEqual(fit.call_count, 1)
            other = service.run("equipes", k=2)
            self.assertEqual(fit.call_count, 2)
            self.assertEqual(first["n"], 148)
            self.assertEqual(other["n"], 30)

    def test_charts_preserve_negative_z_and_use_real_calendar_dates(self):
        result = self.project["clustering"].run("equipes")
        figure = build_cluster_radar(result)
        self.assertTrue(any(c["z_means"][v] < 0 for c in result["clusters"] for v in VARIABLES))
        for trace in figure.data:
            self.assertTrue(all(r >= 0 for r in trace.r))
        histogram = build_cluster_histogram(result, "pontos")
        self.assertTrue(all(trace.xbins == histogram.data[0].xbins for trace in histogram.data))
        timeline = build_cluster_timeline(result, "pontos", is_team_profile=True, league_games=self.project["league_df"])
        for trace in timeline.data:
            dates = pd.DatetimeIndex(trace.x)
            self.assertTrue(dates.is_monotonic_increasing)
            self.assertGreater(len(dates), 1)
            self.assertTrue(all(date.day == 1 for date in dates))

    def test_project_navigation_and_all_noise_web_state(self):
        html = self.client.get("/projeto-2").get_data(as_text=True)
        self.assertIn("Projeto 2", html)
        self.assertIn("/clustering?", html)
        self.assertIn("/algoritmos?", html)
        self.assertIn("/liga?", html)
        self.assertIn("Questões sobre todas as equipes", self.client.get("/liga").get_data(as_text=True))
        for path in ("/algoritmos", "/liga?modo_liga=equipes", "/liga?modo_liga=partidas"):
            join = "&" if "?" in path else "?"
            response = self.client.get(f"{path}{join}algoritmo=dbscan&eps=0.01&min_samples=3")
            self.assertEqual(response.status_code, 200)
            html = response.get_data(as_text=True)
            self.assertIn("Nenhum cluster real foi encontrado", html)
            self.assertNotIn("K = None", html)
            self.assertNotIn("K=None", html)

    def test_web_routes_for_part1_part2_and_part3(self):
        routes = [
            "/clustering?k=3&time=ambos&variavel=pontos&variavel_y=assistencias",
            "/clustering?k=2&time=1610612741&variavel=rebotes",
            "/algoritmos?algoritmo=hierarchical&k=3&time=ambos",
            "/algoritmos?algoritmo=dbscan&k=3&time=1610612750",
            "/algoritmos?algoritmo=gmm&k=4&time=ambos",
            "/algoritmos?algoritmo=spectral&k=2&time=ambos",
            "/liga?modo_liga=equipes&algoritmo=kmeans&k=3",
            "/liga?modo_liga=partidas&algoritmo=hierarchical&k=4",
        ]
        for route in routes:
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
                html = response.get_data(as_text=True)
                self.assertIn("Silhouette Score", html)
                self.assertIn("Radar Chart", html)
                if not route.startswith("/clustering"):
                    self.assertIn("Resultados dos 5 algoritmos", html)
                    self.assertIn("Classificações lado a lado nos cinco algoritmos", html)
                    self.assertIn("Comparação dos perfis de desempenho dos cinco algoritmos", html)
                    self.assertIn("Concordância e cobertura entre os cinco resultados", html)
                    self.assertIn('id="panel-outcomes"', html)

        for bad_query in ["k=5", "k=1", "algoritmo=invalido", "modo_liga=errado", "eps=nan", "eps=inf",
                          "eps=0", "eps=-1", "eps=11", "eps=texto", "min_samples=1", "min_samples=101", "min_samples=3.5"]:
            with self.subTest(bad_query=bad_query):
                self.assertEqual(self.client.get(f"/clustering?{bad_query}").status_code, 400)


if __name__ == "__main__":
    unittest.main()
