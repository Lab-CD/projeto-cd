import unittest

import numpy as np

from analytics.clustering import (
    CLUSTERING_ALGORITHMS,
    aggregate_team_profiles,
    analyze_league_questions,
    compare_all_algorithms,
    evaluate_across_k,
    prepare_full_league_dataset,
    run_clustering,
)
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

        for bad_query in ["k=5", "k=1", "algoritmo=invalido", "modo_liga=errado"]:
            with self.subTest(bad_query=bad_query):
                self.assertEqual(self.client.get(f"/clustering?{bad_query}").status_code, 400)


if __name__ == "__main__":
    unittest.main()
