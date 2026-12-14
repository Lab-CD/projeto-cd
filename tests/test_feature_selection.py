import unittest

from analytics.feature_selection import (
    TECHNIQUE_MODULES,
    compare_teams_for_target,
    run_feature_selection,
)
from analytics.feature_selection.common import prepare_feature_matrix
from app import create_app
from config import TEAMS


class FeatureSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app({"TESTING": True})
        cls.client = cls.app.test_client()
        cls.project = cls.app.extensions["project"]

    def test_all_seven_independent_modules_return_ranked_tables(self):
        bulls_id = next(iter(TEAMS))
        bulls_df = self.project["df"].loc[self.project["df"]["time_id"] == bulls_id]
        X, y, candidates = prepare_feature_matrix(bulls_df, "pontos", exclude_deterministic=True)

        self.assertGreaterEqual(len(candidates), 10)
        self.assertNotIn("arremessos_quadra_convertidos", candidates)

        for key, module in TECHNIQUE_MODULES.items():
            with self.subTest(module=key):
                res = module.evaluate(X, y)
                self.assertEqual(len(res["table"]), len(candidates))
                self.assertEqual(res["table"]["Rank"].tolist(), list(range(1, len(candidates) + 1)))

    def test_hybrid_ranking_and_team_comparison_for_target(self):
        res = run_feature_selection(
            self.project["df"],
            target="assistencias",
            selected_hybrid_methods=("pearson", "random_forest", "lasso", "spearman"),
        )
        self.assertGreaterEqual(len(res["hybrid_table"]), 10)
        self.assertEqual(len(res["diagnostics"]["checklist_table"]), 12)

        comp = compare_teams_for_target(self.project["df"], target="pontos", top_n=5)
        self.assertEqual(len(comp["comparison_table"]), 5)

    def test_feature_selection_web_route_and_filters(self):
        routes = [
            "/selecao-variaveis",
            "/selecao-variaveis?time=1610612741&variavel=pontos&tecnica=lasso&top_n=3",
            "/selecao-variaveis?time=1610612750&variavel=assistencias&tecnica=random_forest&top_n=10",
            "/selecao-variaveis?variavel=pontos&vazamento=exploratorio&hibrido=pearson&hibrido=mutual_info",
        ]
        for route in routes:
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
                html = response.get_data(as_text=True)
                self.assertIn("Ranking Híbrido", html)
                self.assertIn("VIF", html)

        for bad_query in ["tecnica=desconhecida", "top_n=7", "vazamento=invalido", "hibrido=fake"]:
            with self.subTest(bad_query=bad_query):
                self.assertEqual(self.client.get(f"/selecao-variaveis?{bad_query}").status_code, 400)


if __name__ == "__main__":
    unittest.main()
