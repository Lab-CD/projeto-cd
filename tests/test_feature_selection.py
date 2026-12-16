import unittest

from analytics.feature_selection import (
    TECHNIQUE_MODULES,
    compare_teams_for_target,
    run_feature_selection,
)
from analytics.feature_selection.common import (
    EXACT_IDENTITIES,
    _closure,
    leakage_exclusions,
    prepare_feature_matrix,
)
from analytics.schema import MEASUREMENTS
from app import create_app
from config import TEAMS


class FeatureSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = create_app({"TESTING": True})
        cls.client = cls.app.test_client()
        cls.project = cls.app.extensions["project"]

    def test_all_independent_modules_return_ranked_tables(self):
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
                self.assertIn("Classificação", res["table"].columns)
                for field in ("criterion_short", "ascending", "bands"):
                    self.assertIn(field, res)

    def test_no_target_is_reconstructible_from_candidates(self):
        identity_vars = {m for identity in EXACT_IDENTITIES for m in identity["members"]}
        for target in MEASUREMENTS:
            with self.subTest(target=target):
                excluded = {target, *leakage_exclusions(target)}
                candidates = [c for c in MEASUREMENTS if c not in excluded]
                closure, _ = _closure(candidates)
                self.assertFalse(excluded & closure, f"vazamento: {excluded & closure}")
                self.assertGreaterEqual(len(candidates), 10)
                if target not in identity_vars:
                    self.assertEqual(excluded, {target})

    def test_ratio_targets_drop_their_components(self):
        self.assertIn("arremessos_quadra_convertidos", leakage_exclusions("aproveitamento_quadra"))
        self.assertIn("lances_livres_convertidos", leakage_exclusions("aproveitamento_lance_livre"))
        self.assertIn("aproveitamento_quadra", leakage_exclusions("arremessos_quadra_convertidos"))
        self.assertIn("aproveitamento_tres", leakage_exclusions("cestas_tres_convertidas"))
        # Remoção mínima: o volume de tentativas é preservado
        self.assertNotIn("arremessos_quadra_tentados", leakage_exclusions("aproveitamento_quadra"))
        self.assertEqual(set(leakage_exclusions("rebotes_ofensivos")), {"rebotes"})
        # PTS: FGM removido e FG_PCT também (senão FG_PCT · FGA recompõe FGM)
        self.assertIn("aproveitamento_quadra", leakage_exclusions("pontos"))

    def test_hybrid_ranking_and_team_comparison_for_target(self):
        res = run_feature_selection(
            self.project["df"],
            target="assistencias",
            selected_hybrid_methods=("pearson", "random_forest", "lasso", "spearman"),
        )
        self.assertGreaterEqual(len(res["hybrid_table"]), 10)
        self.assertIn("Alerta de redundância", res["hybrid_table"].columns)

        only_vif = run_feature_selection(self.project["df"], target="pontos", selected_hybrid_methods=("vif",))
        self.assertNotIn("vif", only_vif["selected_hybrid_methods"])
        self.assertEqual(len(res["diagnostics"]["checklist_table"]), 12)

        comp = compare_teams_for_target(self.project["df"], target="pontos", top_n=5)
        self.assertEqual(len(comp["comparison_table"]), 5)

    def test_project3_steps_render(self):
        steps = {
            "/projeto-3": "Alvo e variáveis independentes",
            "/selecao-variaveis": "Tabela de critérios",
            "/ranking-hibrido": "Posição de cada variável em cada técnica",
            "/problemas-variaveis": "Os 12 riscos verificados",
            "/relatorio-tecnico": "Seleção final para prever",
        }
        for path, heading in steps.items():
            with self.subTest(path=path):
                response = self.client.get(f"{path}?time=1610612741&variavel=assistencias")
                self.assertEqual(response.status_code, 200)
                html = response.get_data(as_text=True)
                self.assertIn(heading, html)
                self.assertIn("metodo=iqr", html)

    def test_technique_page_filters(self):
        routes = [
            "/selecao-variaveis?time=1610612741&variavel=pontos&tecnica=lasso&top_n=3",
            "/selecao-variaveis?time=1610612750&variavel=assistencias&tecnica=random_forest&top_n=10",
            "/selecao-variaveis?time=1610612741&variavel=aproveitamento_quadra&tecnica=permutation",
            "/selecao-variaveis?variavel=pontos&vazamento=exploratorio&tecnica=vif",
        ]
        for route in routes:
            with self.subTest(route=route):
                response = self.client.get(route)
                self.assertEqual(response.status_code, 200)
                html = response.get_data(as_text=True)
                self.assertIn("Ranking completo", html)
                self.assertIn("Top 10 de todas as técnicas", html)

        html = self.client.get("/selecao-variaveis?time=1610612741&tecnica=pvalue").get_data(as_text=True)
        self.assertIn("× 10⁻", html)

        for bad_query in ["tecnica=desconhecida", "top_n=7", "vazamento=invalido", "hibrido=fake", "hibrido=vif"]:
            with self.subTest(bad_query=bad_query):
                self.assertEqual(self.client.get(f"/selecao-variaveis?{bad_query}").status_code, 400)

    def test_hybrid_choice_is_kept_across_steps(self):
        html = self.client.get("/ranking-hibrido?hibrido=mutual_info&hibrido=pearson").get_data(as_text=True)
        self.assertIn("/relatorio-tecnico?", html)
        self.assertIn("hibrido=pearson&amp;hibrido=mutual_info", html)
        self.assertIn('value="mutual_info" checked', html)
        self.assertNotIn('value="lasso" checked', html)

        default_html = self.client.get("/ranking-hibrido").get_data(as_text=True)
        self.assertNotIn("hibrido=", default_html.split('<form')[0])


if __name__ == "__main__":
    unittest.main()
