import unittest

import numpy as np
import pandas as pd

from analytics.clustering_comparison import compare_cluster_results


def result(labels, index=None):
    data = pd.DataFrame({"time": [f"Equipe {i}" for i in range(len(labels))], "cluster_id": labels}, index=index)
    return {"data": data, "clusters": [{"id": cid} for cid in sorted(set(labels))]}


class ResultComparisonTests(unittest.TestCase):
    def test_cluster_permutations_and_row_order_do_not_create_false_differences(self):
        reference = result([0, 0, 1, 1, 2, 2], index=[10, 20, 30, 40, 50, 60])
        permuted = result([2, 2, 0, 0, 1, 1], index=reference["data"].index)
        permuted["data"] = permuted["data"].iloc[::-1]
        comparison = compare_cluster_results({"kmeans": reference, "gmm": permuted})
        self.assertAlmostEqual(comparison["agreement"].loc["kmeans", "gmm"], 1.0)
        self.assertFalse(comparison["different_assignments"].any())
        self.assertEqual(comparison["alignments"]["gmm"][2]["name"], "Grupo A")
        self.assertEqual(comparison["alignments"]["gmm"][0]["name"], "Grupo B")
        self.assertTrue(all(profile["overlap_percentage"] == 100 for profile in comparison["profiles"]))

    def test_real_membership_changes_lower_agreement(self):
        comparison = compare_cluster_results({
            "kmeans": result([0, 0, 1, 1, 2, 2]), "gmm": result([0, 1, 1, 0, 2, 2]),
        })
        self.assertLess(comparison["agreement"].loc["kmeans", "gmm"], 1)
        self.assertEqual(int(comparison["different_assignments"].sum()), 2)

    def test_noise_is_excluded_from_agreement_but_visible_in_memberships(self):
        reference = result([0, 0, 1, 1, 2, 2])
        comparison = compare_cluster_results({"kmeans": reference, "dbscan": result([0, 0, 1, 1, 2, -1])})
        pair = comparison["pairs"][0]
        self.assertAlmostEqual(pair["ari"], 1)
        self.assertEqual(pair["count"], 5)
        self.assertAlmostEqual(pair["coverage"], 100 * 5 / 6)
        self.assertEqual(comparison["alignments"]["dbscan"][-1]["name"], "Ruído")
        self.assertTrue(comparison["different_assignments"].iloc[-1])
        self.assertEqual(len(comparison["labels"]), 6)

        for labels in ([-1] * 6, [0] * 6, [0, 1, 2, 3, 4, 5]):
            with self.subTest(labels=labels):
                invalid = compare_cluster_results({"kmeans": reference, "dbscan": result(labels)})
                self.assertTrue(np.isnan(invalid["pairs"][0]["ari"]))
                self.assertIsNone(invalid["strongest_pair"])

    def test_extra_clusters_are_not_forced_into_the_same_reference_group(self):
        comparison = compare_cluster_results({
            "kmeans": result([0, 0, 1, 1, 2, 2]), "dbscan": result([0, 1, 2, 3, 4, 5]),
        })
        real = [value for cid, value in comparison["alignments"]["dbscan"].items() if cid >= 0]
        self.assertEqual(sum(value["name"] == "Sem par" for value in real), 3)
        self.assertEqual(len({value["key"] for value in real}), 6)

    def test_mismatched_populations_and_duplicate_indices_are_rejected(self):
        for other in (result([0, 0, 1, 1], index=[10, 20, 30, 40]),
                      result([0, 0, 1, 1], index=[0, 0, 1, 2])):
            with self.assertRaises(ValueError):
                compare_cluster_results({"kmeans": result([0, 0, 1, 1]), "gmm": other})


if __name__ == "__main__":
    unittest.main()
