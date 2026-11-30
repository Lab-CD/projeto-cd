"""Dataset-scoped model reuse. A new application (or CSV reload) gets a fresh cache."""
from functools import lru_cache

from analytics.clustering import run_clustering
from config import CLUSTER_DBSCAN_EPS, CLUSTER_DBSCAN_MIN_SAMPLES


class ClusteringAnalysis:
    def __init__(self, datasets):
        self.datasets = datasets
        # Instance-owned: no references to obsolete datasets after an application reload.
        self._cached_run = lru_cache(maxsize=64)(self._run)

    def _run(self, scope, algorithm, k, eps, min_samples):
        return run_clustering(self.datasets[scope], algorithm=algorithm, k=k,
                              eps=eps, min_samples=min_samples)

    def run(self, scope, algorithm="kmeans", k=3,
            eps=CLUSTER_DBSCAN_EPS, min_samples=CLUSTER_DBSCAN_MIN_SAMPLES):
        # Irrelevant controls must not cause identical models to be fitted again.
        if algorithm == "dbscan":
            k = 3
        else:
            eps, min_samples = CLUSTER_DBSCAN_EPS, CLUSTER_DBSCAN_MIN_SAMPLES
        return self._cached_run(scope, algorithm, k, eps, min_samples)
