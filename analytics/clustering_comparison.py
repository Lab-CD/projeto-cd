"""Compare memberships independently of each model's arbitrary cluster numbers."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score

from config import CLUSTER_COLORS


def compare_cluster_results(results):
    reference = results["kmeans"]["data"]
    if not reference.index.is_unique:
        raise ValueError("A comparação requer identificadores únicos por observação.")
    labels = pd.DataFrame(index=reference.index)
    for algorithm, result in results.items():
        data = result["data"]
        if not data.index.is_unique or set(data.index) != set(reference.index):
            raise ValueError("Os algoritmos precisam analisar as mesmas observações.")
        labels[algorithm] = data["cluster_id"].reindex(reference.index).astype(int)

    reference_ids = sorted(set(labels["kmeans"]) - {-1})
    alignments = {}
    aligned_labels = pd.DataFrame(index=reference.index)
    profile_rows = []
    for algorithm, result in results.items():
        current_ids = sorted(set(labels[algorithm]) - {-1})
        overlap = np.array([
            [int(((labels["kmeans"] == ref) & (labels[algorithm] == cid)).sum()) for cid in current_ids]
            for ref in reference_ids
        ]).reshape(len(reference_ids), len(current_ids))
        matching = {}
        if overlap.size:
            rows, columns = linear_sum_assignment(overlap, maximize=True)
            matching = {current_ids[col]: reference_ids[row] for row, col in zip(rows, columns)
                        if overlap[row, col] > 0}

        alignment = {-1: {"name": "Ruído", "key": "noise", "color": "#6c7a80"}}
        for cid in current_ids:
            ref = matching.get(cid)
            position = reference_ids.index(ref) if ref is not None else None
            alignment[cid] = {
                "name": f"Grupo {chr(65 + position)}" if position is not None else "Sem par",
                "key": f"reference:{ref}" if ref is not None else f"extra:{algorithm}:{cid}",
                "color": CLUSTER_COLORS[position % len(CLUSTER_COLORS)] if position is not None else "#7b4ea3",
            }
        alignments[algorithm] = alignment
        aligned_labels[algorithm] = labels[algorithm].map(lambda cid: alignment[cid]["key"])
        for cluster in result["clusters"]:
            cid = cluster["id"]
            subset = reference.loc[labels[algorithm].eq(cid)]
            ref = matching.get(cid)
            common_count = int((labels.loc[subset.index, "kmeans"] == ref).sum()) if ref is not None else 0
            profile_rows.append({
                "algorithm": algorithm, "cluster": cluster,
                "group": alignment[cid]["name"],
                "overlap_count": common_count,
                "overlap_percentage": 100.0 * common_count / len(subset) if ref is not None else np.nan,
                "members": subset["time"].value_counts().to_dict(),
            })

    algorithms = list(results)
    agreement = pd.DataFrame(np.nan, index=algorithms, columns=algorithms)
    pairs = []
    for algorithm in algorithms:
        assigned = labels[algorithm].loc[labels[algorithm] >= 0]
        if 2 <= assigned.nunique() < len(assigned):
            agreement.loc[algorithm, algorithm] = 1.0
    for left, right in combinations(algorithms, 2):
        common = labels.loc[(labels[left] >= 0) & (labels[right] >= 0), [left, right]]
        score = np.nan
        if all(2 <= common[col].nunique() < len(common) for col in (left, right)):
            score = float(adjusted_rand_score(common[left], common[right]))
        agreement.loc[left, right] = agreement.loc[right, left] = score
        pairs.append({"left": left, "right": right, "ari": score,
                      "count": len(common), "coverage": 100.0 * len(common) / len(reference)})

    valid_pairs = [pair for pair in pairs if np.isfinite(pair["ari"])]
    return {
        "results": results, "data": reference, "labels": labels, "alignments": alignments,
        "agreement": agreement, "pairs": pairs, "profiles": profile_rows,
        "different_assignments": aligned_labels.nunique(axis=1).gt(1),
        "strongest_pair": max(valid_pairs, key=lambda pair: pair["ari"], default=None),
        "weakest_pair": min(valid_pairs, key=lambda pair: pair["ari"], default=None),
    }
