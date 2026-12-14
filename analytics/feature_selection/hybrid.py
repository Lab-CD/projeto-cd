import numpy as np
import pandas as pd

from analytics.schema import SCHEMA


def build_hybrid_ranking(method_results, selected_methods):
    """Combina os rankings das técnicas selecionadas em um Ranking Híbrido (média dos postos)."""
    valid_selected = [m for m in selected_methods if m in method_results]
    if not valid_selected:
        valid_selected = list(method_results.keys())

    rank_maps = {}
    for method_key in valid_selected:
        table = method_results[method_key]["table"]
        rank_maps[method_key] = {
            row["codigo"]: int(row["Rank"]) for _, row in table.iterrows()
        }

    first_table = method_results[valid_selected[0]]["table"]
    n_features = len(first_table)

    rows = []
    for _, base_row in first_table.iterrows():
        col = base_row["codigo"]
        ranks = [rank_maps[m][col] for m in valid_selected]
        mean_rank = float(np.mean(ranks))
        # Score Borda normalizado em [0, 100]: 100 se Rank=1 em todos os métodos
        if n_features > 1:
            borda_score = float(100.0 * (n_features - mean_rank) / (n_features - 1))
        else:
            borda_score = 100.0

        row = {
            "codigo": col,
            "Variável": SCHEMA[col]["label"],
            "Sigla": SCHEMA[col]["original"],
            "Unidade": SCHEMA[col]["unit"],
        }
        for method_key in valid_selected:
            short_name = method_results[method_key]["name"].split("(")[0].strip()
            row[f"Rank {short_name}"] = rank_maps[method_key][col]
        row["Rank Médio"] = mean_rank
        row["Score Híbrido (%)"] = borda_score
        rows.append(row)

    hybrid_df = pd.DataFrame(rows).sort_values(
        by=["Rank Médio", "Variável"], ascending=[True, True]
    ).reset_index(drop=True)
    hybrid_df.insert(0, "Rank Híbrido", np.arange(1, len(hybrid_df) + 1))
    return hybrid_df
