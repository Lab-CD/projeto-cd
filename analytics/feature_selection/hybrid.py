import numpy as np
import pandas as pd

from analytics.feature_selection.common import feature_meta

# O VIF mede redundância entre as próprias X e não usa o alvo Y: ordenar por VIF não diz
# quais variáveis explicam o alvo. Por isso ele não vota no ranking; atua como filtro de alerta.
NON_RELEVANCE_METHODS = {"vif"}
VIF_SEVERE = 10.0
VIF_MODERATE = 5.0


def hybrid_eligible(method_keys):
    return [key for key in method_keys if key not in NON_RELEVANCE_METHODS]


def _vif_alert(vif_value):
    if not np.isfinite(vif_value):
        return "Indefinido"
    if vif_value >= VIF_SEVERE:
        return "Redundante (VIF ≥ 10)"
    if vif_value >= VIF_MODERATE:
        return "Atenção (5 ≤ VIF < 10)"
    return "OK (VIF < 5)"


def build_hybrid_ranking(method_results, selected_methods):
    """Combina os rankings das técnicas de relevância selecionadas (média dos postos / Borda).

    O VIF, quando disponível, entra apenas como coluna de alerta de multicolinearidade.
    """
    relevance_methods = hybrid_eligible(method_results)
    valid_selected = [m for m in selected_methods if m in relevance_methods]
    if not valid_selected:
        valid_selected = relevance_methods

    rank_maps = {
        method_key: dict(zip(
            method_results[method_key]["table"]["codigo"],
            method_results[method_key]["table"]["Rank"].astype(int),
        ))
        for method_key in valid_selected
    }
    vif_map = {}
    if "vif" in method_results:
        vif_table = method_results["vif"]["table"]
        vif_map = dict(zip(vif_table["codigo"], vif_table["VIF (critério)"]))

    first_table = method_results[valid_selected[0]]["table"]
    n_features = len(first_table)

    rows = []
    for col in first_table["codigo"]:
        ranks = [rank_maps[m][col] for m in valid_selected]
        mean_rank = float(np.mean(ranks))
        # Score Borda normalizado em [0, 100]: 100 se Rank=1 em todos os métodos
        if n_features > 1:
            borda_score = float(100.0 * (n_features - mean_rank) / (n_features - 1))
        else:
            borda_score = 100.0

        row = feature_meta(col)
        for method_key in valid_selected:
            short_name = method_results[method_key]["name"].split("(")[0].strip()
            row[f"Rank {short_name}"] = rank_maps[method_key][col]
        row["Rank Médio"] = mean_rank
        row["Score Híbrido (%)"] = borda_score
        if vif_map:
            vif_value = float(vif_map.get(col, np.nan))
            row["VIF"] = vif_value
            row["Alerta de redundância"] = _vif_alert(vif_value)
        rows.append(row)

    hybrid_df = pd.DataFrame(rows).sort_values(
        by=["Rank Médio", "Variável"], ascending=[True, True]
    ).reset_index(drop=True)
    hybrid_df.insert(0, "Rank Híbrido", np.arange(1, len(hybrid_df) + 1))
    return hybrid_df


def hybrid_rank_columns(hybrid_df):
    """Colunas com os postos de cada técnica (exclui Rank Híbrido e Rank Médio)."""
    return [
        col for col in hybrid_df.columns
        if col.startswith("Rank ") and col not in {"Rank Médio", "Rank Híbrido"}
    ]
