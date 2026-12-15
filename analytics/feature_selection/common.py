import numpy as np
import pandas as pd

from analytics.schema import MEASUREMENTS, SCHEMA

# Identidades aritméticas exatas do box score (a menos do arredondamento dos percentuais
# em 3 casas). Em cada identidade, qualquer membro pode ser reconstruído a partir dos demais.
EXACT_IDENTITIES = (
    {
        "members": ("pontos", "arremessos_quadra_convertidos", "cestas_tres_convertidas", "lances_livres_convertidos"),
        "formula": "PTS = 2·FGM + FG3M + FTM",
        "additive_total": "pontos",
    },
    {
        "members": ("arremessos_quadra_convertidos", "arremessos_quadra_tentados", "aproveitamento_quadra"),
        "formula": "FGM = FG_PCT · FGA",
    },
    {
        "members": ("cestas_tres_convertidas", "cestas_tres_tentadas", "aproveitamento_tres"),
        "formula": "FG3M = FG3_PCT · FG3A",
    },
    {
        "members": ("lances_livres_convertidos", "lances_livres_tentados", "aproveitamento_lance_livre"),
        "formula": "FTM = FT_PCT · FTA",
    },
    {
        "members": ("rebotes", "rebotes_ofensivos", "rebotes_defensivos"),
        "formula": "REB = OREB + DREB",
        "additive_total": "rebotes",
    },
)

AGGREGATE_TOTALS = {"pontos", "rebotes"}


def _removal_priority(col):
    """Ordem de remoção quando é preciso quebrar uma reconstrução indireta.

    Totais agregados (PTS, REB) saem primeiro, depois percentuais (razões derivadas),
    depois convertidos; tentativas (volume de jogo) são preservadas por último.
    """
    if col in AGGREGATE_TOTALS:
        group = 0
    elif SCHEMA[col]["kind"] == "proporção":
        group = 1
    elif "convertid" in col:
        group = 2
    else:
        group = 3
    return group, col


def _closure(known):
    """Todas as variáveis reconstruíveis exatamente a partir de `known` pelas identidades."""
    closure = set(known)
    derivations = {}
    changed = True
    while changed:
        changed = False
        for identity in EXACT_IDENTITIES:
            missing = [m for m in identity["members"] if m not in closure]
            if len(missing) == 1:
                closure.add(missing[0])
                derivations[missing[0]] = identity
                changed = True
    return closure, derivations


def leakage_exclusions(target):
    """Variáveis removidas por vazamento determinístico, com o motivo de cada remoção.

    Regra (2 passos):
    1. Se o alvo é um total aditivo (PTS, REB), remove todas as parcelas da soma: cada parcela
       sozinha já é uma fatia exata do alvo (vazamento direto parcial).
    2. Enquanto alguma variável removida (inclusive o alvo) ainda puder ser reconstruída exatamente
       a partir das candidatas restantes (ex.: FGM = FG_PCT · FGA), remove o membro de maior
       prioridade da identidade usada na reconstrução — o mínimo necessário, preservando volume.
    """
    reasons = {}
    for identity in EXACT_IDENTITIES:
        if identity.get("additive_total") == target:
            for member in identity["members"]:
                if member != target and member not in reasons:
                    reasons[member] = f"Parcela direta do alvo na soma {identity['formula']}."

    removed = {target, *reasons}
    while True:
        candidates = [col for col in MEASUREMENTS if col not in removed]
        closure, derivations = _closure(candidates)
        # Quebra primeiro a reconstrução mais "na raiz" (ordem em que a variável foi derivada).
        leaked = [col for col in derivations if col in removed]
        if not leaked:
            break
        leaked_col = leaked[0]
        identity = derivations[leaked_col]
        removable = [m for m in identity["members"] if m in candidates]
        if not removable:
            break
        drop = min(removable, key=_removal_priority)
        reasons[drop] = (
            f"Reconstrução indireta: com ela, {SCHEMA[leaked_col]['original']} seria recuperada "
            f"exatamente por {identity['formula']}."
        )
        removed.add(drop)
    return reasons


def deterministic_exclusions_for_target(target):
    """Retorna o alvo e as variáveis com identidade aritmética exata com ele (direta ou indireta)."""
    return {target, *leakage_exclusions(target)}


def redundancy_exclusions(candidates):
    """Redundância exata entre candidatas (sem envolver o alvo): quando um total aditivo e todas
    as suas parcelas estão presentes (ex.: REB, OREB e DREB), o total é combinação linear exata
    das parcelas — colinearidade perfeita (VIF → ∞, OLS singular). Remove-se o total; as parcelas
    permanecem, então nenhuma informação é perdida."""
    reasons = {}
    candidate_set = set(candidates)
    for identity in EXACT_IDENTITIES:
        total = identity.get("additive_total")
        if total and set(identity["members"]) <= candidate_set:
            reasons[total] = (
                f"Combinação linear exata das parcelas ({identity['formula']}), que permanecem como candidatas."
            )
    return reasons


def feature_unit(col):
    """Unidade exibida nas tabelas de seleção: percentuais da base estão na escala [0, 1]."""
    if SCHEMA[col]["kind"] == "proporção":
        return "proporção (0–1)"
    return SCHEMA[col]["unit"]


def feature_meta(col):
    return {
        "codigo": col,
        "Variável": SCHEMA[col]["label"],
        "Sigla": SCHEMA[col]["original"],
        "Unidade": feature_unit(col),
    }


def prepare_feature_matrix(dataframe, target, exclude_deterministic=True):
    """Prepara matriz X de variáveis independentes e vetor y do alvo para um recorte."""
    if target not in SCHEMA:
        raise ValueError(f"Variável alvo inválida: {target}")

    excluded = deterministic_exclusions_for_target(target) if exclude_deterministic else {target}
    candidate_features = [col for col in MEASUREMENTS if col not in excluded]
    if exclude_deterministic:
        redundant = redundancy_exclusions(candidate_features)
        candidate_features = [col for col in candidate_features if col not in redundant]

    cols = [*candidate_features, target]
    numeric_df = dataframe[cols].apply(pd.to_numeric, errors="coerce")
    valid_df = numeric_df.dropna().astype(float)

    X = valid_df[candidate_features]
    y = valid_df[target]
    return X, y, candidate_features


def rank_rows_dataframe(rows, sort_col, ascending=False):
    """Ordena linhas e atribui o Rank (1..N) de forma determinística."""
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df = df.sort_values(
        by=[sort_col, "Variável"],
        ascending=[ascending, True],
        na_position="last",
    ).reset_index(drop=True)
    df.insert(0, "Rank", np.arange(1, len(df) + 1))
    return df


def format_score(value, scientific=False):
    if value is None or not np.isfinite(value):
        return "—"
    if scientific:
        mantissa, exponent = f"{value:.2e}".split("e")
        return f"{mantissa.replace('.', ',')} × 10^{int(exponent)}"
    return f"{value:.4f}".replace(".", ",")


CUT_POSITIONS = (1, 3, 5, 10)


def build_criteria_table(result):
    """Tabela de critérios: valor que a técnica exige para uma variável ocupar Top 1, Top 3, Top 5, Top 10."""
    table = result["table"]
    score_col = result["score_col"]
    ascending = result["ascending"]
    scientific = result.get("scientific", False)
    operator = "≤" if ascending else "≥"
    class_col = "Classificação" if "Classificação" in table.columns else None

    rows = []
    for position in CUT_POSITIONS:
        if position > len(table):
            continue
        row = table.iloc[position - 1]
        value = float(row[score_col])
        label = "Top 1 (líder)" if position == 1 else f"Top {position} (limite de entrada)"
        rows.append({
            "Posição": label,
            "Variável na posição": f"{row['Variável']} ({row['Sigla']})",
            "Valor do critério": format_score(value, scientific),
            "Regra para entrar": (
                f"{result['criterion_short']} {operator} {format_score(value, scientific)}"
                if position > 1
                else f"Melhor {result['criterion_short']} entre as {len(table)} candidatas"
            ),
            "Faixa de interpretação": row[class_col] if class_col else "—",
        })
    return pd.DataFrame(rows)


def build_bands_table(result):
    return pd.DataFrame(result["bands"], columns=["Faixa do critério", "Interpretação"])
