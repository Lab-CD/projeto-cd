import numpy as np
import pandas as pd

from analytics.feature_selection.common import feature_meta
from analytics.feature_selection.hybrid import build_hybrid_ranking

STABILITY_THRESHOLDS = (
    (80.0, "Estável (≥ 80% das reamostras)"),
    (50.0, "Moderadamente estável (50–80%)"),
    (0.0, "Instável (< 50%)"),
)


def _classify_frequency(freq):
    for threshold, label in STABILITY_THRESHOLDS:
        if freq >= threshold:
            return label
    return STABILITY_THRESHOLDS[-1][1]


def bootstrap_stability(X, y, modules, selected_methods, top_n=5, n_boot=30, random_state=42):
    """Mede a instabilidade da seleção: frequência com que cada variável entra no Top N híbrido
    quando o ranking é recalculado em reamostras bootstrap dos jogos.
    """
    rng = np.random.default_rng(random_state)
    n_samples = len(y)
    columns = list(X.columns)
    top_counts = dict.fromkeys(columns, 0)
    rank_history = {col: [] for col in columns}

    valid_boot = 0
    for b in range(n_boot):
        idx = rng.integers(0, n_samples, size=n_samples)
        Xb = X.iloc[idx].reset_index(drop=True)
        yb = y.iloc[idx].reset_index(drop=True)
        # Preditores constantes são tratados pelos módulos (ficam no fim do ranking);
        # só um alvo constante torna a reamostra inútil.
        if yb.std(ddof=1) == 0:
            continue
        results = {}
        for key in selected_methods:
            module = modules[key]
            kwargs = {"random_state": random_state + b} if key in {"random_forest", "lasso", "mutual_info", "permutation"} else {}
            if key == "random_forest":
                kwargs["n_estimators"] = 50
            if key == "lasso":
                kwargs.update(max_folds=3, n_alphas=30)
            if key == "permutation":
                kwargs.update(n_repeats=2, n_estimators=40)
            results[key] = module.evaluate(Xb, yb, **kwargs)
        hybrid = build_hybrid_ranking(results, selected_methods)
        valid_boot += 1
        for position, col in enumerate(hybrid["codigo"], start=1):
            rank_history[col].append(position)
            if position <= top_n:
                top_counts[col] += 1

    rows = []
    for col in columns:
        ranks = np.array(rank_history[col], dtype=float)
        freq = 100.0 * top_counts[col] / valid_boot if valid_boot else np.nan
        rows.append({
            **feature_meta(col),
            f"Frequência no Top {top_n} (%)": freq,
            "Posição mediana": float(np.median(ranks)) if len(ranks) else np.nan,
            "Intervalo de posições (P5–P95)": (
                f"{int(np.percentile(ranks, 5))}º–{int(np.percentile(ranks, 95))}º" if len(ranks) else "—"
            ),
            "Estabilidade": _classify_frequency(freq) if valid_boot else "—",
        })

    freq_col = f"Frequência no Top {top_n} (%)"
    table = pd.DataFrame(rows).sort_values(
        by=[freq_col, "Posição mediana", "Variável"], ascending=[False, True, True]
    ).reset_index(drop=True)
    return {
        "table": table,
        "freq_col": freq_col,
        "n_boot": valid_boot,
        "top_n": top_n,
        "methods": list(selected_methods),
    }
