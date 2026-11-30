"""Hypothesis tests H1-H5 with effect sizes.

With tens of thousands of rows almost every p-value is tiny, so the effect
size is the main evidence. Thresholds for "small / medium / large" follow
common rules of thumb (Cohen 1988; Tomczak & Tomczak 2014).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

R_CUTS = (0.1, 0.3, 0.5)          # rank-biserial r, Spearman rho, Cramer's V
EPS2_CUTS = (0.01, 0.08, 0.26)    # epsilon squared
G_CUTS = (0.2, 0.5, 0.8)          # Hedges' g

HYPOTHESES = {
    "H1": "H0: the price distribution is the same whether the seller or the buyer pays shipping.",
    "H2": "H0: the price distribution is the same for all five condition levels.",
    "H3": "H0: mean log price is the same for items with and without a brand.",
    "H4": "H0: description length and price are not monotonically related (rho = 0).",
    "H5": "H0: who pays shipping is independent of the subcategory.",
}


def size_label(value: float, cuts: tuple[float, float, float]) -> str:
    v = abs(value)
    if v < cuts[0]:
        return "negligible"
    if v < cuts[1]:
        return "small"
    if v < cuts[2]:
        return "medium"
    return "large"


def mann_whitney(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Mann-Whitney U and rank-biserial r (positive = ``a`` tends to be larger)."""
    U, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    r = 2 * U / (len(a) * len(b)) - 1
    return float(U), float(p), float(r)


def kruskal(groups: list[np.ndarray]) -> tuple[float, float, float]:
    """Kruskal-Wallis H and epsilon squared."""
    H, p = stats.kruskal(*groups)
    n, k = sum(len(g) for g in groups), len(groups)
    eps2 = (H - k + 1) / (n - k)
    return float(H), float(p), float(eps2)


def welch(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    """Welch's t-test and Hedges' g (bias-corrected Cohen's d)."""
    t, p = stats.ttest_ind(a, b, equal_var=False)
    n1, n2 = len(a), len(b)
    pooled = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    g = (a.mean() - b.mean()) / pooled * (1 - 3 / (4 * (n1 + n2) - 9))
    return float(t), float(p), float(g)


def cramers_v(table: pd.DataFrame) -> tuple[float, float, int, float]:
    """Chi-square test of independence and Cramer's V."""
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    v = np.sqrt(chi2 / (n * (min(table.shape) - 1)))
    return float(chi2), float(p), int(dof), float(v)


def group_rare_subcats(df: pd.DataFrame, min_count: int = 100) -> pd.Series:
    counts = df["sub_cat"].value_counts()
    return df["sub_cat"].where(df["sub_cat"].isin(counts[counts >= min_count].index), "Other")


def run_hypothesis_tests(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Run H1-H5 and return one row per hypothesis."""
    rows = []

    free = df.loc[df["shipping"] == 1, "price"].to_numpy()
    buyer = df.loc[df["shipping"] == 0, "price"].to_numpy()
    U, p, r = mann_whitney(free, buyer)
    rows.append(["H1", "Shipping (seller vs buyer pays)", "Mann-Whitney U", U, p, "r", r,
                 size_label(r, R_CUTS), f"median ${np.median(free):.0f} (free) vs ${np.median(buyer):.0f}"])

    groups = [g["price"].to_numpy() for _, g in df.groupby("item_condition_id")]
    H, p, eps2 = kruskal(groups)
    meds = df.groupby("item_condition_id")["price"].median()
    rows.append(["H2", "Item condition (1-5)", "Kruskal-Wallis", H, p, "epsilon^2", eps2,
                 size_label(eps2, EPS2_CUTS), "medians: " + ", ".join(f"{c}: ${m:.0f}" for c, m in meds.items())])

    b1 = df.loc[df["has_brand"] == 1, "log_price"].to_numpy()
    b0 = df.loc[df["has_brand"] == 0, "log_price"].to_numpy()
    t, p, g = welch(b1, b0)
    rows.append(["H3", "Brand listed vs not", "Welch t (log price)", t, p, "Hedges g", g,
                 size_label(g, G_CUTS), f"geometric-mean price {np.expm1(b1.mean() - b0.mean()):+.0%} if branded"])

    d = df[df["has_desc"] == 1]
    rho, p = stats.spearmanr(d["desc_len"], d["price"])
    rows.append(["H4", "Description length", "Spearman", rho, p, "rho", rho,
                 size_label(rho, R_CUTS), "items with a real description only"])

    table = pd.crosstab(group_rare_subcats(df), df["shipping"])
    chi2, p, dof, v = cramers_v(table)
    rows.append(["H5", "Shipping x subcategory", f"Chi-square (dof={dof})", chi2, p, "Cramer's V", v,
                 size_label(v, R_CUTS), f"{table.shape[0]} subcategories"])

    out = pd.DataFrame(rows, columns=["H", "comparison", "test", "statistic", "p_value",
                                      "effect", "effect_size", "magnitude", "note"])
    out["significant"] = out["p_value"] < alpha
    out["null_hypothesis"] = out["H"].map(HYPOTHESES)
    return out


def robustness_check(df: pd.DataFrame, quantile: float = 0.99) -> pd.DataFrame:
    """Re-compute the H1-H4 effect sizes without the most expensive items."""
    cut = df["price"].quantile(quantile)
    dt = df[df["price"] <= cut]
    rows = []
    _, p, r = mann_whitney(dt.loc[dt.shipping == 1, "price"].to_numpy(), dt.loc[dt.shipping == 0, "price"].to_numpy())
    rows.append(["H1", "r", r, p])
    _, p, e = kruskal([g["price"].to_numpy() for _, g in dt.groupby("item_condition_id")])
    rows.append(["H2", "epsilon^2", e, p])
    _, p, g = welch(dt.loc[dt.has_brand == 1, "log_price"].to_numpy(), dt.loc[dt.has_brand == 0, "log_price"].to_numpy())
    rows.append(["H3", "Hedges g", g, p])
    rho, p = stats.spearmanr(dt.loc[dt.has_desc == 1, "desc_len"], dt.loc[dt.has_desc == 1, "price"])
    rows.append(["H4", "rho", rho, p])
    out = pd.DataFrame(rows, columns=["H", "effect", "effect_trimmed", "p_trimmed"])
    out["price_cut"] = cut
    return out
