"""SHAP explanations for the LightGBM pipeline (LightGBM's built-in TreeSHAP)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import sparse


def feature_group(f: str) -> str:
    if f.startswith("name__"):
        return "Item name (words)"
    if f.startswith("desc__"):
        return "Description (words)"
    if f.startswith("cat__brand_group") or f.startswith("num__has_brand"):
        return "Brand"
    if f.startswith("cat__item_condition_id"):
        return "Condition"
    if f.startswith("cat__shipping"):
        return "Shipping"
    if f.startswith("cat__"):
        return "Category"
    if f.startswith("num__kw_"):
        return "Keyword flags"
    return "Description length / count"


def pretty(f: str) -> str:
    for a, b in [("cat__brand_group_", "brand = "), ("cat__item_condition_id_", "condition = "),
                 ("cat__shipping_", "shipping = "), ("cat__detail_cat_", "detail = "),
                 ("cat__sub_cat_", "sub = "), ("cat__main_cat_", "main = "),
                 ("name__", "name: "), ("desc__", "desc: "), ("num__", "")]:
        f = f.replace(a, b)
    return f


def shap_values(pipe, X_sample: pd.DataFrame):
    """Return (shap matrix, transformed X, feature names) for a fitted prep+LightGBM pipeline."""
    prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
    names = np.array(prep.get_feature_names_out())
    Xs = sparse.csr_matrix(prep.transform(X_sample))
    contrib = model.predict(Xs, pred_contrib=True)
    contrib = contrib.tocsr() if sparse.issparse(contrib) else sparse.csr_matrix(contrib)
    err = np.abs(np.asarray(contrib.sum(axis=1)).ravel() - model.predict(Xs)).max()
    if err > 1e-6:
        raise RuntimeError(f"SHAP values do not add up to the prediction (max error {err:.1e})")
    return contrib[:, :-1], Xs, names   # last column is the bias term


def group_importance(shap_vals, names: np.ndarray) -> pd.Series:
    """Mean |sum of SHAP values inside each feature group|."""
    groups = pd.Categorical([feature_group(f) for f in names])
    G = sparse.csr_matrix((np.ones(len(names)), (np.arange(len(names)), groups.codes)))
    gs = np.asarray((shap_vals @ G).todense())
    return pd.Series(np.abs(gs).mean(axis=0), index=groups.categories).sort_values(ascending=False)


def top_feature_effects(shap_vals, Xs, names: np.ndarray, k: int = 20, min_n: int = 10) -> pd.DataFrame:
    """Average % price effect when each of the top-k features is present vs absent."""
    mean_abs = np.asarray(abs(shap_vals).mean(axis=0)).ravel()
    rows = []
    for j in np.argsort(mean_abs)[::-1][:k]:
        col = Xs[:, j].toarray().ravel()
        sv = shap_vals[:, j].toarray().ravel()
        on = col != 0
        if on.sum() >= min_n and (~on).sum() >= min_n:
            rows.append({"feature": pretty(names[j]), "share": on.mean(), "mean_abs_shap": mean_abs[j],
                         "effect_present": np.expm1(sv[on].mean()), "effect_absent": np.expm1(sv[~on].mean())})
    return pd.DataFrame(rows)
