"""Propensity score matching (PSM) for the free-shipping question.

Treatment = seller pays shipping. Each treated item is matched 1:1 (with
replacement) to the buyer-pays item with the closest logit propensity score,
inside a caliper of 0.2 SD. Only observed covariates are balanced, so the
result is an association among similar items, not a proven causal effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import OneHotEncoder

PSM_COVS = ["detail_cat", "brand_group", "item_condition_id", "has_brand"]


def standardized_mean_difference(Xa, Xb) -> np.ndarray:
    """SMD for binary (one-hot) covariates."""
    ma, mb = np.asarray(Xa.mean(axis=0)).ravel(), np.asarray(Xb.mean(axis=0)).ravel()
    va, vb = ma * (1 - ma), mb * (1 - mb)
    return (ma - mb) / np.sqrt((va + vb) / 2 + 1e-12)


def propensity_scores(df: pd.DataFrame, covs=PSM_COVS, treatment: str = "shipping"):
    enc = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)
    X = enc.fit_transform(df[covs].astype(str)).tocsr()
    T = df[treatment].to_numpy()
    model = LogisticRegression(max_iter=2000, C=1.0).fit(X, T)
    ps = np.clip(model.predict_proba(X)[:, 1], 1e-4, 1 - 1e-4)
    return ps, X, T, enc.get_feature_names_out(covs)


def match(logit_ps: np.ndarray, T: np.ndarray, caliper_sd: float = 0.2):
    treated, control = np.where(T == 1)[0], np.where(T == 0)[0]
    caliper = caliper_sd * logit_ps.std()
    nn = NearestNeighbors(n_neighbors=1).fit(logit_ps[control].reshape(-1, 1))
    dist, j = nn.kneighbors(logit_ps[treated].reshape(-1, 1))
    ok = dist.ravel() <= caliper
    return treated[ok], control[j.ravel()[ok]], ok


def psm_att(df: pd.DataFrame, n_boot: int = 1000, caliper_sd: float = 0.2, random_state: int = 42) -> dict:
    """Naive gap vs matched gap (ATT) in log price, with a bootstrap 95% CI."""
    rng = np.random.default_rng(random_state)
    ps, X, T, cov_names = propensity_scores(df)
    logit_ps = np.log(ps / (1 - ps))
    m_t, m_c, ok = match(logit_ps, T, caliper_sd)

    smd_before = standardized_mean_difference(X[T == 1], X[T == 0])
    smd_after = standardized_mean_difference(X[m_t], X[m_c])

    lp = df["log_price"].to_numpy()
    price = df["price"].to_numpy()
    naive = lp[T == 1].mean() - lp[T == 0].mean()
    diff = lp[m_t] - lp[m_c]
    boot = np.array([rng.choice(diff, len(diff), replace=True).mean() for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])

    balance = pd.DataFrame({"covariate": cov_names, "smd_before": smd_before, "smd_after": smd_after})
    summary = {
        "treated_matched": int(ok.sum()), "treated_total": int(len(ok)),
        "unique_controls": int(len(np.unique(m_c))),
        "max_smd_before": float(np.abs(smd_before).max()), "max_smd_after": float(np.abs(smd_after).max()),
        "naive_log_diff": float(naive), "att_log_diff": float(diff.mean()),
        "naive_pct": float(np.expm1(naive)), "att_pct": float(np.expm1(diff.mean())),
        "att_ci_low_pct": float(np.expm1(lo)), "att_ci_high_pct": float(np.expm1(hi)),
        "median_free": float(np.median(price[T == 1])), "median_buyer": float(np.median(price[T == 0])),
        "median_matched_control": float(np.median(price[m_c])),
    }
    return {"summary": summary, "balance": balance, "propensity": ps}
