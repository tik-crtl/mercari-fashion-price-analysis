"""Price ranges with conformal prediction.

Split conformal: interval = point prediction +/- q (log scale), where q is the
calibrated quantile of absolute residuals.
CQR (Romano et al., 2019): lower/upper quantile models, then a calibrated
correction so that coverage reaches 1 - alpha.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample corrected (1 - alpha) quantile of conformity scores."""
    scores = np.asarray(scores)
    n = len(scores)
    level = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(scores, level, method="higher"))


def split_conformal(model, A_tr, y_tr, A_cal, y_cal, A_te, alpha: float = 0.1):
    model.fit(A_tr, y_tr)
    q = conformal_quantile(np.abs(y_cal - model.predict(A_cal)), alpha)
    pt = model.predict(A_te)
    return pt - q, pt + q, pt, q


def cqr(lo_model, hi_model, A_tr, y_tr, A_cal, y_cal, A_te, alpha: float = 0.1):
    lo_model.fit(A_tr, y_tr)
    hi_model.fit(A_tr, y_tr)
    cal_lo, cal_hi = lo_model.predict(A_cal), hi_model.predict(A_cal)
    q = conformal_quantile(np.maximum(cal_lo - y_cal, y_cal - cal_hi), alpha)
    lo, hi = lo_model.predict(A_te) - q, hi_model.predict(A_te) + q
    return np.minimum(lo, hi), np.maximum(lo, hi), q


def interval_report(lo_log, hi_log, y_log, name: str) -> tuple[dict, np.ndarray]:
    """Coverage and width in dollars for log-scale intervals."""
    price = np.expm1(y_log)
    lo, hi = np.maximum(np.expm1(lo_log), 0), np.expm1(hi_log)
    covered = (price >= lo) & (price <= hi)
    return {"method": name, "coverage": float(covered.mean()),
            "median_width_usd": float(np.median(hi - lo)), "mean_width_usd": float(np.mean(hi - lo)),
            "median_ratio_hi_lo": float(np.median(hi / np.maximum(lo, 1)))}, covered


def coverage_by_group(covered: dict[str, np.ndarray], groups: pd.Series) -> pd.DataFrame:
    frame = pd.DataFrame(covered)
    frame["group"] = np.asarray(groups)
    return frame.groupby("group", observed=True).mean()
