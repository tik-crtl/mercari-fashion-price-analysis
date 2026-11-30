"""Prediction models for log(price + 1).

RMSE on the log scale equals RMSLE, the Kaggle competition metric.
All text vectorizers live inside the sklearn Pipeline, so they are re-fit
inside every CV fold (no leakage from validation data).
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import make_scorer, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from .data import KW_COLS

CAT_COLS = ["main_cat", "sub_cat", "detail_cat", "brand_group", "item_condition_id", "shipping"]
NUM_COLS = ["has_brand", "has_desc", "desc_len", "word_count"] + KW_COLS
TEXT_COLS = ["name_clean", "desc_clean"]

# max_depth is capped because LightGBM's built-in SHAP (pred_contrib) is unreliable for very deep trees
LGB_PARAMS = dict(n_estimators=800, learning_rate=0.08, num_leaves=127, max_depth=16, min_child_samples=30,
                  colsample_bytree=0.3, subsample=0.8, subsample_freq=1, reg_lambda=1.0,
                  n_jobs=-1, verbose=-1, random_state=42)


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Columns used by the models; condition and shipping are treated as categories."""
    X = df[TEXT_COLS + CAT_COLS + NUM_COLS].copy()
    X["item_condition_id"] = X["item_condition_id"].astype(str)
    X["shipping"] = X["shipping"].astype(str)
    return X


def make_preprocessor(name_features: int = 20_000, desc_features: int = 50_000) -> ColumnTransformer:
    return ColumnTransformer([
        ("name", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=name_features, sublinear_tf=True),
         "name_clean"),
        ("desc", TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=desc_features, sublinear_tf=True,
                                 stop_words="english"), "desc_clean"),
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=5), CAT_COLS),
        ("num", Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())]), NUM_COLS),
    ], sparse_threshold=1.0)


class CategoryMedianRegressor(BaseEstimator, RegressorMixin):
    """Baseline: median log price of the item's detailed category (overall median if unseen)."""

    def __init__(self, col: str = "detail_cat"):
        self.col = col

    def fit(self, X: pd.DataFrame, y):
        self.medians_ = pd.Series(np.asarray(y), index=X.index).groupby(X[self.col]).median()
        self.global_ = float(np.median(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X[self.col].map(self.medians_).astype(float).fillna(self.global_).to_numpy()


def build_models(lgb_params: dict | None = None, include_lgbm: bool = True) -> dict:
    models = {
        "Baseline (category median)": CategoryMedianRegressor(),
        "Ridge": Pipeline([("prep", make_preprocessor()), ("model", Ridge(alpha=3.0))]),
    }
    if include_lgbm:
        import lightgbm as lgb

        models["LightGBM"] = Pipeline([("prep", make_preprocessor()),
                                       ("model", lgb.LGBMRegressor(**(lgb_params or LGB_PARAMS)))])
    return models


def mae_dollars(y_true, y_pred) -> float:
    return float(mean_absolute_error(np.expm1(y_true), np.expm1(y_pred)))


SCORING = {"RMSLE": "neg_root_mean_squared_error",
           "MAE_$": make_scorer(mae_dollars, greater_is_better=False),
           "R2": "r2"}


def cross_validate_models(models: dict, X: pd.DataFrame, y: np.ndarray, n_splits: int = 5,
                          random_state: int = 42) -> pd.DataFrame:
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    rows = []
    for name, m in models.items():
        t0 = time.time()
        res = cross_validate(m, X, y, cv=kf, scoring=SCORING, n_jobs=1)
        rows.append({"model": name, "rmsle": -res["test_RMSLE"].mean(), "rmsle_sd": res["test_RMSLE"].std(),
                     "mae_usd": -res["test_MAE_$"].mean(), "r2_log": res["test_R2"].mean(),
                     "seconds": time.time() - t0})
    return pd.DataFrame(rows)


def fit_and_test(models: dict, X_train, y_train, X_test, y_test) -> tuple[pd.DataFrame, dict, dict]:
    """Fit each model on the full training set and score it on the test set."""
    fitted, preds, rows = {}, {}, []
    for name, m in models.items():
        t0 = time.time()
        fitted[name] = clone(m).fit(X_train, y_train)
        preds[name] = fitted[name].predict(X_test)
        rows.append({"model": name,
                     "rmsle": float(np.sqrt(mean_squared_error(y_test, preds[name]))),
                     "mae_usd": mae_dollars(y_test, preds[name]),
                     "r2_log": float(r2_score(y_test, preds[name])),
                     "seconds": time.time() - t0})
    return pd.DataFrame(rows), fitted, preds
