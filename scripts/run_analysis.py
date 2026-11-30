"""Run the full analysis from the command line and save the result tables.

Example (Colab or local):
    python scripts/run_analysis.py --data data/train.tsv.7z --sample-n 50000 --save-model models/price_model.joblib

Outputs (in --out, default results/):
    cleaning_steps.csv, hypothesis_tests.csv, robustness.csv, model_cv.csv, model_test.csv,
    shap_groups.csv, shap_top_features.csv, psm_summary.json, psm_balance.csv,
    conformal.csv, conformal_by_price.csv, topics.csv, distinctive_words.csv, summary.json
The Streamlit report reads these files.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mercari_price import causal, conformal, explain, modeling, stats_tests, topics  # noqa: E402
from mercari_price.data import load_mercari, prepare_dataset  # noqa: E402


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", required=True, help="path to train.tsv or train.tsv.7z from Kaggle")
    p.add_argument("--out", default=str(ROOT / "results"), help="folder for result tables")
    p.add_argument("--sample-n", type=int, default=50_000, help="rows to sample after filtering (0 = all)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-brand-count", type=int, default=50)
    p.add_argument("--alpha", type=float, default=0.10, help="conformal miscoverage (0.10 -> 90%% ranges)")
    p.add_argument("--topics", type=int, default=10)
    p.add_argument("--cv-rows", type=int, default=30_000, help="training rows used for 5-fold CV")
    p.add_argument("--no-cv", action="store_true", help="skip cross-validation (fastest)")
    p.add_argument("--no-lgbm", action="store_true", help="skip LightGBM, SHAP and CQR")
    p.add_argument("--fast", action="store_true", help="fewer trees / bootstrap draws (for testing)")
    p.add_argument("--save-model", default=None, help="save Ridge + conformal model for the Streamlit demo")
    return p.parse_args(argv)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main(argv=None) -> dict:
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lgb_params = {**modeling.LGB_PARAMS, "random_state": args.seed}
    if args.fast:
        lgb_params.update(n_estimators=60, num_leaves=31)

    # ---------------- data ----------------
    log("loading data")
    raw = load_mercari(args.data)
    df, brands, clog = prepare_dataset(raw, sample_n=args.sample_n or None,
                                       min_brand_count=args.min_brand_count, random_state=args.seed)
    clog.to_frame().to_csv(out / "cleaning_steps.csv", index=False)
    log(f"analysis data: {len(df):,} rows, {len(brands)} common brands")

    # ---------------- statistics ----------------
    log("hypothesis tests")
    stats_tests.run_hypothesis_tests(df).to_csv(out / "hypothesis_tests.csv", index=False)
    stats_tests.robustness_check(df).to_csv(out / "robustness.csv", index=False)

    # ---------------- models ----------------
    X, y = modeling.feature_frame(df), df["log_price"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.seed)
    models = modeling.build_models(lgb_params, include_lgbm=not args.no_lgbm)

    if not args.no_cv:
        log("5-fold cross-validation")
        rng = np.random.default_rng(args.seed)
        idx = rng.choice(len(X_train), min(args.cv_rows, len(X_train)), replace=False)
        modeling.cross_validate_models(models, X_train.iloc[idx], y_train[idx],
                                       random_state=args.seed).to_csv(out / "model_cv.csv", index=False)

    log("fit + test set evaluation")
    test_table, fitted, _ = modeling.fit_and_test(models, X_train, y_train, X_test, y_test)
    test_table.to_csv(out / "model_test.csv", index=False)

    if not args.no_lgbm:
        log("SHAP")
        X_shap = X_test.sample(min(3000, len(X_test)), random_state=args.seed)
        sv, Xs, names = explain.shap_values(fitted["LightGBM"], X_shap)
        explain.group_importance(sv, names).rename("mean_abs_shap").rename_axis("group").reset_index() \
            .to_csv(out / "shap_groups.csv", index=False)
        explain.top_feature_effects(sv, Xs, names).to_csv(out / "shap_top_features.csv", index=False)

    # ---------------- free shipping (PSM) ----------------
    log("propensity score matching")
    psm = causal.psm_att(df, n_boot=100 if args.fast else 1000, random_state=args.seed)
    (out / "psm_summary.json").write_text(json.dumps(psm["summary"], indent=2))
    psm["balance"].to_csv(out / "psm_balance.csv", index=False)

    # ---------------- price ranges (conformal) ----------------
    log("conformal prediction")
    X_tr2, X_cal, y_tr2, y_cal = train_test_split(X_train, y_train, test_size=0.2, random_state=args.seed)
    prep = modeling.make_preprocessor().fit(X_tr2)
    A_tr, A_cal, A_te = (prep.transform(d).tocsr() for d in (X_tr2, X_cal, X_test))

    if args.no_lgbm:
        point_model = Ridge(alpha=3.0)
    else:
        import lightgbm as lgb
        point_model = lgb.LGBMRegressor(**lgb_params)
    lo, hi, _, q = conformal.split_conformal(point_model, A_tr, y_tr2, A_cal, y_cal, A_te, args.alpha)
    rows, covered = [], {}
    r, covered["Split conformal"] = conformal.interval_report(lo, hi, y_test, "Split conformal")
    rows.append({**r, "log_q": q})
    if not args.no_lgbm:
        qp = {**lgb_params, "n_estimators": max(lgb_params["n_estimators"] // 2, 30), "objective": "quantile"}
        lo_c, hi_c, q_c = conformal.cqr(lgb.LGBMRegressor(**{**qp, "alpha": args.alpha / 2}),
                                        lgb.LGBMRegressor(**{**qp, "alpha": 1 - args.alpha / 2}),
                                        A_tr, y_tr2, A_cal, y_cal, A_te, args.alpha)
        r, covered["CQR"] = conformal.interval_report(lo_c, hi_c, y_test, "CQR")
        rows.append({**r, "log_q": q_c})
    pd.DataFrame(rows).to_csv(out / "conformal.csv", index=False)
    price_bin = pd.qcut(np.expm1(y_test), 5, duplicates="drop").astype(str)
    conformal.coverage_by_group(covered, price_bin).to_csv(out / "conformal_by_price.csv")

    # ---------------- topics ----------------
    log("NMF topics")
    _, topic_price, topic_test = topics.fit_topics(df, n_topics=args.topics, random_state=args.seed)
    topic_price.to_csv(out / "topics.csv", index=False)
    topics.distinctive_words(df).to_csv(out / "distinctive_words.csv", index=False)

    summary = {"rows": int(len(df)), "median_price": float(df["price"].median()),
               "mean_price": float(df["price"].mean()), "sample_n": args.sample_n, "seed": args.seed,
               "topic_test": topic_test}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---------------- demo model ----------------
    if args.save_model:
        log("training demo model (Ridge + split conformal)")
        import joblib
        ridge = modeling.build_models(include_lgbm=False)["Ridge"].fit(X_tr2, y_tr2)
        for name in ("name", "desc"):  # pruned-term sets are only for inspection; drop them to keep the file small
            vec = ridge.named_steps["prep"].named_transformers_[name]
            if hasattr(vec, "stop_words_"):
                del vec.stop_words_
        resid = np.abs(y_cal - ridge.predict(X_cal))
        bundle = {"model": ridge, "brands": brands,
                  "q": {level: conformal.conformal_quantile(resid, 1 - level) for level in (0.5, 0.8, 0.9)},
                  "detail_categories": sorted(df["detail_cat"].unique()),
                  "trained_rows": int(len(X_tr2)), "seed": args.seed}
        Path(args.save_model).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, args.save_model, compress=3)

    log(f"done -> {out}")
    return summary


if __name__ == "__main__":
    main()
