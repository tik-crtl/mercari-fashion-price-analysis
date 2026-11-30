import numpy as np
import pandas as pd

from mercari_price import conformal, stats_tests
from mercari_price.modeling import CategoryMedianRegressor


def test_rank_biserial_sign():
    a, b = np.arange(10, 20), np.arange(0, 10)
    _, _, r = stats_tests.mann_whitney(a, b)
    assert r == 1.0                              # every a is larger than every b


def test_cramers_v_bounds():
    table = pd.DataFrame([[50, 0], [0, 50]])
    *_, v = stats_tests.cramers_v(table)
    assert 0.9 < v <= 1.0


def test_size_label():
    assert stats_tests.size_label(-0.175, stats_tests.R_CUTS) == "small"
    assert stats_tests.size_label(0.05, stats_tests.R_CUTS) == "negligible"


def test_hypothesis_table(prepared):
    df, _, _ = prepared
    out = stats_tests.run_hypothesis_tests(df)
    assert out["H"].tolist() == ["H1", "H2", "H3", "H4", "H5"]
    assert out["p_value"].between(0, 1).all()
    assert out["null_hypothesis"].str.startswith("H0").all()


def test_conformal_quantile_gives_coverage():
    rng = np.random.default_rng(1)
    cal, test = rng.normal(size=2000), rng.normal(size=20000)
    q = conformal.conformal_quantile(np.abs(cal), alpha=0.1)
    assert 0.88 < (np.abs(test) <= q).mean() < 0.92


def test_category_median_baseline_falls_back_to_global():
    X = pd.DataFrame({"detail_cat": ["a", "a", "b"]})
    m = CategoryMedianRegressor().fit(X, np.array([1.0, 3.0, 10.0]))
    pred = m.predict(pd.DataFrame({"detail_cat": ["a", "unseen"]}))
    assert pred.tolist() == [2.0, 3.0]
