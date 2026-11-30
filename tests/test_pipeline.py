"""End-to-end smoke test of scripts/run_analysis.py on a small fake data set."""
import json

import joblib
import pandas as pd

from conftest import make_raw


def test_run_analysis_end_to_end(tmp_path):
    import run_analysis

    data = tmp_path / "train.tsv"
    make_raw(4000, seed=3).to_csv(data, sep="\t", index=False)
    out, model = tmp_path / "results", tmp_path / "price_model.joblib"

    run_analysis.main(["--data", str(data), "--out", str(out), "--sample-n", "0", "--min-brand-count", "20",
                       "--cv-rows", "1500", "--fast", "--topics", "4", "--save-model", str(model)])

    expected = ["cleaning_steps.csv", "hypothesis_tests.csv", "robustness.csv", "model_cv.csv", "model_test.csv",
                "shap_groups.csv", "shap_top_features.csv", "psm_summary.json", "conformal.csv", "topics.csv",
                "summary.json"]
    for f in expected:
        assert (out / f).exists(), f

    test_table = pd.read_csv(out / "model_test.csv").set_index("model")
    assert test_table.loc["Ridge", "rmsle"] < test_table.loc["Baseline (category median)", "rmsle"] * 1.05
    assert 0 < json.loads((out / "psm_summary.json").read_text())["max_smd_after"] < 0.5

    bundle = joblib.load(model)
    assert {"model", "brands", "q", "detail_categories"} <= set(bundle)
