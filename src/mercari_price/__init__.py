"""Mercari used-fashion price analysis.

Modules
-------
data        load the Kaggle file, clean it, build features
stats_tests hypothesis tests H1-H5 with effect sizes
modeling    baseline / Ridge / LightGBM pipelines and evaluation
explain     SHAP feature-group importance for LightGBM
causal      propensity score matching for the free-shipping question
conformal   split conformal and conformalized quantile regression (CQR)
topics      NMF topics in item descriptions
"""

__version__ = "1.0.0"
