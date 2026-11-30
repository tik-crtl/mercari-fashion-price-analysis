# What Affects the Price of Used Clothes? — Mercari Price Analysis

**CSC 405 Data Science · Fall 2026 · Final Project**

| | |
|---|---|
| **Team** | Taiyo Tanaka (individual project) |
| **Email** | YOUR-EMAIL@uncg.edu |
| **GitHub** | [@tik-crtl](https://github.com/tik-crtl) |
| **Dataset** | [Mercari Price Suggestion Challenge (Kaggle)](https://www.kaggle.com/competitions/mercari-price-suggestion-challenge/data) |
| **Report** | Streamlit app in `app/` → exported PDF in `report/` |

## Project description

Mercari is a US marketplace for second-hand items. This project studies **what makes some used clothes more
expensive than others** and **whether the price can be predicted** from a listing's brand, condition, category,
shipping and description. It uses 50,000 Women's and Men's fashion listings (random sample of 757,599).

**Questions studied**

1. **Price factors** – Which information matters most? Five hypothesis tests with effect sizes (H1–H5), a Ridge
   regression and LightGBM, and SHAP explanations.
2. **Free shipping** – Is the lower price of free-shipping items real, or are cheaper kinds of items simply more
   likely to ship free? → propensity score matching.
3. **Price ranges** – Can we give a range (e.g. \$18–\$32) that contains the real price 90% of the time?
   → split conformal prediction and conformalized quantile regression.
4. **Words and topics** – Are certain words or description topics linked to higher prices? → word comparison
   and NMF topics.
5. **AI-assisted analysis** – each major decision (missing values, outliers, test choice, model choice, free-shipping
   interpretation, price ranges) is reviewed by an LLM through **LangChain + the Gemini (or OpenAI) API** inside the
   Streamlit app; I record whether I accepted, modified or rejected each answer and why.

## Main results

| | Result |
|---|---|
| Best model | Ridge regression, test RMSLE **0.463** (baseline 0.654, −29%), MAE \$11.55 |
| Most important information (SHAP) | category, words in the item name, description words, brand |
| Free shipping | −20.2% price gap overall → **−13.0%** after matching similar items (95% CI −13.9% to −11.9%) |
| 90% price ranges | coverage **90.2%** on the test set, but wide (median width \$35) |
| Hypothesis tests | all five significant (α = 0.05), but every effect size small or negligible |

## Repository structure

```
├── app/
│   ├── streamlit_app.py          # final report (exported to PDF)
│   ├── charts.py                 # interactive Plotly charts
│   ├── report_config.py          # author, course, GitHub link
│   ├── pages/1_Price_range_demo.py  # try the model on a new listing
│   └── pages/2_AI_Assistant.py      # LangChain + LLM API: ask, evaluate, log decisions
├── data/                         # raw Kaggle file goes here (not committed)
├── figures/                      # figures exported from the notebook
├── models/                       # trained demo model (created by the script)
├── notebooks/
│   └── mercari_fashion_price_analysis.ipynb   # full analysis, run on Google Colab
├── report/                       # final PDF report
├── results/                      # result tables read by the Streamlit app
├── scripts/run_analysis.py       # command-line pipeline: raw data → results/
├── src/mercari_price/            # reusable modules (data, stats, models, PSM, conformal, topics, ai_assistant)
└── tests/                        # pytest unit + end-to-end tests (fake data, no download needed)
```

## How to run

```bash
git clone https://github.com/tik-crtl/mercari-fashion-price-analysis.git
cd mercari-fashion-price-analysis
pip install -r requirements.txt

# 1) the report (works right away, reads results/)
streamlit run app/streamlit_app.py

# 2) tests
pytest -q
```

**Re-run the analysis from raw data.** Download `train.tsv.7z` from the
[Kaggle data page](https://www.kaggle.com/competitions/mercari-price-suggestion-challenge/data) into `data/`, then:

```bash
python scripts/run_analysis.py --data data/train.tsv.7z --sample-n 50000 --save-model models/price_model.joblib
```

This rewrites the tables in `results/` and trains the model used by the *Price range demo* page
(about 10–15 minutes on Google Colab; add `--no-cv` to make it faster).
The notebook in `notebooks/` contains the same analysis step by step with all figures; open it in Google Colab and
follow the setup cells at the top.

**AI assistant (LangChain).** Get a free Gemini key at https://aistudio.google.com/apikey, then either paste it in
the sidebar of the *AI Assistant* page or copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and add
it there (this file is git-ignored). Saved interactions go to `results/ai_interactions.json` and appear in Section 5
of the report.

**Export the report to PDF:** open the app → menu **⋮** (top right) → **Print** → *Save as PDF*.

## Methods in short

- **Cleaning:** removed \$0 items; kept Women + Men; missing brand → "Unknown" + `has_brand` flag; placeholder
  descriptions → missing + `has_desc`; rare brands (< 50 listings) → "Other"; target = `log(price + 1)`.
- **Statistics:** Mann–Whitney U, Kruskal–Wallis + Dunn (Holm), Welch's t-test, Spearman, chi-square, each with an
  effect size; robustness check without the top 1% of prices.
- **Models:** category-median baseline, Ridge, LightGBM on TF-IDF + one-hot + numeric features inside one
  scikit-learn `Pipeline` (no leakage in CV); 5-fold CV + 20% test set; SHAP (TreeSHAP).
- **Extra:** propensity score matching (1:1, caliper 0.2 SD), split conformal + CQR, NMF topics.

## Limitations

Listing prices (not sale prices) from 2017–2018; no photos, size, weight or seller data; PSM only balances
observed covariates, so the free-shipping result is an association, not a causal effect.

## AI use

The code for this project was developed with the help of an AI assistant (Claude). I designed the research
questions and analysis plan, ran the analysis, checked the results, and wrote the interpretation.
