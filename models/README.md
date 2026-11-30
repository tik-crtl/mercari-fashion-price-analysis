`price_model.joblib` (Ridge + split-conformal quantiles) is created by

```bash
python scripts/run_analysis.py --data data/train.tsv.7z --save-model models/price_model.joblib
```

and is used by the *Price range demo* page of the Streamlit app.
