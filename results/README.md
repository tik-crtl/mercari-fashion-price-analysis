# Results

Tables in this folder come from the Google Colab run of
`notebooks/mercari_fashion_price_analysis.ipynb` (`SAMPLE_N = 50_000`, seed 42).
The Streamlit report (`app/streamlit_app.py`) reads them.

To regenerate them from the raw Kaggle file:

```bash
python scripts/run_analysis.py --data data/train.tsv.7z --sample-n 50000 --out results
```
