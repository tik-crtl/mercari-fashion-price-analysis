"""Interactive demo: suggest a price range for a new listing (Ridge + split conformal)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mercari_price.data import add_features  # noqa: E402
from mercari_price.modeling import feature_frame  # noqa: E402

MODEL_PATH = ROOT / "models" / "price_model.joblib"

st.set_page_config(page_title="Price range demo", page_icon="🏷️", layout="centered")
st.title("🏷️ Price range demo")
st.write("Describe a used clothing item and get a suggested price range. The model is the Ridge regression "
         "from the report; the range comes from split conformal prediction on a held-out calibration set.")


@st.cache_resource
def load_bundle():
    import joblib
    return joblib.load(MODEL_PATH)


if not MODEL_PATH.exists():
    st.info("No trained model found. Create one with:\n\n"
            "```bash\npython scripts/run_analysis.py --data data/train.tsv.7z --save-model models/price_model.joblib\n```")
    st.stop()

b = load_bundle()
cats = b["detail_categories"]

with st.form("item"):
    name = st.text_input("Item name", "Lululemon Align leggings size 6 NWT")
    desc = st.text_area("Description", "Brand new with tags, never worn. Black, 25 inch. Smoke free home.")
    c1, c2 = st.columns(2)
    detail = c1.selectbox("Category", cats, index=cats.index("Women/Athletic Apparel/Pants, Tights, Leggings")
                          if "Women/Athletic Apparel/Pants, Tights, Leggings" in cats else 0)
    brand = c2.selectbox("Brand", ["(none)"] + b["brands"] + ["Other brand"],
                         index=(b["brands"].index("Lululemon") + 1) if "Lululemon" in b["brands"] else 0)
    c3, c4, c5 = st.columns(3)
    cond = c3.select_slider("Condition", [1, 2, 3, 4, 5], value=1, help="1 = new … 5 = poor")
    ship = c4.radio("Shipping", ["Buyer pays", "Free (seller pays)"])
    level = c5.radio("Range", ["50%", "80%", "90%"], index=1, horizontal=False)
    go = st.form_submit_button("Suggest a price", type="primary")

if go:
    main, sub_rest = detail.split("/", 1)
    row = pd.DataFrame({"name": [name], "item_description": [desc],
                        "brand_name": [None if brand == "(none)" else ("Other-brand" if brand == "Other brand" else brand)],
                        "item_condition_id": [cond], "shipping": [int(ship.startswith("Free"))],
                        "main_cat": [main], "sub_cat": ["/".join(detail.split("/")[:2])], "detail_cat": [detail]})
    X = feature_frame(add_features(row, b["brands"]))
    pred = float(b["model"].predict(X)[0])
    q = b["q"][{"50%": 0.5, "80%": 0.8, "90%": 0.9}[level]]
    lo, mid, hi = max(np.expm1(pred - q), 0), np.expm1(pred), np.expm1(pred + q)
    m1, m2, m3 = st.columns(3)
    m1.metric("Low", f"${lo:,.0f}")
    m2.metric("Suggested price", f"${mid:,.0f}")
    m3.metric("High", f"${hi:,.0f}")
    st.caption(f"About {level} of similar test items had their real price inside this range. "
               f"Trained on {b['trained_rows']:,} listings from 2017–2018, so treat it as a rough guide.")
