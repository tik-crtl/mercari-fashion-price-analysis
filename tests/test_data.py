import numpy as np
import pandas as pd

from mercari_price.data import add_features, clean_text, split_category


def test_clean_text_removes_rm_token_and_symbols():
    s = pd.Series(["NWT!! Price [rm] firm 😊", None])
    assert clean_text(s).tolist() == ["nwt price firm", ""]


def test_split_category_keeps_full_path_and_fills_missing():
    out = split_category(pd.Series(["Women/Tops & Blouses/Blouse", "Men/Tops"]))
    assert out.loc[0, "sub_cat"] == "Women/Tops & Blouses"
    assert out.loc[0, "detail_cat"] == "Women/Tops & Blouses/Blouse"
    assert out.loc[1, "detail_cat"] == "Men/Tops/Unknown"


def test_prepare_filters_zero_price_and_non_fashion(prepared):
    df, brands, log = prepared
    assert (df["price"] > 0).all()
    assert set(df["main_cat"]) <= {"Women", "Men"}
    steps = log.to_frame()["rows"].tolist()
    assert steps == sorted(steps, reverse=True)       # rows only go down


def test_features(prepared):
    df, brands, _ = prepared
    assert np.allclose(df["log_price"], np.log1p(df["price"]))
    assert set(df["brand_group"]) <= set(brands) | {"Other"}
    assert df.loc[df["has_brand"] == 0, "brand_name"].eq("Unknown").all()
    assert df.loc[df["has_desc"] == 0, "item_description"].isna().all()


def test_keyword_flags_on_single_listing():
    one = pd.DataFrame({"name": ["Coach bag NWT"], "item_description": ["Authentic, never used"],
                        "brand_name": ["Coach"], "main_cat": ["Women"], "sub_cat": ["Women/Women's Handbags"],
                        "detail_cat": ["Women/Women's Handbags/Shoulder Bag"]})
    f = add_features(one, brands=["Coach"]).iloc[0]
    assert f["kw_nwt"] == 1 and f["kw_authentic"] == 1 and f["kw_vintage"] == 0
    assert f["brand_group"] == "Coach" and f["has_desc"] == 1
