"""Loading, cleaning and feature engineering for the Mercari data."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

FASHION_CATEGORIES = ("Women", "Men")
NO_DESC = {"", "no description yet", "no description"}

# keyword flags searched in the cleaned name + description
KEYWORDS = {
    "kw_new": r"\bnew\b",
    "kw_nwt": r"\bnwt\b|\bnew with tags?\b",
    "kw_nwot": r"\bnwot\b|\bnew without tags?\b",
    "kw_vintage": r"\bvintage\b",
    "kw_bundle": r"\bbundle\b|\blot\b",
    "kw_authentic": r"\bauthentic\b|\bgenuine\b",
}
KW_COLS = list(KEYWORDS)


@dataclass
class CleaningLog:
    """Row counts after each cleaning step (used for Table 1 of the report)."""
    steps: list[tuple[str, int]] = field(default_factory=list)

    def add(self, step: str, rows: int) -> None:
        self.steps.append((step, rows))

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame(self.steps, columns=["step", "rows"])


def load_mercari(path: str) -> pd.DataFrame:
    """Read ``train.tsv`` or the original ``train.tsv.7z`` from Kaggle."""
    path = str(path)
    if path.endswith(".7z"):
        import py7zr

        out = os.path.join(os.path.dirname(path) or ".", os.path.basename(path)[:-3])
        if not os.path.exists(out):
            with py7zr.SevenZipFile(path, "r") as z:
                z.extractall(os.path.dirname(path) or ".")
        path = out
    return pd.read_csv(path, sep="\t")


def clean_text(s: pd.Series) -> pd.Series:
    """Lowercase, drop Mercari's ``[rm]`` token and symbols, squeeze spaces."""
    return (
        s.fillna("").astype(str).str.lower()
        .str.replace("[rm]", " ", regex=False)
        .str.replace(r"[^a-z0-9\s]", " ", regex=True)
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )


def split_category(category_name: pd.Series) -> pd.DataFrame:
    """Split ``Women/Tops & Blouses/Blouse`` into main, sub and detailed category.

    The full path is kept for sub and detail so ``Women/Tops`` and ``Men/Tops``
    stay separate.
    """
    cats = category_name.str.split("/", n=2, expand=True).reindex(columns=[0, 1, 2])
    main = cats[0]
    sub = (cats[0] + "/" + cats[1]).fillna(cats[0] + "/Unknown")
    detail = (sub + "/" + cats[2]).fillna(sub + "/Unknown")
    return pd.DataFrame({"main_cat": main, "sub_cat": sub, "detail_cat": detail}, index=category_name.index)


def filter_fashion(raw: pd.DataFrame, sample_n: int | None = None, random_state: int = 42,
                   log: CleaningLog | None = None) -> pd.DataFrame:
    """Remove $0 items, keep Women + Men categories, optionally sample rows."""
    log = log or CleaningLog()
    log.add("Original training data", len(raw))

    df = raw[raw["price"] > 0].copy()
    log.add("After removing price = $0", len(df))

    df = df.join(split_category(df["category_name"]))
    df = df[df["main_cat"].isin(FASHION_CATEGORIES)].copy()
    log.add("After keeping Women + Men", len(df))

    if sample_n is not None and len(df) > sample_n:
        df = df.sample(sample_n, random_state=random_state)
        log.add("Random sample", len(df))
    return df.reset_index(drop=True)


def common_brands(brand_name: pd.Series, min_count: int = 50) -> list[str]:
    """Brands with at least ``min_count`` listings; everything else becomes 'Other'."""
    counts = brand_name.fillna("Unknown").value_counts()
    return sorted(counts[counts >= min_count].index)


def add_features(df: pd.DataFrame, brands: list[str]) -> pd.DataFrame:
    """Add brand, description, text and keyword features.

    Works for the full data set and for a single new listing (Streamlit demo),
    as long as the category columns already exist.
    """
    df = df.copy()

    # brand
    df["has_brand"] = df["brand_name"].notna().astype(int)
    df["brand_name"] = df["brand_name"].fillna("Unknown")
    df["brand_group"] = np.where(df["brand_name"].isin(set(brands)), df["brand_name"], "Other")

    # description placeholder -> missing
    desc = df["item_description"].fillna("").astype(str).str.strip()
    df["has_desc"] = (~desc.str.lower().isin(NO_DESC)).astype(int)
    df["item_description"] = desc.where(df["has_desc"] == 1, np.nan)

    # text
    df["name_clean"] = clean_text(df["name"])
    df["desc_clean"] = clean_text(df["item_description"])
    df["desc_len"] = df["item_description"].fillna("").str.len()
    df["word_count"] = df["desc_clean"].str.split().str.len().fillna(0).astype(int)

    text_all = df["name_clean"] + " " + df["desc_clean"]
    for col, pat in KEYWORDS.items():
        df[col] = text_all.str.contains(pat, regex=True).astype(int)

    if "price" in df:
        df["log_price"] = np.log1p(df["price"])
    return df


def prepare_dataset(raw: pd.DataFrame, sample_n: int | None = None, min_brand_count: int = 50,
                    random_state: int = 42) -> tuple[pd.DataFrame, list[str], CleaningLog]:
    """Full cleaning pipeline used by the notebook, the script and the app."""
    log = CleaningLog()
    df = filter_fashion(raw, sample_n=sample_n, random_state=random_state, log=log)
    brands = common_brands(df["brand_name"], min_brand_count)
    df = add_features(df, brands)
    return df, brands, log
