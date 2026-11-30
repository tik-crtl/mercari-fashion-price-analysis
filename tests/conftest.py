import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

CATS = ["Women/Tops & Blouses/Blouse", "Women/Shoes/Boots", "Women/Women's Handbags/Shoulder Bag",
        "Women/Jewelry/Necklaces", "Men/Shoes/Athletic", "Men/Tops/T-shirts",
        "Beauty/Makeup/Lips", "Electronics/Cell Phones/Cases"]
BRANDS = ["Nike", "PINK", "LuLaRoe", "Coach", "FOREVER 21", None, None]
WORDS = ["cute", "comfy", "new", "with", "tags", "authentic", "bundle", "size", "small", "great",
         "condition", "worn", "twice", "vintage", "leather", "soft", "black", "pink", "rare", "box"]


def make_raw(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Small fake data set with the same columns as Kaggle's train.tsv."""
    rng = np.random.default_rng(seed)
    cat = rng.choice(CATS, n)
    brand = rng.choice(np.array(BRANDS, dtype=object), n)
    cond = rng.choice([1, 2, 3, 4, 5], n, p=[.34, .3, .33, .025, .005])
    ship = rng.binomial(1, 0.4, n)
    desc = [" ".join(rng.choice(WORDS, rng.integers(3, 25))) for _ in range(n)]
    desc = [d if rng.random() > 0.06 else "No description yet" for d in desc]
    is_shoe = np.array(["Shoes" in c for c in cat])
    has_brand = pd.Series(brand).notna().to_numpy()
    base = 20 * np.exp(0.4 * has_brand - 0.08 * cond - 0.2 * ship + 0.5 * is_shoe)
    price = np.round(base * rng.lognormal(0, 0.5, n)).clip(0, 2000)
    price[:5] = 0  # some $0 items, like the real data
    names = [f"{b or ''} {' '.join(rng.choice(WORDS, 3))}".strip() for b in brand]
    return pd.DataFrame({"train_id": np.arange(n), "name": names, "item_condition_id": cond,
                         "category_name": cat, "brand_name": brand, "price": price.astype(float),
                         "shipping": ship, "item_description": desc})


@pytest.fixture(scope="session")
def raw():
    return make_raw()


@pytest.fixture(scope="session")
def prepared(raw):
    from mercari_price.data import prepare_dataset
    return prepare_dataset(raw, min_brand_count=20)
