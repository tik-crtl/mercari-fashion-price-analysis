"""Description topics with NMF and words typical of expensive vs cheap items."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import NMF
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .stats_tests import EPS2_CUTS, kruskal, size_label


def distinctive_words(df: pd.DataFrame, n: int = 15) -> pd.DataFrame:
    """log2 ratio of word share in the top-25% vs bottom-25% priced items."""
    q25, q75 = df["price"].quantile([0.25, 0.75])
    d = df[df["has_desc"] == 1]
    d = d[(d["price"] >= q75) | (d["price"] <= q25)]
    is_exp = (d["price"] >= q75).to_numpy()
    cv = CountVectorizer(binary=True, stop_words="english", min_df=max(20, int(len(d) * 0.002)),
                         token_pattern=r"\b[a-z][a-z]+\b")
    M = cv.fit_transform(d["desc_clean"])
    share_exp = np.asarray(M[is_exp].mean(axis=0)).ravel()
    share_chp = np.asarray(M[~is_exp].mean(axis=0)).ravel()
    words = pd.DataFrame({"word": cv.get_feature_names_out(), "share_expensive": share_exp,
                          "share_cheap": share_chp,
                          "log2_ratio": np.log2((share_exp + 1e-3) / (share_chp + 1e-3))})
    return pd.concat([words.nlargest(n, "log2_ratio"), words.nsmallest(n, "log2_ratio")])


def fit_topics(df: pd.DataFrame, n_topics: int = 10, random_state: int = 42, max_fit_rows: int = 100_000):
    """Fit NMF on description TF-IDF; return top words, price by topic and a Kruskal-Wallis test."""
    rng = np.random.default_rng(random_state)
    dd = df[df["has_desc"] == 1].copy()
    tfidf = TfidfVectorizer(stop_words="english", max_df=0.9, min_df=10, max_features=5000,
                            token_pattern=r"\b[a-z][a-z]+\b")
    D = tfidf.fit_transform(dd["desc_clean"])
    vocab = np.array(tfidf.get_feature_names_out())

    fit_idx = rng.choice(D.shape[0], min(max_fit_rows, D.shape[0]), replace=False)
    nmf = NMF(n_components=n_topics, init="nndsvda", random_state=random_state, max_iter=400).fit(D[fit_idx])
    W = nmf.transform(D)

    top_words = {k: list(vocab[np.argsort(nmf.components_[k])[::-1][:10]]) for k in range(n_topics)}
    dd["topic"] = np.where(W.max(axis=1) > 0, W.argmax(axis=1), -1)
    dd["topic_words"] = dd["topic"].map(lambda k: ", ".join(top_words[k][:5]) if k >= 0 else "no clear topic")

    topic_price = (dd.groupby(["topic", "topic_words"])["price"]
                   .agg(items="count", median_price="median", mean_price="mean")
                   .reset_index().sort_values("median_price", ascending=False))
    topic_price["share"] = topic_price["items"] / topic_price["items"].sum()

    H, p, eps2 = kruskal([g["price"].to_numpy() for _, g in dd.groupby("topic")])
    test = {"H": H, "p_value": p, "epsilon2": eps2, "magnitude": size_label(eps2, EPS2_CUTS)}
    return top_words, topic_price, test
