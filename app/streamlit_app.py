"""Final project report as a Streamlit app.

Run:     streamlit run app/streamlit_app.py
Export:  open the app → menu (⋮, top right) → Print → "Save as PDF"
"""
from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

import charts
import report_config as cfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mercari_price import ai_assistant as ai  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "figures"

st.set_page_config(page_title="Mercari Price Report – " + cfg.AUTHOR, page_icon="👕", layout="centered")

# Print-friendly CSS: hide Streamlit chrome, keep figures and tables on one page
st.markdown("""
<style>
.block-container {max-width: 860px; padding-top: 2rem;}
h1 {font-size: 2.1rem !important; margin-bottom: 0 !important;}
h2 {border-bottom: 2px solid #e6e6e6; padding-bottom: .25rem; margin-top: 1.6rem !important;}
.caption {color: #555; font-size: .88rem; margin: -.4rem 0 1.2rem 0;}
.subtitle {font-size: 1.25rem; color: #444; margin-top: .2rem;}
.meta {color: #666; font-size: .95rem; margin-bottom: 1.2rem;}
.callout {background: #f3f7fd; border-left: 4px solid #257de0; padding: .8rem 1rem; border-radius: 4px; margin: .6rem 0 1rem;}
.h0 {font-size: .92rem; margin: .15rem 0;}
.aibox {background: #f6f6f6; border-radius: 4px; padding: .6rem .8rem; font-size: .86rem; margin: .3rem 0 .7rem;}
.aibox.resp {background: #f3f7fd; border-left: 3px solid #257de0;}
[class*="st-key-ai"] {break-inside: avoid; page-break-inside: avoid;}
table.rt {border-collapse: collapse; width: 100%; font-size: .84rem; margin: .3rem 0 1.2rem;}
table.rt th {text-align: left; border-bottom: 1.5px solid #333; padding: .35rem .5rem; font-weight: 600;}
table.rt td {border-bottom: 1px solid #e6e6e6; padding: .3rem .5rem; vertical-align: top;}
.tbl, [class*="st-key-fig"], [data-testid="stElementContainer"] {break-inside: avoid; page-break-inside: avoid;}
.tiles {display: grid; grid-template-columns: repeat(4, 1fr); gap: .6rem; margin: .8rem 0 1rem;}
.tile {border: 1px solid #e6e6e6; border-radius: 6px; padding: .6rem .75rem; break-inside: avoid;}
.tile .k {font-size: .8rem; color: #555;} .tile .v {font-size: 1.6rem; font-weight: 600; line-height: 1.3;}
.tile .d {font-size: .78rem; color: #666;}
@media print {
  html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"], section.main
    {overflow: visible !important; height: auto !important; position: static !important;}
  header, footer, [data-testid="stSidebar"], [data-testid="stToolbar"], [data-testid="stDecoration"],
  [data-testid="stStatusWidget"], .stDeployButton, [data-testid="collapsedControl"] {display: none !important;}
  .block-container {max-width: 100% !important; padding: 0 !important;}
  [data-testid="stImage"], [data-testid="stPlotlyChart"], [data-testid="stTable"], .callout,
  [data-testid="stMetric"] {break-inside: avoid; page-break-inside: avoid;}
  h2, h3 {break-after: avoid; page-break-after: avoid;}
  a {color: #1a5fb4 !important;}
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------- helpers
@st.cache_data
def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(RESULTS / name)


@st.cache_data
def load_json(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


fig_no = {"n": 0}
tab_no = {"n": 0}


def figure(file: str, caption: str, width: int | None = None) -> None:
    fig_no["n"] += 1
    with st.container(key=f"fig{fig_no['n']}"):  # keeps image + caption on the same PDF page
        _figure(file, caption, width)


def _figure(file: str, caption: str, width: int | None) -> None:
    if width:  # tall figures are shown narrower and centered so they fit on one PDF page
        side = (760 - width) / 2
        st.columns([side, width, side])[1].image(str(FIGURES / file), width="stretch")
    else:
        st.image(str(FIGURES / file), width="stretch")
    st.markdown(f"<div class='caption'><b>Figure {fig_no['n']}.</b> {caption}</div>", unsafe_allow_html=True)


def plot(fig, caption: str) -> None:
    fig_no["n"] += 1
    with st.container(key=f"fig{fig_no['n']}"):
        st.plotly_chart(fig, width="stretch", config={"displaylogo": False})
        st.markdown(f"<div class='caption'><b>Figure {fig_no['n']}</b> (interactive – hover for details). {caption}</div>",
                    unsafe_allow_html=True)


def table(df: pd.DataFrame, caption: str) -> None:
    """Caption + table in one block so they are never split across PDF pages."""
    tab_no["n"] += 1
    html = df.to_html(index=False, classes="rt", border=0, escape=True)
    st.markdown(f"<div class='tbl'><b>Table {tab_no['n']}.</b> {caption}{html}</div>", unsafe_allow_html=True)


def pct(x: float) -> str:
    return f"{x * 100:+.1f}%".replace("-", "−")


def p(text: str) -> None:
    """Paragraph; dollar signs are escaped so Streamlit does not read them as math."""
    st.markdown(text.replace("$", "\\$"))


def T(rows: list, cols: list, caption: str) -> None:
    table(pd.DataFrame(rows, columns=cols), caption)


groups, topics = load_csv("shap_groups.csv"), load_csv("topics.csv")

# ---------------------------------------------------------------- title
st.title(cfg.TITLE)
st.markdown(f"<div class='subtitle'>{cfg.SUBTITLE}</div>"
            f"<div class='meta'><b>{cfg.AUTHOR}</b> · Data Science Project — Final Report<br>{cfg.COURSE} · {cfg.DATE}</div>",
            unsafe_allow_html=True)

# ---------------------------------------------------------------- summary
st.header("Summary")
p("""This project looks at what makes some used clothes more expensive than others on Mercari. I analyzed a random
sample of 50,000 fashion listings from the Mercari Price Suggestion Challenge dataset on Kaggle. The data included both
women's and men's clothing. I used statistical tests, two machine learning models, SHAP, propensity score matching,
and conformal prediction. I also used a large language model through LangChain to review each
major analysis decision.""")
p("""- **Prediction:** Ridge regression with text features achieved an RMSLE of 0.463 on the test set. This was 29%
  better than the baseline model, which predicted the median price for each category (0.654). The average error was
  still about $11.50, even though the median item price was $20.
- **Main price factors:** Category, words in item names and descriptions, and brand were the most important factors.
  New items, bundles, shoes, handbags, and some popular brands, such as LuLaRoe, were related to higher prices.
- **Free shipping:** Items with free shipping were 20% cheaper than items where buyers paid for shipping. After
  matching similar items, the difference became 13%, but it was still there. This may be because of information that
  is not included in the dataset, such as item size and weight.
- **Price range:** Conformal prediction created price ranges that included the actual price 90.2% of the time. This
  was very close to the 90% target. However, the ranges were wide, with a median width of about $35.
- **Statistical tests:** All five hypotheses were statistically significant. However, all effect sizes were small or
  negligible.""")

# ---------------------------------------------------------------- 1
st.header("1. Introduction")
p("""Mercari is an online marketplace where people can buy and sell used items. When I sold clothes on Mercari, I
sometimes had difficulty deciding the right price. If the price is too high, people may not buy the item. If it is too
low, I may lose money.""")
p("""This project looks at what affects the prices of used clothes and whether machine learning can predict their
prices based on information in the listings.""")
st.markdown("""<div class='callout'><b>Main question:</b> What factors affect the price of used clothes on Mercari?
Can information such as brand, condition, category, shipping, and description help predict the price?</div>""",
            unsafe_allow_html=True)
p("""**Sub-questions:**
1. Does free shipping really have a relationship with price? Or is the difference mainly because cheaper items are
   more likely to have free shipping?
2. Can I predict a price range, such as $18 to $32, instead of predicting only one price? How often will the actual
   price be inside that range?
3. Are certain words or topics in item descriptions related to higher or lower prices?""")

# ---------------------------------------------------------------- 2
st.header("2. Data")
p(f"""The data came from the [Mercari Price Suggestion Challenge]({cfg.DATASET_URL}) on Kaggle (2017–2018). Each row
represents one item listed for sale in the United States. The dataset includes the item name, condition (1 = new to
5 = poor), category, brand, shipping information (who pays for shipping), item description, and price in US
dollars.""")
T([["Original training data", "1,482,535"], ["Removed items with price $0", "874 removed"],
   ["Kept only Women and Men categories", "757,599 (51.1%)"], ["Random sample used in this report", "50,000"],
   ["Training set / test set (80/20 split)", "40,000 / 10,000"]], ["Step", "Rows"], "Data preparation steps.")
p("""In the sample, the median price was $20, while the mean was $29.86. About 90% of the items cost $58 or less, but
a few items reached $2,000.""")
p("""About 31% of the items did not have a brand name. Also, 5.7% had no real description. For example, some
descriptions only said "No description yet." I grouped brands with fewer than 50 listings into one group called
"Other." This reduced the number of brand groups from 1,227 to 101.""")

# ---------------------------------------------------------------- 3
st.header("3. Methods")
st.subheader("3.1 Data cleaning and features")
p("""I prepared the data before starting the analysis.
- Divided `category_name` into main category, subcategory, and detailed category.
- Replaced missing brands with "Unknown" and created a `has_brand` column.
- Treated placeholder descriptions as missing values.
- Cleaned the text by changing it to lowercase, removing symbols, and removing the "[rm]" token.
- Created new features, including description length, word count, and keyword flags for words such as new, NWT,
  NWOT, vintage, bundle, and authentic.
- Used log(price + 1) for modeling because the price distribution was highly skewed.""")
st.subheader("3.2 Statistical tests")
p("""I used a significance level of 0.05 for the statistical tests. Because the dataset was large, even very small
differences could produce very small p-values. Therefore, I also checked the effect sizes to understand how important
each result was.""")
T([["H1", "Price differs by who pays shipping", "Mann–Whitney U", "Rank-biserial r"],
   ["H2", "Price differs by condition", "Kruskal–Wallis + Dunn (Holm)", "ε²"],
   ["H3", "Branded and unbranded prices differ", "Welch's t-test (log price)", "Hedges' g"],
   ["H4", "Description length is related to price", "Spearman correlation", "ρ"],
   ["H5", "Shipping type is related to category", "Chi-square", "Cramér's V"]],
  ["", "Hypothesis", "Test", "Effect size"], "Hypotheses and tests.")
p("""**Null hypotheses (H0):**
- H1: the price distribution is the same whether the seller or the buyer pays shipping.
- H2: the price distribution is the same for all five condition levels.
- H3: the mean log price is the same for branded and unbranded items.
- H4: there is no monotonic relationship between description length and price (ρ = 0).
- H5: who pays shipping is independent of the subcategory.""")
st.subheader("3.3 Machine learning")
p("""The target variable was log(price + 1). Therefore, the RMSE of the predictions was also the RMSLE, which is the
evaluation metric used in the Kaggle competition. I also reported MAE in dollars and R² on the log scale. I divided the
data into training and test sets using an 80/20 split. I also used 5-fold cross-validation on 30,000 training rows.""")
p("""I compared three models:
- **Baseline:** Predicted the median price of each item's detailed category.
- **Ridge regression:** Used TF-IDF features from item names and descriptions (single words and word pairs). It also
  used one-hot encoded category, brand, condition, and shipping features, together with numerical features.
- **LightGBM:** Used a gradient boosting model with the same features.""")
p("""I put all text processing inside a scikit-learn pipeline. This means the text processing was fitted again inside
each cross-validation fold. As a result, information from the validation data was not used during training. I also
used SHAP values on 3,000 test items to understand how LightGBM made its predictions.""")
st.subheader("3.4 Additional analyses")
p("""I also performed three additional analyses.
- **Propensity score matching (PSM):** I used logistic regression to estimate the probability that an item had free
  shipping. The model used detailed category, brand, condition, and has_brand. Then, each free-shipping item was
  matched with the most similar item where the buyer paid for shipping. I used 1:1 nearest-neighbor matching with
  replacement and a caliper of 0.2 standard deviations of the logit.
- **Conformal prediction:** I divided the training data into a proper training set (80%) and a calibration set (20%).
  I tested two methods with a 90% target: split conformal, which uses the LightGBM prediction plus or minus a
  calibrated error, and conformalized quantile regression (CQR), which creates a different range for each item.
- **Topics:** I used Non-negative Matrix Factorization (NMF) with 10 topics on the TF-IDF descriptions. Each item was
  assigned to the topic with the highest score.""")

# ---------------------------------------------------------------- 4
st.header("4. Results")
st.subheader("4.1 Exploratory data analysis")
figure("01_price_distribution.png", "Distribution of price (left, clipped at the 99th percentile = $170) and "
       "log(price + 1) (right). The log transform makes the distribution close to symmetric.")
p("""New items (condition 1) had the highest median price at $24. The median price decreased as the condition became
worse, reaching $14 for condition 5. Items with free shipping had a lower median price ($17) than items where buyers
paid for shipping ($21). Branded items also had a higher median price than unbranded items ($21 compared with
$16).""")
figure("02_price_by_condition_shipping.png", "Price by item condition (left) and by who pays shipping (right), log scale.")
p("""When comparing subcategories, Men's Shoes and Women's Handbags had the highest median prices. Women's Jewelry,
Underwear, and Tops & Blouses had the lowest median prices. The brands with the highest median prices included luxury
brands such as Louis Vuitton, Air Jordan, Burberry, Tiffany & Co., and Gucci. The most common brands were PINK, Nike,
Victoria's Secret, LuLaRoe, and FOREVER 21.""")
figure("04_top_brands.png", "Top 20 brands by median price (left, brands with at least 50 listings) and by number of "
       "listings (right).")

st.subheader("4.2 Statistical tests")
T([["H1", "Shipping", "7.6e-240", "r = −0.175", "small", "Median $17 (free) vs $21"],
   ["H2", "Condition (1–5)", "1.2e-223", "ε² = 0.021", "small", "Median $24 → $14"],
   ["H3", "Brand listed", "< 1e-300", "g = 0.378", "small", "+31% (geometric mean)"],
   ["H4", "Description length", "5.5e-81", "ρ = 0.088", "negligible", "Items with a description"],
   ["H5", "Shipping × subcategory", "< 1e-300", "V = 0.202", "small", "25 subcategories"]],
  ["", "Comparison", "p-value", "Effect size", "Size", "Detail"],
  "Results of the hypothesis tests (n = 50,000). All are significant at α = 0.05, so all five H0 are rejected.")
p("""All five hypotheses were statistically supported, but the effect sizes were small. For example, condition
explained only about 2% of the variation in price ranks (ε² = 0.021). Description length also had almost no
relationship with price (ρ = 0.088).""")
p("""Dunn's test showed that conditions 1–4 were different from each other. However, condition 5 was not significantly
different from conditions 2–4. One possible reason is that there were only 52 items in condition 5.""")
p("""The percentage of items with free shipping was different across subcategories. About 65% of Women's Jewelry items
had free shipping. In comparison, only about 25% of Women's Shoes had free shipping. The overall rate was 39%.""")
p("""**Robustness check:** I also removed the top 1% of the most expensive items (above $170, or 491 items) and
repeated the analysis. The effect sizes for H1–H4 were almost the same. For example, r changed from −0.175 to −0.176.
This suggests that the results were not mainly caused by extremely expensive items.""")

st.subheader("4.3 Prediction models")
T([["Baseline (category median)", "0.662 (± 0.009)", "0.654", "15.83", "0.204"],
   ["Ridge regression", "0.478 (± 0.003)", "0.463", "11.55", "0.601"],
   ["LightGBM", "0.502 (± 0.004)", "0.478", "11.98", "0.574"]],
  ["Model", "CV RMSLE (± SD)", "Test RMSLE", "Test MAE ($)", "Test R² (log)"],
  "Model performance. Cross-validation used 30,000 training rows; the test set has 10,000 rows.")
p("""Both machine learning models performed much better than the baseline model. Ridge regression was the best model.
It reduced RMSLE by 29% and MAE by 27% compared with the baseline. LightGBM was slightly less accurate than Ridge
regression in both cross-validation and the test set. The small standard deviations across the cross-validation folds
also show that the results were stable.""")
figure("10_model_comparison.png", "Test RMSLE of each model (left) and predicted vs actual log price for the best "
       "model (right).")

st.subheader("4.4 What drives the price (SHAP)")
p("""SHAP values show how much each feature affects the predicted log price. When I grouped the features, category,
words in item names, words in descriptions, and brand were the most important types of information. Shipping and
condition were less important. Description length and keyword flags had very little effect.""")
plot(charts.shap_groups(groups), "Mean absolute SHAP value by feature group (LightGBM).")
T([['Word "bundle" in name', "4.0%", "+37.6%"], ["Subcategory: Men's Shoes", "2.6%", "+36.3%"],
   ['Word "lularoe" in name', "7.9%", "+29.8%"], ["Subcategory: Women's Handbags", "5.6%", "+24.9%"],
   ['Word "box" in description', "3.4%", "+20.3%"], ["Subcategory: Women's Shoes", "10.3%", "+17.7%"],
   ["Condition 1 (new)", "33.9%", "+8.3%"], ["Free shipping", "38.9%", "−5.5%"],
   ["Brand unknown", "30.0%", "−6.3%"], ["Subcategory: Women's Jewelry", "7.4%", "−11.3%"],
   ["Subcategory: Tops & Blouses", "14.2%", "−11.5%"], ["Condition 4 (fair)", "2.2%", "−25.0%"]],
  ["Feature", "Share of items", "Price effect when present"],
  "Average effect of selected important features on the predicted price (LightGBM SHAP).")
figure("12_shap_top20_beeswarm.png", "Top 20 individual features by SHAP value. Red = feature present / high value, "
       "blue = absent / low value.", width=560)

st.subheader("4.5 Free shipping and price (propensity score matching)")
p("""I matched all 19,397 free-shipping items with similar items where buyers paid for shipping. The matching results
were good. The largest standardized mean difference (SMD) decreased from 0.355 to 0.029. After matching, all
covariates were below the usual 0.1 limit. However, only 3,209 different buyer-pays items were used. This means that
many control items were matched more than once.""")
figure("14_covariate_balance.png", "Covariate balance before (red) and after (green) matching. The dashed line is "
       "the 0.1 limit.", width=560)
T([["Naive (all items)", "−20.2%", "–", "$17 vs $21"],
   ["After matching (ATT)", "−13.0%", "−13.9% to −11.9%", "$17 vs $19"]],
  ["Comparison", "Price difference", "95% CI", "Median price (free vs buyer pays)"],
  "Price difference of free-shipping items compared with buyer-pays items.")
p("""After matching, about one third of the price difference disappeared. This means that part of the original
difference was related to the types of items that offered free shipping. For example, cheaper jewelry items were more
likely to have free shipping. However, even after matching similar items, free-shipping items were still about 13%
cheaper.""")

st.subheader("4.6 Predicting a price range (conformal prediction)")
T([["Split conformal", "90.2%", "$35.4", "$44.9", "5.18"], ["CQR", "91.0%", "$39.7", "$49.7", "5.67"]],
  ["Method", "Coverage", "Median width", "Mean width", "Median ratio (high / low)"],
  "Performance of the 90% price ranges on the test set (10,000 items).")
p("""Both methods reached the 90% target on the test set. For split conformal, the predicted range was calculated by
multiplying the prediction by 0.46 for the lower end and 2.18 for the upper end. CQR did not create narrower ranges in
this dataset.""")
figure("15_conformal_coverage.png", "Coverage by actual price level (left) and by condition (right). The dashed line "
       "is the 90% target.")
p("""The coverage was not the same for every item. It was close to or above 90% for most price levels. However, it was
only about 75% for the most expensive 20% of items. For condition 5, the coverage of split conformal was low. However,
there were very few items in this group.""")
T([["Jennifer Lopez blouse/tunic", "$9", "$16", "$9 – $40", "Yes"], ["PINK VS Duffle Bag", "$29", "$28", "$15 – $63", "Yes"],
   ["Victoria Secret PINK anorak new M/L", "$49", "$37", "$12 – $57", "Yes"],
   ["Iheartraves keyhole top", "$12", "$10", "$7 – $23", "Yes"],
   ["Mens polo vest (Polo Ralph Lauren)", "$49", "$22", "$8 – $48", "No"],
   ["North Face Snow Winter Boots", "$60", "$35", "$10 – $54", "No"],
   ["Authentic Burberry Jacket", "$299", "$80", "$12 – $148", "No"]],
  ["Item", "Actual", "Predicted", "90% range", "Inside?"], "Example price ranges for test items (CQR).")

st.subheader("4.7 Words and topics in descriptions")
p("""Some words appeared much more often in expensive items (the top 25%, or $34 and above). These words included
"htf" (hard to find), "dust" (dust bag, which is often included with luxury handbags), "authentic", "rare",
"crossbody", "kendra scott", and LuLaRoe-related words such as "unicorn", "tc" (tall & curvy), and "os" (one size).""")
p("""On the other hand, words that were common in cheaper items (the bottom 25%, or $12 and below) included
fast-fashion and teen brands such as "forever", "aeropostale", "hollister", and "eagle". Other common words included
"juniors" and cheap jewelry terms such as "choker", "piercing", and "surgical".""")
figure("06_words_expensive_vs_cheap.png", "Words typical of expensive items (red) and cheap items (blue).", width=560)
T([["New with tags", "new, brand, tags, tag, box", "6,196", "$25"],
   ["Gently used bags & accessories", "used, gently, bag, authentic, wallet", "3,083", "$21"],
   ["Worn a few times", "worn, times, twice, washed, barely", "3,957", "$20"],
   ["Like new", "like, new, fits, medium, fit", "2,705", "$20"],
   ["Victoria's Secret PINK & colors", "pink, black, secret, victoria, nwt", "8,970", "$20"],
   ["Great / excellent condition", "great, condition, excellent, shape", "4,319", "$20"],
   ["Shipping, smoke-free home, bundles", "free, shipping, smoke, home, pet", "5,871", "$19"],
   ["Good condition with flaws", "good, condition, stains, wear, rips", "1,826", "$18"],
   ["Size & fit details", "size, small, medium, large, fits", "6,529", "$18"],
   ["Cute & comfy (casual)", "cute, super, comfy, soft, fit", "3,530", "$16"]],
  ["Topic (my label)", "Top words", "Items", "Median price"], "NMF topics in item descriptions, sorted by median price.")
p("""The "new with tags" topic had the highest median price at $25. The "cute & comfy" topic had the lowest median
price at $16. The difference between topics was statistically significant (Kruskal–Wallis H = 680.0, p < 0.001).
However, the effect size was small (ε² = 0.014).""")
plot(charts.topic_prices(topics), "Median price by dominant description topic.")

# ---------------------------------------------------------------- 5 AI-assisted analysis
st.header("5. AI-Assisted Analysis")
p("""I used an AI assistant inside this Streamlit app (page **AI Assistant**). The app sends each question to a large
language model through a **LangChain** chain: a prompt template, the chat model API, and a text parser. Every prompt
has the same system message, which asks the model to act as a careful senior data scientist, to use only the facts
given, and to answer with a recommendation, alternatives, and the main risk in at most 180 words. The question part is
filled automatically with my real results (for example the share of missing brands or the RMSLE of each model), so
the AI cannot give a generic answer. I then evaluated each answer and recorded whether I accepted, modified or
rejected it, and why.""")
ai_log = ai.load_log(RESULTS / "ai_interactions.json")
if not ai_log:
    st.warning("No AI interactions saved yet. Open the AI Assistant page, ask about each decision and save your "
               "evaluation; they will appear here.")
else:
    counts = pd.Series([e["verdict"] for e in ai_log]).value_counts()
    T([[e["title"], e["verdict"], e["model"]] for e in ai_log], ["Decision", "My decision", "Model"],
      "Summary of AI interactions (" + ", ".join(f"{v} {k.lower()}" for k, v in counts.items()) + ").")
    for i, e in enumerate(ai_log, 1):
        with st.container(key=f"ai{i}"):
            st.markdown(f"#### 5.{i} {e['title']}")
            st.markdown(f"<div class='aibox'><b>Prompt</b><br>{html.escape(e['prompt']).replace(chr(10), '<br>')}</div>",
                        unsafe_allow_html=True)
            st.markdown("**AI response** (" + e["model"] + ")")
            with st.container(border=True):
                st.markdown(ai.clean_markdown(e["response"]))
            p(f"**My decision: {e['verdict']}.** {e['justification']}")

# ---------------------------------------------------------------- 5
st.header("6. Discussion")
st.subheader("6.1 What affects the price of used clothes?")
p("""There is no single factor that decides the price of used clothes. All five statistical tests showed significant
results, but the effect sizes were small. However, when the features were used together, they explained about 60% of
the variation in log price.""")
p("""The most important information was the item category and words in the item name, such as "bundle" or a popular
brand. Brand and description were also important. Condition mattered, but not as much as I expected. According to
SHAP, new items were only about 8% more expensive than average. On the other hand, fair condition (condition 4) was
related to a 25% lower predicted price.""")
p("""The word analysis also showed that trends and rarity may affect prices. For example, words such as "htf", "rare",
and "authentic" were related to higher prices. LuLaRoe items also had high prices, probably because the brand was very
popular in 2017. In contrast, fast-fashion and teen brands such as FOREVER 21, Aeropostale, and Hollister were related
to lower prices.""")
p("""Ridge regression was more accurate than LightGBM. One possible reason is that most of the useful information was
in the text data, which created tens of thousands of sparse features. Linear models can work well with this type of
data. Tree-based models may need more data and tuning. Since I used 40,000 training rows, Ridge regression was the
better choice in this project.""")
p("""However, the model was still not very precise. The average error was $11.55, which is quite large when the median
item price is only $20. Some important information was not included in the dataset. For example, photos, exact item
size, and seller reputation may also affect prices.""")
st.subheader("6.2 Does free shipping have a real relationship with price?")
p("""In the simple comparison, items with free shipping were 20% cheaper. After matching items with the same category,
brand, and condition, the difference became 13%. This means that part of the original difference came from the types
of items that usually offer free shipping. This was something I expected in my proposal.""")
p("""However, the remaining 13% difference was surprising. If the seller pays for shipping, I would normally expect the
seller to increase the price to cover the shipping cost. However, the results showed the opposite.""")
p("""One possible explanation is that free-shipping items are still different in ways that are not included in the
dataset. For example, small and light items are cheaper to ship. Sellers may be more likely to offer free shipping for
these items. These items may also have lower prices. Since the dataset does not include item size and weight, I cannot
say that free shipping directly causes lower prices. The results only show a relationship between free shipping and
price.""")
st.subheader("6.3 Can we predict a price range?")
p("""Yes. Conformal prediction created price ranges that included the actual price 90.2% of the time on new data. This
was very close to the 90% target. One good point of this method is that it can achieve the target coverage without
making assumptions about the error distribution.""")
p("""However, the ranges were too wide to be very useful for sellers. A typical range was about $35 wide, and the upper
end was about five times the lower end. For example, one range was $9 to $40. The coverage was also lower, at about
75%, for the most expensive items. This means the method worked better for typical items than for expensive items.""")
p("""In the future, I could try using a 50% or 80% prediction range instead. I could also create separate calibration
methods for different categories. These changes may make the ranges more useful for sellers.""")
st.subheader("6.4 Are certain words or topics related to price?")
p("""Yes, but the effects were small. Descriptions about new items with tags and authentic bags and accessories had the
highest prices. On the other hand, descriptions about cute and comfortable casual clothes had the lowest prices.""")
p("""Specific words were more useful for understanding prices than general topics. For example, words related to
rarity, authenticity, and luxury accessories, such as "htf", "rare", "authentic", and "dust bag", were related to
higher prices.""")

# ---------------------------------------------------------------- 6, 7
st.header("7. Limitations")
p("""There were several limitations in this project.
- **Sample size:** I used a random sample of 50,000 out of 757,599 fashion items because of the time limits of free
  Google Colab. The results might be slightly different if I used the full dataset.
- **Listing price, not sale price:** The dataset contains the prices that sellers listed, not the actual prices at
  which the items were sold.
- **Old data:** The data is from 2017–2018. It does not include listing dates or locations. Some trends, such as
  LuLaRoe's popularity, may have changed since then.
- **Missing information:** The dataset does not include photos, item size, weight, or seller ratings. However, these
  factors may affect both price and shipping.
- **Matching:** PSM can only balance the variables included in the data. Therefore, it cannot prove that free shipping
  causes lower prices. Also, many control items were used more than once, so the confidence interval may be narrower
  than it should be.
- **Small groups:** Condition 5 had only 52 items, so the results for this group are not very reliable.
- **Models:** I did not spend much time tuning the models. Better tuning or combining Ridge regression and LightGBM
  might improve the accuracy.""")
st.header("8. Conclusion")
p("""This project showed that the price of used clothes on Mercari mainly depends on the item category, brand, and
words that sellers use in their descriptions. Condition, shipping, and description length also had some effects, but
they were smaller.""")
p("""Ridge regression improved the prediction error by 29% compared with the category-median baseline. Conformal
prediction also created price ranges that reached the 90% target.""")
p("""The free-shipping analysis showed that simple comparisons can sometimes be misleading. After matching similar
items, the price difference became smaller. However, some of the difference remained, probably because of information
that was not included in the dataset.""")
p("""For sellers, these results suggest some practical ways to improve their listings. They should include the brand
name and use useful words such as "new with tags" or "authentic" when they are correct. Selling items as a bundle may
also help.""")
p("""For future work, I would like to use the full dataset, combine Ridge regression and LightGBM, and create narrower
price ranges for each category. I would also like to compare TF-IDF with sentence embeddings and improve the
price-range demo in the Streamlit app.""")

# ---------------------------------------------------------------- references, appendix
st.header("References")
p("""- Mercari. (2018). *Mercari Price Suggestion Challenge* [Data set]. Kaggle.
  https://www.kaggle.com/competitions/mercari-price-suggestion-challenge
- Ke, G., Meng, Q., Finley, T., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree.
  *Advances in Neural Information Processing Systems, 30.*
- Lee, D. D., & Seung, H. S. (1999). Learning the parts of objects by non-negative matrix factorization.
  *Nature, 401*, 788–791.
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions.
  *Advances in Neural Information Processing Systems, 30.*
- Romano, Y., Patterson, E., & Candès, E. (2019). Conformalized quantile regression.
  *Advances in Neural Information Processing Systems, 32.*
- Rosenbaum, P. R., & Rubin, D. B. (1983). The central role of the propensity score in observational studies for
  causal effects. *Biometrika, 70*(1), 41–55.""")
st.header("Appendix: Code and AI use")
p("""All analysis code is included in the Jupyter notebook `mercari_fashion_price_analysis.ipynb`. I ran the notebook on
Google Colab using SAMPLE_N = 50,000 and random seed 42.""")
p("""**AI use statement:** The AI interactions for the analysis decisions were made through the LangChain + LLM API
workflow in this app (Section 5). I also developed the code for this project with help from an AI assistant (Claude).
I decided the research questions and analysis plan, ran the analysis, checked the results, and wrote the
interpretation.""")
st.markdown(f"""<div class='callout'><b>GitHub repository:</b>
<a href='{cfg.GITHUB_URL}'>{cfg.GITHUB_URL}</a></div>""", unsafe_allow_html=True)
