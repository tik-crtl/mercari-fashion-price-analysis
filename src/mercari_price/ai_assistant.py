"""AI-assisted analysis with LangChain + an LLM API (Gemini or OpenAI).

For each major analysis decision there is a prompt template. The prompt is
filled with the real project results (results/), sent to the LLM through a
LangChain chain, and the answer is logged together with my own evaluation
(accepted / modified / rejected + justification) in results/ai_interactions.json.
The Streamlit report shows the logged interactions.
"""
from __future__ import annotations

import json
import os
from datetime import datetime
from pathlib import Path

SYSTEM_PROMPT = (
    "You are a careful senior data scientist reviewing a student's analysis of used-clothing prices on Mercari "
    "(Kaggle Mercari Price Suggestion Challenge, 50,000 Women + Men listings). Base your answer only on the "
    "facts given. Give (1) a clear recommendation, (2) one or two alternatives, and (3) the main risk or "
    "assumption. Be concrete and answer in at most 180 words."
)

# Each decision: title + the question asked, with {placeholders} filled from the project results
DECISIONS: dict[str, dict[str, str]] = {
    "missing_brand": {
        "title": "Handling missing brand names",
        "prompt": (
            "Context: {missing_brand_pct} of listings have no brand_name. Branded items have a median price of "
            "$21 vs $16 for unbranded items. Brands with fewer than 50 listings are rare.\n"
            "Question: Should I drop rows with a missing brand, impute the brand, or keep them as an 'Unknown' "
            "category? How should I treat rare brands?"
        ),
    },
    "outliers": {
        "title": "Detecting and handling price outliers",
        "prompt": (
            "Context: price is strongly right-skewed: median ${median_price:.0f}, mean ${mean_price:.2f}, 90th "
            "percentile ${p90_price:.0f}, 99th percentile ${p99_price:.0f}, max ${max_price:,.0f}. 874 items have a "
            "price of $0.\n"
            "Question: How should I detect and handle outliers and the $0 items before statistical tests and "
            "price prediction? Should I remove, cap, or transform them?"
        ),
    },
    "test_choice": {
        "title": "Choosing the statistical tests",
        "prompt": (
            "Context: price is right-skewed; log(price+1) is close to symmetric. n = 50,000. I want to test: "
            "price by shipping (2 groups), by condition (5 ordered groups, one group has only 52 items), branded "
            "vs unbranded, description length vs price, and shipping type vs subcategory.\n"
            "Question: Which statistical test fits each comparison, and how should I interpret p-values with such "
            "a large sample?"
        ),
    },
    "model_choice": {
        "title": "Interpreting the model comparison",
        "prompt": (
            "Context: target log(price+1); features are TF-IDF of name and description (about 70,000 sparse "
            "columns) plus one-hot category, brand, condition, shipping. Test RMSLE: category-median baseline "
            "{rmsle_base:.3f}, Ridge {rmsle_ridge:.3f}, LightGBM {rmsle_lgbm:.3f}; 40,000 training rows.\n"
            "Question: Why might Ridge beat LightGBM here, which model should I report as final, and what would "
            "you try next to improve accuracy?"
        ),
    },
    "free_shipping": {
        "title": "Interpreting the free-shipping result (PSM)",
        "prompt": (
            "Context: free-shipping items are {naive_pct:+.1%} cheaper than buyer-pays items. After 1:1 propensity "
            "score matching on detailed category, brand and condition (max SMD {smd_before:.3f} -> {smd_after:.3f}), "
            "the gap is {att_pct:+.1%} (95% CI {ci_low:+.1%} to {ci_high:+.1%}). Only {unique_controls:,} distinct "
            "controls were reused for {treated:,} treated items. No size, weight or photo data.\n"
            "Question: Can I say free shipping causes lower prices? How should I explain the remaining gap?"
        ),
    },
    "price_ranges": {
        "title": "Evaluating the conformal price ranges",
        "prompt": (
            "Context: split conformal 90% ranges reach {cov_split:.1%} coverage on the test set, median width "
            "${width_split:.0f} (median item price $20); CQR reaches {cov_cqr:.1%} with width ${width_cqr:.0f}. "
            "Coverage is only about 75% for the most expensive 20% of items.\n"
            "Question: Are these ranges useful for sellers, and how could I make them narrower or fairer across "
            "price levels?"
        ),
    },
}


def load_context(results_dir: Path) -> dict:
    """Numbers used to fill the prompt templates, read from results/."""
    import pandas as pd

    summary = json.loads((results_dir / "summary.json").read_text())
    psm = json.loads((results_dir / "psm_summary.json").read_text())
    test = pd.read_csv(results_dir / "model_test.csv").set_index("model")["rmsle"]
    conf = pd.read_csv(results_dir / "conformal.csv").set_index("method")
    return {
        "missing_brand_pct": f"{summary.get('missing_brand_share', 0.31):.0%}",
        "median_price": summary["median_price"], "mean_price": summary["mean_price"],
        "p90_price": summary.get("p90_price", 58), "p99_price": summary.get("p99_price", 170),
        "max_price": summary.get("max_price", 2000),
        "rmsle_base": test["Baseline (category median)"], "rmsle_ridge": test["Ridge"],
        "rmsle_lgbm": test.get("LightGBM", float("nan")),
        "naive_pct": psm["naive_pct"], "att_pct": psm["att_pct"],
        "ci_low": psm["att_ci_low_pct"], "ci_high": psm["att_ci_high_pct"],
        "smd_before": psm["max_smd_before"], "smd_after": psm["max_smd_after"],
        "unique_controls": psm["unique_controls"], "treated": psm["treated_matched"],
        "cov_split": conf.loc["Split conformal", "coverage"], "width_split": conf.loc["Split conformal", "median_width_usd"],
        "cov_cqr": conf.loc["CQR", "coverage"], "width_cqr": conf.loc["CQR", "median_width_usd"],
    }


def build_prompt(decision: str, context: dict) -> str:
    return DECISIONS[decision]["prompt"].format(**context)


def make_llm(provider: str = "gemini", api_key: str | None = None, model: str | None = None, temperature: float = 0.2):
    """Create the LangChain chat model. Keys come from the argument or the environment."""
    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=model or "gemini-3.5-flash", temperature=temperature,
                                      google_api_key=api_key or os.environ.get("GOOGLE_API_KEY"),
                                      timeout=60, max_retries=1)
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(model=model or "gpt-4o-mini", temperature=temperature,
                          api_key=api_key or os.environ.get("OPENAI_API_KEY"), timeout=60, max_retries=1)
    raise ValueError(f"unknown provider: {provider}")


def build_chain(llm):
    """LangChain pipeline: prompt template -> chat model -> plain text."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages([("system", SYSTEM_PROMPT), ("human", "{question}")])
    return prompt | llm | StrOutputParser()


def ask(llm, question: str) -> str:
    return build_chain(llm).invoke({"question": question})


def clean_markdown(text: str) -> str:
    r"""Make an LLM answer safe for Streamlit markdown.

    $...$ that contains math symbols (\, ^, _, =, <, >) is kept as a formula; every other $ is a dollar sign
    and is escaped, so "$35 median ... $20" is not shown as a formula.
    """
    import re

    math: list[str] = []

    def keep_math(m: re.Match) -> str:
        if re.search(r"[\\^_=<>]", m.group(1)):
            math.append(m.group(0))
            return f"\x02{len(math) - 1}\x02"
        return m.group(0)

    text = text.replace("\\$", "\x00")                       # dollars the model already escaped
    text = re.sub(r"\$([^$\n]+?)\$", keep_math, text)      # real formulas -> placeholders
    text = text.replace("$", "\\$").replace("\x00", "\\$")  # all remaining $ are money
    return re.sub("\x02(\\d+)\x02", lambda m: math[int(m.group(1))], text)


# ------------------------------------------------------------------ log
def load_log(path: Path) -> list[dict]:
    if not path.exists() or not path.read_text(encoding="utf-8").strip():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def save_interaction(path: Path, decision: str, prompt: str, response: str, verdict: str, justification: str,
                     model_name: str) -> list[dict]:
    """Add or replace the interaction for one decision (one entry per decision)."""
    if verdict not in {"Accepted", "Modified", "Rejected"}:
        raise ValueError("verdict must be Accepted, Modified or Rejected")
    log = [e for e in load_log(path) if e["decision"] != decision]
    log.append({"decision": decision, "title": DECISIONS[decision]["title"], "prompt": prompt, "response": response,
                "verdict": verdict, "justification": justification.strip(), "model": model_name,
                "timestamp": datetime.now().isoformat(timespec="seconds")})
    order = list(DECISIONS)
    log.sort(key=lambda e: order.index(e["decision"]))
    path.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    return log
