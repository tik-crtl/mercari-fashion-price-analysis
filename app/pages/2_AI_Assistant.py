"""AI-assisted analysis: ask an LLM (via LangChain) about each major decision and record my evaluation."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from mercari_price import ai_assistant as ai  # noqa: E402

RESULTS = ROOT / "results"
LOG = RESULTS / "ai_interactions.json"

st.set_page_config(page_title="AI Assistant", page_icon="🤖", layout="centered")
st.title("🤖 AI-assisted analysis")
st.write("Each major decision in this project is sent to an LLM through a **LangChain** chain "
         "(prompt template → chat model → text). The prompt contains the real project results. "
         "I then evaluate the answer and record whether I **accepted, modified or rejected** it, and why. "
         "Saved interactions appear in Section 5 of the report.")

# ------------------------------------------------------------- model settings
with st.sidebar:
    st.header("LLM settings")
    provider = st.selectbox("Provider", ["gemini", "openai"], format_func={"gemini": "Google Gemini",
                                                                          "openai": "OpenAI"}.get)
    default_model = {"gemini": "gemini-3.5-flash", "openai": "gpt-4o-mini"}[provider]
    model = st.text_input("Model", default_model)
    env_var = {"gemini": "GOOGLE_API_KEY", "openai": "OPENAI_API_KEY"}[provider]
    secret_key = st.secrets.get(env_var, None) if (ROOT / ".streamlit" / "secrets.toml").exists() else None
    key = st.text_input(f"API key ({env_var})", type="password",
                        value=secret_key or os.environ.get(env_var, ""),
                        help="Stored only in this session. Or put it in .streamlit/secrets.toml (not committed).")

# ------------------------------------------------------------- choose decision
context = ai.load_context(RESULTS)
decision = st.selectbox("Decision", list(ai.DECISIONS), format_func=lambda d: ai.DECISIONS[d]["title"])
saved = {e["decision"]: e for e in ai.load_log(LOG)}

question = st.text_area("Prompt (filled with my results – you can edit it)", ai.build_prompt(decision, context),
                        height=200, key=f"q_{decision}")
with st.expander("System prompt used for every question"):
    st.write(ai.SYSTEM_PROMPT)

if st.button("Ask the AI", type="primary", disabled=not key):
    with st.spinner("Asking the LLM…"):
        try:
            st.session_state[f"a_{decision}"] = ai.ask(ai.make_llm(provider, key, model), question)
            st.session_state[f"p_{decision}"] = question
        except Exception as e:  # show API errors instead of crashing the app
            st.error(f"LLM call failed: {e}")
if not key:
    st.info("Enter an API key in the sidebar. A free Gemini key: https://aistudio.google.com/apikey")

answer = st.session_state.get(f"a_{decision}") or saved.get(decision, {}).get("response")
if answer:
    st.subheader("AI response")
    st.markdown(ai.clean_markdown(answer))

    st.subheader("My evaluation")
    prev = saved.get(decision, {})
    verdict = st.radio("Decision", ["Accepted", "Modified", "Rejected"], horizontal=True,
                       index=["Accepted", "Modified", "Rejected"].index(prev.get("verdict", "Accepted")))
    why = st.text_area("Justification – why did you accept, modify or reject it?", prev.get("justification", ""),
                       placeholder="e.g. I kept 'Unknown' as a category like the AI suggested, but I did not impute "
                                   "brands from the item name because …")
    if st.button("Save interaction", disabled=not why.strip()):
        prompt_used = st.session_state.get(f"p_{decision}", prev.get("prompt", question))
        ai.save_interaction(LOG, decision, prompt_used, answer, verdict, why,
                            f"{provider}:{model}" if f"a_{decision}" in st.session_state else prev.get("model", model))
        st.success("Saved to results/ai_interactions.json – it now appears in the report.")

st.divider()
st.caption(f"Saved interactions: {len(saved)} / {len(ai.DECISIONS)}")
