"""Page 9 — Ask the Data AI Assistant (Bonus B3)."""

from __future__ import annotations

import streamlit as st

from src.ai_assistant import ask_data
from src.config import is_demo_mode
from src.grounded_ai import external_gemini_allowed, grounded_answer
from src.dashboard_utils import render_csv_download, render_global_filters

demo_mode = is_demo_mode()
mode_tag = "synthetic" if demo_mode else "official"
st.title("Ask the Data - Business Assistant")
st.caption("Answers use reviewed aggregate queries against " + ("synthetic demonstration data, not competition results." if demo_mode else "the official dataset in local mode."))

render_global_filters(
    disable_order_filters=True,
    reason="Scope is selected in your question; only reviewed aggregate queries are supported.",
)

use_ai = False
api_key = ""
if external_gemini_allowed():
    use_ai = st.checkbox(
        "Enable synthetic Gemini conversational AI",
        value=False,
        key="gemini_synthetic_opt_in",
        help="Sends only synthetic aggregate facts and the question text to the external provider. Never enter actual competition or personal information.",
    )
    if use_ai:
        st.info("Optional external processing is for synthetic demonstrations only. Do not enter actual competition values, raw data, or personal information.")
        api_key = st.text_input(
            "Your Gemini API key (session only)",
            type="password", key="gemini_synthetic_user_key",
            help="Use your own key; the app never exposes or uses a shared server key.",
        )
        if not api_key:
            st.markdown("[Create your Gemini API key](https://aistudio.google.com/apikey)")
else:
    st.caption(
        "External Gemini is disabled by default for synthetic demonstrations. Local aggregate queries remain active."
        if demo_mode else
        "External Gemini is disabled for official competition data pending written organizer authorization. Local reviewed SQL templates remain active."
    )

SUGGESTED_QUESTIONS = [
    "Which city has the worst night profitability?",
    "Does free delivery increase night orders?",
    "What is the night customer repeat rate?",
    "What are the major cost drivers?",
    "How many night orders are expected next week?",
]

history_key = f"chat_history_{mode_tag}"
if history_key not in st.session_state:
    st.session_state[history_key] = []


st.markdown("**Suggested Questions:**")
selected_prompt = None
with st.expander("Suggested questions", expanded=True):
    for idx, q in enumerate(SUGGESTED_QUESTIONS):
        if st.button(q, key=f"sug_{mode_tag}_{idx}", use_container_width=True):
            selected_prompt = q


user_prompt = st.chat_input("Ask a question about Zippto Night Owl data...")
active_question = selected_prompt or user_prompt

if active_question:
    local = ask_data(active_question)
    if use_ai and api_key:
        with st.spinner("Analysing the verified data..."):
            res = grounded_answer(active_question, api_key, history=st.session_state[history_key], local=local)
    else:
        res = local
    st.session_state[history_key].append(
        {
            "data_mode": mode_tag,
            "question": active_question,
            "answer": res.answer,
            "sql": res.sql_query,
            "data": res.data,
            "source_mode": res.source_mode,
            "error": res.error,
        }
    )

for i, item in enumerate(reversed(st.session_state[history_key])):
    with st.chat_message("user"):
        st.markdown(item["question"])
    with st.chat_message("assistant"):
        st.caption(f"Source: {item['source_mode']} | " + ("Synthetic demonstration, not actual results" if demo_mode else "Official dataset (local)"))
        st.markdown(item["answer"])
        if item["error"]:
            st.info(f"Note: {item['error']}")
        if item["sql"]:
            with st.expander("Executed SQL Query"):
                st.code(item["sql"], language="sql")
        if not item["data"].empty:
            st.dataframe(item["data"], use_container_width=True, hide_index=True)
            render_csv_download(item["data"], f"ask_data_result_{i}.csv", "Download Query Result CSV")
