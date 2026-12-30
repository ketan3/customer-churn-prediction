"""Session-local assistant. No automatic requests to language models."""
from hashlib import sha256
import httpx
import streamlit as st
from .assistant import (CLOUD, LOCAL, MODES, OFFLINE, account_notes, answer,
                        cloud_ready, generate, summary)


def writing(mode, evidence, provider):
    key = (mode, evidence, provider)
    label = "Generate with " + provider if provider != CLOUD else "Send displayed text to cloud and draft"
    if provider != OFFLINE and st.button(label, key="write_assistant"):
        st.session_state.pop("assistant_result", None)
        try:
            with st.spinner("Preparing a draft…"):
                st.session_state.assistant_result = (key, generate(mode, evidence, provider))
        except (ValueError, httpx.HTTPError):
            st.warning("No complete AI reply. The offline result is still available above.")
    prior, result = st.session_state.get("assistant_result", (None, None))
    if key == prior:
        st.caption("AI draft · Verify figures and wording before use.")
        st.text(result)
    text = result if key == prior else evidence
    st.download_button("Download text", text, "retention-note.txt", "text/plain", key="export_note")


def chat(batch):
    st.caption("Questions use the entire scored batch. The budget and contact cost use the same currency.")
    a, b = st.columns(2)
    budget = a.number_input("Outreach budget", 0., 1e12, 50000., key="chat_budget")
    cost = b.number_input("Cost per account", 0., 1e9, 10., key="chat_cost")
    identity = (sha256(batch.to_csv(index=False).encode()).hexdigest(), budget, cost)
    if st.session_state.get("chat_context") != identity:
        st.session_state.chat_context = identity
        st.session_state.chat_log = []
    st.caption("Try “Who should I contact first?”, “Which contract has the highest risk?” "
               "or “How many accounts are flagged?”")
    with st.form("batch_question", clear_on_submit=True):
        question = st.text_input("Ask about the batch", max_chars=240, placeholder="Budget or risk question",
                                 key="batch_question_text")
        submit = st.form_submit_button("Ask")
    if st.button("Clear conversation"):
        st.session_state.chat_log = []
    if submit and question.strip():
        reply = answer(batch, question, budget, cost)
        st.session_state.chat_log = (st.session_state.chat_log + [(question, reply)])[-8:]
    for question, reply in st.session_state.chat_log:
        with st.chat_message("user"):
            st.text(question)
        with st.chat_message("assistant"):
            st.text(reply or "I can compare contracts, summarize scores, identify the highest risk "
                    "or prioritize flagged accounts within a budget. Try one of those questions.")
    return st.session_state.chat_log[-1][1] if st.session_state.chat_log else None


def assistant(row, result, batch, demo):
    st.subheader("Retention assistant")
    st.caption("Review sample accounts only. No emails or customer messages are sent.")
    a, b = st.columns([2, 1])
    mode = a.radio("Task", MODES, horizontal=True, key="assistant_mode")
    options = [OFFLINE, LOCAL] + ([CLOUD] if cloud_ready() else [])
    provider = b.selectbox("Writing mode", options, key="assistant_provider")
    if provider == CLOUD:
        st.warning("The cloud button sends the displayed source text to the configured provider. "
                   "Only use synthetic data. Questions and raw CSV files stay here.")
    elif provider == LOCAL:
        st.caption("Uses Qwen 3 4B on the dashboard server. The first reply may take up to three minutes.")
    else:
        st.caption("Offline mode uses calculations and templates. Choose Local Qwen for an AI rewrite.")
    if mode in MODES[:4]:
        st.markdown("**Source · Customer review**")
        if not result["review"] and mode in MODES[2:4]:
            st.info("Below threshold. This is a sample service check-in only.")
        evidence = account_notes(row, result)[mode]
    else:
        if batch is None:
            st.info("Fix the CSV in Batch & ROI to continue.")
            return
        st.markdown("**Source · " + ("Three sample plans" if demo else f"Uploaded batch of {len(batch):,}") + "**")
        evidence = summary(batch) if mode == MODES[4] else chat(batch)
    if evidence:
        if mode != MODES[5]:
            with st.container(border=True):
                st.text(evidence)
        else:
            st.caption("Optional rewrite uses only the most recent calculated answer.")
        writing(mode, evidence, provider)
