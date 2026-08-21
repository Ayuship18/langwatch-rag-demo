"""
app.py

Streamlit front-end for the Merlin's Magical Mail wizard customer support
chatbot. This app demonstrates a simple RAG pipeline (see rag.py and
vector_store.py) fully instrumented with LangWatch tracing.

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

import langwatch
from rag import BASE_SYSTEM_PROMPT, answer_question
from vector_store import get_vector_store

load_dotenv()

# ---------------------------------------------------------------------------
# LangWatch setup - runs once per process.
# ---------------------------------------------------------------------------
langwatch.setup(api_key=os.environ.get("LANGWATCH_API_KEY"))

# ---------------------------------------------------------------------------
# Streamlit page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Merlin's Magical Mail",
    page_icon="✨",
    layout="wide",
)

CUSTOM_CSS = """
<style>
.main-title {
    font-size: 2.4rem;
    font-weight: 700;
    margin-bottom: 0;
}
.subtitle {
    font-size: 1.1rem;
    color: #6b5b95;
    margin-top: 0;
    margin-bottom: 1.2rem;
}
.tagline {
    font-style: italic;
    color: #888;
    margin-bottom: 1.5rem;
}
.context-card {
    background-color: rgba(107, 91, 149, 0.08);
    border-left: 4px solid #6b5b95;
    padding: 0.6rem 0.9rem;
    border-radius: 6px;
    margin-bottom: 0.6rem;
}
.score-badge {
    display: inline-block;
    background-color: #6b5b95;
    color: white;
    border-radius: 12px;
    padding: 0.05rem 0.6rem;
    font-size: 0.8rem;
    margin-left: 0.4rem;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

st.markdown('<p class="main-title">✨ Merlin\'s Magical Mail</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">Wizard Customer Support</p>', unsafe_allow_html=True)
st.markdown(
    '<p class="tagline">"Fast, Reliable Owl &amp; Broomstick Delivery Across the Wizarding Realm"</p>',
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading the magical handbook...")
def load_store():
    return get_vector_store()


store = load_store()

# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []  # list of {"role": ..., "content": ...}

if "last_retrieved_chunks" not in st.session_state:
    st.session_state.last_retrieved_chunks = []

if "last_prompt" not in st.session_state:
    st.session_state.last_prompt = ""

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🔎 Retrieval Debug Panel")
    st.caption(f"Knowledge base loaded: {store.num_articles} articles")

    top_k = st.slider("Chunks to retrieve (top_k)", min_value=1, max_value=5, value=3)

    st.divider()
    st.subheader("Retrieved Documents")
    if st.session_state.last_retrieved_chunks:
        for chunk in st.session_state.last_retrieved_chunks:
            st.markdown(
                f'<div class="context-card"><b>{chunk.title}</b> '
                f'<span class="score-badge">score: {chunk.score:.3f}</span>'
                f"<br/><small>{chunk.text}</small></div>",
                unsafe_allow_html=True,
            )
    else:
        st.info("Ask a question to see retrieved documents here.")

    st.divider()
    st.subheader("Prompt Sent to Model")
    if st.session_state.last_prompt:
        with st.expander("View full prompt", expanded=False):
            st.code(st.session_state.last_prompt, language="text")
    else:
        st.info("The full system + user prompt will appear here after you ask a question.")

    st.divider()
    langwatch_key_set = bool(os.environ.get("LANGWATCH_API_KEY"))
    if langwatch_key_set:
        st.success("LangWatch tracing: connected")
    else:
        st.warning("LangWatch tracing: LANGWATCH_API_KEY not set (traces won't upload)")

# ---------------------------------------------------------------------------
# Chat history rendering
# ---------------------------------------------------------------------------
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
user_question = st.chat_input("Ask about shipping dragon eggs, refunds, insurance...")

if user_question:
    st.session_state.chat_history.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Consulting the magical handbook..."):
            result = answer_question(
                question=user_question,
                top_k=top_k,
                system_prompt=BASE_SYSTEM_PROMPT,
            )
        st.markdown(result.answer)

    st.session_state.chat_history.append({"role": "assistant", "content": result.answer})
    st.session_state.last_retrieved_chunks = result.retrieved_chunks
    st.session_state.last_prompt = result.full_prompt

    st.rerun()