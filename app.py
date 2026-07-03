"""
FundGPT — Streamlit chat UI over the RAG engine.

Run:  streamlit run app.py
Set ANTHROPIC_API_KEY for synthesized answers; without it the app runs in
extractive mode (returns the most relevant factsheet passages).
"""

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).parent / "src"))
from rag import RagEngine  # noqa: E402

st.set_page_config(page_title="FundGPT", page_icon="📊", layout="wide")


@st.cache_resource
def get_engine() -> RagEngine:
    return RagEngine()


engine = get_engine()

st.title("📊 FundGPT")
st.caption(
    f"Ask questions about {len({c.fund_id for c in engine.chunks})} Indian mutual "
    f"fund factsheets · retrieval: TF-IDF over {len(engine.chunks)} section chunks · "
    + ("answers: Claude (claude-opus-4-8) with citations"
       if engine.generative else
       "answers: structured engine over parsed factsheet data — "
       "comparisons, rankings, and direct lookups, cited by AMFI code")
)

with st.sidebar:
    st.header("Try asking")
    EXAMPLES = [
        "Which fund has the lowest expense ratio?",
        "Compare SBI Bluechip Regular vs Direct plan costs",
        "What are the top holdings of Nippon India Small Cap Fund?",
        "What is the Sharpe ratio of ICICI Pru Value Discovery Fund?",
        "Which small cap funds are in the corpus?",
    ]
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["pending"] = ex
    st.divider()
    st.markdown(
        "Factsheets are generated from the companion "
        "**mutual_fund_analytics** MySQL warehouse. "
        "Factual lookup only — not investment advice."
    )

if "history" not in st.session_state:
    st.session_state["history"] = []

for turn in st.session_state["history"]:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])

question = st.chat_input("Ask about any fund…")
if not question and "pending" in st.session_state:
    question = st.session_state.pop("pending")

if question:
    st.session_state["history"].append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching factsheets…"):
            result = engine.answer(question)
        st.markdown(result["answer"])
        if result["sources"]:
            with st.expander("Retrieved sources"):
                for s in result["sources"]:
                    st.markdown(f"- `{s['score']:.3f}` {s['label']}")

    st.session_state["history"].append(
        {"role": "assistant", "content": result["answer"]})
