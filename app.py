import json
from pathlib import Path

import numpy as np
import streamlit as st

from mock_llm import FALLBACK, REFUSAL, hash_embed, mock_answer
from rag import build_chunks, make_prompt
from guards import guard

ROOT = Path(__file__).resolve().parent
CHOICE_FILE = ROOT / "outputs" / "rag_choice.json"


@st.cache_resource
def load_resources():
    with CHOICE_FILE.open(encoding="utf-8") as f:
        config = json.load(f)

    chunks = build_chunks(config["strategy"])
    vectors = np.vstack([hash_embed(chunk["text"]) for chunk in chunks])

    return config, chunks, vectors


def get_answer(question, config, chunks, vectors):
    question_vector = hash_embed(question)
    similarities = vectors @ question_vector

    ranking = np.argsort(-similarities, kind="stable")
    selected = [
        {
            **chunks[int(index)],
            "similarity": float(similarities[index]),
        }
        for index in ranking[:config["k"]]
    ]

    if not selected or selected[0]["similarity"] < config["threshold"]:
        return FALLBACK

    return mock_answer(make_prompt(question, selected))


st.title("Telecom Customer Care Desk")

config, chunks, vectors = load_resources()

if "history" not in st.session_state:
    st.session_state.history = []

question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)

    if decision != "allow":
        outcome = f"Blocked: {decision}"
        st.warning(outcome)
    else:
        answer = get_answer(question, config, chunks, vectors)

        if answer in (FALLBACK, REFUSAL):
            outcome = answer
            st.error(answer)
        else:
            outcome = answer
            st.success(answer)

    st.session_state.history.append({
        "question": question,
        "outcome": outcome,
    })

st.sidebar.title("Question History")

for item in st.session_state.history:
    st.sidebar.markdown(f"**Question:** {item['question']}")
    st.sidebar.markdown(f"**Outcome:** {item['outcome']}")
    st.sidebar.divider()
