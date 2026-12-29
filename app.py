"""Start with: streamlit run app.py"""
import logging
from pathlib import Path

import streamlit as st

from rag import FOLDER, LLM_MODEL, StudyIndex, answer, standalone_question

RESOURCES = FOLDER / "resources"

st.set_page_config(page_title="GeoGATE AI", page_icon="🌍")


@st.cache_resource(show_spinner="Reading your PDFs. The first time can take a few minutes…")
def get_index() -> StudyIndex:
    index = StudyIndex()
    index.update(sorted(RESOURCES.glob("*.pdf")))
    return index


def show(message: dict) -> None:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        for source in message.get("sources", []):
            with st.expander(f"[{source['number']}] {source['book']}, page {source['page']}"):
                st.text(source["text"])


st.title("🌍 GeoGATE AI")
st.caption("Answers GATE Geology questions from your own PDFs, with page numbers.")
index = get_index()

with st.sidebar:
    with st.form("upload", clear_on_submit=True):
        files = st.file_uploader("Add PDFs", type="pdf", accept_multiple_files=True)
        if st.form_submit_button("Add to study material") and files:
            for file in files:
                (RESOURCES / Path(file.name).name).write_bytes(file.getvalue())
            get_index.clear()
            st.rerun()
    st.caption("Study material")
    books = {c["book"] for c in index.chunks.values()}
    for pdf in sorted(RESOURCES.glob("*.pdf")):
        st.write(pdf.name if pdf.name in books else f"⚠️ {pdf.name}: no text found. It may be scanned or damaged.")
    if st.button("New chat"):
        st.session_state.messages = []

messages = st.session_state.setdefault("messages", [])
for message in messages:
    show(message)

if question := st.chat_input("Ask a geology question"):
    show({"role": "user", "content": question})
    try:
        with st.spinner("Searching your study material…"):
            search_question = standalone_question(question, messages)
            text, sources = answer(search_question, index.search(search_question))
    except Exception:
        logging.exception("Answer failed")
        st.error(f"The AI model did not respond. Check that Ollama is running and `{LLM_MODEL}` is installed.")
        st.stop()
    reply = {"role": "assistant", "content": text, "sources": sources}
    messages += [{"role": "user", "content": question}, reply]
    show(reply)
