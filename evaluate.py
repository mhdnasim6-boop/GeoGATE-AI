"""Measure the RAG pipeline on the sample notes: python evaluate.py

Search check: is the page with the answer among the chunks passed to the LLM?
Refusal check: does the app refuse questions that the notes do not answer?
"""
import json

import chromadb

from rag import FOLDER, MAX_CHUNKS, NOT_FOUND, StudyIndex, answer

GOLDENS = json.loads((FOLDER / "goldens.json").read_text())
ANSWERABLE = [(g["question"], g["page"]) for g in GOLDENS["answerable"]]
# The first five are off topic. The last five are geology that the notes do not cover.
NOT_IN_NOTES = GOLDENS["not_in_notes"]


def main():
    index = StudyIndex(chromadb.EphemeralClient())
    index.update([FOLDER / "resources" / "sample_geology_notes.pdf"])

    print(f"Search check, top {MAX_CHUNKS} chunks")
    pages = {id_: chunk["page"] for id_, chunk in index.chunks.items()}
    found = {"meaning only": 0, "keyword only": 0, "common to both": 0}
    chunks_sent = 0
    for question, page in ANSWERABLE:
        common = index.search(question)
        chunks_sent += len(common)
        found["meaning only"] += page in [pages[i] for i in index.search_by_meaning(question)[:MAX_CHUNKS]]
        found["keyword only"] += page in [pages[i] for i in index.search_by_keyword(question)[:MAX_CHUNKS]]
        if page in [c["page"] for c in common]:
            found["common to both"] += 1
        else:
            print(f"  missed page {page}: {question}")
    for name, count in found.items():
        print(f"  {name}: {count}/{len(ANSWERABLE)}")
    print(f"  average chunks sent to the LLM: {chunks_sent / len(ANSWERABLE):.1f}")

    print("\nAnswer check, with the LLM")
    answered = cited = 0
    for question, page in ANSWERABLE:
        text, sources = answer(question, index.search(question))
        answered += text != NOT_FOUND
        right_page = page in [s["page"] for s in sources]
        cited += right_page
        if not right_page:
            print(f"  right page not cited: {question} -> {text[:100]!r}", flush=True)
    by_search = by_llm = 0
    for question in NOT_IN_NOTES:
        chunks = index.search(question)
        text, _ = answer(question, chunks)
        by_search += not chunks
        by_llm += bool(chunks) and text == NOT_FOUND
        if text != NOT_FOUND:
            print(f"  should have refused: {question} -> {text[:100]!r}", flush=True)
    print(f"  answered: {answered}/{len(ANSWERABLE)}, citing the right page: {cited}/{len(ANSWERABLE)}")
    print(f"  refused when not in the notes: {by_search + by_llm}/{len(NOT_IN_NOTES)} "
          f"({by_search} by search, {by_llm} by the LLM)")


if __name__ == "__main__":
    main()
