"""Quick tests that need no LLM: pytest"""
import chromadb
import pymupdf
import pytest

import rag


def make_pdf(path, pages):
    with pymupdf.open() as pdf:
        for text in pages:
            pdf.new_page().insert_text((50, 80), text)
        pdf.save(path)
    return path


@pytest.fixture
def index():
    client = chromadb.EphemeralClient()
    for collection in client.list_collections():
        client.delete_collection(collection.name)
    return rag.StudyIndex(client)


@pytest.fixture
def fake_llm(monkeypatch):
    """Replace the LLM with fixed replies and record its prompts."""
    prompts, replies = [], []
    monkeypatch.setattr(rag, "call_llm", lambda prompt: prompts.append(prompt) or replies.pop(0))
    return prompts, replies


CHUNKS = [{"text": "Basalt is dark.", "book": "a.pdf", "page": 3}, {"text": "Granite is pale.", "book": "a.pdf", "page": 9}]


def test_chunks_remember_book_and_page(tmp_path):
    chunks = rag.read_pdf(make_pdf(tmp_path / "rocks.pdf", ["Granite is coarse.", "Basalt is fine."]))
    assert [(c["book"], c["page"]) for c in chunks] == [("rocks.pdf", 1), ("rocks.pdf", 2)]


def test_only_chunks_found_by_both_searches_are_kept(index, monkeypatch):
    index.chunks = {id_: {"text": id_} for id_ in "abcd"}
    monkeypatch.setattr(index, "search_by_meaning", lambda q: ["c", "a", "b"])
    monkeypatch.setattr(index, "search_by_keyword", lambda q: ["d", "b", "c"])
    assert [c["text"] for c in index.search("anything")] == ["c", "b"]


def test_reranker_rewards_a_high_place_in_both_searches():
    # b is 2nd and 1st. a is 1st and 5th. c is 3rd and 3rd. The other two were found by one search only.
    assert rag.rerank(["a", "b", "c", "only meaning"], ["b", "only keyword", "c", "x", "a"]) == ["b", "a", "c"]


def test_better_keyword_match_comes_first(index):
    index.chunks = {"weak": 0, "strong": 0, "x": 0, "y": 0, "z": 0}
    texts = ["ophiolite among many other unrelated rocks rivers lakes hills", "ophiolite obduction", "sand", "mud", "silt"]
    index.bm25 = rag.BM25Okapi([rag.words(t) for t in texts])
    assert index.search_by_keyword("ophiolite obduction") == ["strong", "weak"]


def test_unrelated_question_is_refused_without_the_llm(index, tmp_path, fake_llm):
    index.update([make_pdf(tmp_path / "rocks.pdf", ["Granite is coarse.", "Basalt is fine.", "Shale is soft."])])
    chunks = index.search("Who won the football world cup?")
    assert chunks == []
    assert rag.answer("Who won the football world cup?", chunks) == (rag.NOT_FOUND, [])
    assert fake_llm[0] == []


def test_changed_and_removed_pdfs(index, tmp_path):
    a, b = make_pdf(tmp_path / "a.pdf", ["Granite"]), make_pdf(tmp_path / "b.pdf", ["Basalt"])
    index.update([a, b])
    index.update([a, b])  # nothing is added twice
    assert len(index.chunks) == 2
    index.update([make_pdf(tmp_path / "a.pdf", ["Marble"])])
    assert [c["text"].strip() for c in index.chunks.values()] == ["Marble"]
    index.update([])
    assert index.search("Marble") == []


def test_damaged_pdf_does_not_stop_the_others(index, tmp_path):
    bad = tmp_path / "bad.pdf"
    bad.write_bytes(b"not a pdf")
    index.update([bad, make_pdf(tmp_path / "good.pdf", ["Granite"])])
    assert {c["book"] for c in index.chunks.values()} == {"good.pdf"}


def test_only_cited_sources_are_shown(fake_llm):
    fake_llm[1].append("Granite is pale [2]. Ignore [7].")
    text, sources = rag.answer("What colour is granite?", CHUNKS)
    assert [(s["number"], s["page"]) for s in sources] == [(2, 9)]


def test_llm_can_refuse(fake_llm):
    fake_llm[1].append(rag.NOT_FOUND)
    assert rag.answer("What is chert?", CHUNKS) == (rag.NOT_FOUND, [])


def test_follow_up_is_rewritten_only_when_there_is_history(fake_llm):
    assert rag.standalone_question("What is basalt?", []) == "What is basalt?"
    fake_llm[1].append("How does basalt form?")
    history = [{"role": "user", "content": "What is basalt?"}]
    assert rag.standalone_question("How does it form?", history) == "How does basalt form?"
    assert "What is basalt?" in fake_llm[0][0]
