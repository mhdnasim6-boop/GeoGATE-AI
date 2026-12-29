"""The whole RAG pipeline: read PDFs, find the right chunks, answer from them."""
import hashlib
import logging
import os
import re
from pathlib import Path

import chromadb
import ollama
import pymupdf
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

FOLDER = Path(__file__).parent
LLM_MODEL = os.getenv("OLLAMA_MODEL", "qwen3:4b-instruct")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
CANDIDATES = 10  # how many chunks each search returns
MAX_CHUNKS = 5   # how many common chunks the LLM reads
RRF_K = 60       # the usual constant in Reciprocal Rank Fusion
NOT_FOUND = "I couldn't find this in your study material."
STOPWORDS = set("a an and are as at be by can did do does for from has have how in is it its of on or "
                "that the their this to was were what when where which who why will with".split())

PROMPT = """Answer the question using only the numbered excerpts below. Do not use outside knowledge.
After each fact, cite its excerpt number, like [1].
If the excerpts do not contain the answer, reply with exactly: {not_found}

Excerpts:
{excerpts}

Question: {question}"""

REWRITE_PROMPT = """Rewrite the last question so it makes sense without the conversation.
If it already does, return it unchanged. Reply with the question only.

Conversation:
{history}

Last question: {question}"""


def words(text: str) -> list[str]:
    """Split text into lowercase words for keyword search, without words like 'the'."""
    return [w for w in re.findall(r"\w+", text.lower()) if w not in STOPWORDS]


def read_pdf(path: Path) -> list[dict]:
    """Split a PDF into chunks that remember their book and page."""
    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)
    with pymupdf.open(path) as pdf:
        return [{"text": text, "book": path.name, "page": number}
                for number, page in enumerate(pdf, start=1)
                for text in splitter.split_text(page.get_text())]


class StudyIndex:
    """Holds the chunks for both searches."""

    def __init__(self, client=None):
        client = client or chromadb.PersistentClient(str(FOLDER / "chroma_db"))
        self.collection = client.get_or_create_collection(
            "study_material", embedding_function=SentenceTransformerEmbeddingFunction(EMBEDDING_MODEL))
        self.load_keywords()

    def update(self, pdfs: list[Path]) -> None:
        """Index new or changed PDFs, and forget the ones that are gone."""
        saved = {m["file_id"] for m in self.collection.get()["metadatas"]}
        current = {hashlib.sha256(p.name.encode() + p.read_bytes()).hexdigest(): p for p in pdfs}
        for file_id in saved - current.keys():
            self.collection.delete(where={"file_id": file_id})
        for file_id in current.keys() - saved:
            try:
                chunks = read_pdf(current[file_id])
            except Exception:  # one damaged PDF should not stop the others
                logging.exception("Could not read %s", current[file_id].name)
                continue
            for start in range(0, len(chunks), 100):
                batch = chunks[start:start + 100]
                self.collection.add(
                    ids=[f"{file_id}-{start + i}" for i in range(len(batch))],
                    documents=[c["text"] for c in batch],
                    metadatas=[{"book": c["book"], "page": c["page"], "file_id": file_id} for c in batch])
        self.load_keywords()

    def load_keywords(self) -> None:
        saved = self.collection.get()
        self.chunks = {id_: {"text": text, "book": m["book"], "page": m["page"]}
                       for id_, text, m in zip(saved["ids"], saved["documents"], saved["metadatas"])}
        self.bm25 = BM25Okapi([words(c["text"]) for c in self.chunks.values()]) if self.chunks else None

    def search_by_meaning(self, question: str) -> list[str]:
        """Ids of the chunks whose embeddings are closest to the question, best first."""
        return self.collection.query(query_texts=[question], n_results=CANDIDATES)["ids"][0]

    def search_by_keyword(self, question: str) -> list[str]:
        """Ids of the chunks with the best BM25 scores, best first. No shared word means no match."""
        scores = self.bm25.get_scores(words(question))
        ranked = sorted(zip(scores, self.chunks), reverse=True)[:CANDIDATES]
        return [id_ for score, id_ in ranked if score > 0]

    def search(self, question: str) -> list[dict]:
        """Keep only the chunks that both searches found, and put the best ones first."""
        if not self.chunks:
            return []
        best = rerank(self.search_by_meaning(question), self.search_by_keyword(question))
        return [self.chunks[id_] for id_ in best[:MAX_CHUNKS]]


def rerank(by_meaning: list[str], by_keyword: list[str]) -> list[str]:
    """Order the common chunks with Reciprocal Rank Fusion (RRF).

    Each search gives a chunk 1 / (60 + its position), and the two are added. Highest score first.
    So a chunk near the top of either list does well, and one near the top of both does best.
    """
    def score(id_):
        return 1 / (RRF_K + by_meaning.index(id_) + 1) + 1 / (RRF_K + by_keyword.index(id_) + 1)

    common = [id_ for id_ in by_meaning if id_ in by_keyword]
    return sorted(common, key=score, reverse=True)


def call_llm(prompt: str) -> str:
    reply = ollama.chat(LLM_MODEL, messages=[{"role": "user", "content": prompt}], options={"temperature": 0})
    return reply.message.content.strip()


def standalone_question(question: str, history: list[dict]) -> str:
    """Turn a follow-up like 'how does it form?' into a question that can be searched."""
    if not history:
        return question
    recent = "\n".join(f"{m['role']}: {m['content']}" for m in history[-4:])
    return call_llm(REWRITE_PROMPT.format(history=recent, question=question)) or question


def answer(question: str, chunks: list[dict]) -> tuple[str, list[dict]]:
    """Return the answer and its sources. With no chunks, refuse without calling the LLM."""
    if not chunks:
        return NOT_FOUND, []
    excerpts = "\n\n".join(f"[{i}] {c['text']}" for i, c in enumerate(chunks, start=1))
    text = call_llm(PROMPT.format(not_found=NOT_FOUND, excerpts=excerpts, question=question))
    if NOT_FOUND in text.replace("’", "'"):
        return NOT_FOUND, []
    cited = {int(n) for group in re.findall(r"\[([\d, ]+)\]", text) for n in re.findall(r"\d+", group)}
    return text, [{**c, "number": i} for i, c in enumerate(chunks, start=1) if i in cited]
