# GeoGATE AI

Ask GATE Geology questions and get answers from your own PDFs, with page numbers. If the answer is not in
your PDFs, it says so.

Built with Python, ChromaDB, BM25, Sentence Transformers, Ollama, FastAPI, DeepEval and Streamlit. It runs on your own
computer and needs no API key.

```mermaid
flowchart TD
    P([Your PDFs]) --> C[1. Split into chunks, keeping page numbers]
    C --> V[(ChromaDB: embeddings)]
    C --> K[(BM25: keywords)]
    Q([Question]) --> S1[2. Search by meaning: top 10]
    Q --> S2[2. Search by keyword: top 10]
    V --> S1
    K --> S2
    S1 --> B{3. Chunks found by both?}
    S2 --> B
    B -->|none| R([Not in your study material])
    B -->|yes| RR[4. Re-rank with RRF, keep the top 5]
    RR --> L[5. LLM answers from these chunks only]
    L --> A([Answer with pages])
    L -->|answer not in chunks| R
```

## Run it

Needs Python 3.11 or newer and [Ollama](https://ollama.com).

```bash
ollama pull qwen3:4b-instruct
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

A short sample PDF is included. Add your own in the app, or put them in `resources/`. Git ignores them.
To use another Ollama model, set `OLLAMA_MODEL`.

For the tests and evaluation, also run `pip install -r requirements-dev.txt`.

### As an API

```bash
uvicorn api:app
curl localhost:8000/ask -H "Content-Type: application/json" -d '{"question": "What is an isograd?"}'
```

It returns the answer and its sources, with book and page. `GET /health` shows that it is running, and
http://localhost:8000/docs lists everything. There is no login, so do not open it to the internet as it is.

## Files

| File | What it does |
|---|---|
| `rag.py` | The whole pipeline: read, chunk, search, re-rank, answer |
| `app.py` | The chat screen |
| `api.py` | The same pipeline as a web API |
| `evaluate.py` | Measures search, answers and refusals |
| `goldens.json` | The test questions, with pages and ideal answers |
| `evaluate_deepeval.py` | Scores the pipeline on five RAG metrics |
| `test_rag.py`, `test_api.py` | Quick tests that need no LLM |

## Design choices

- **Two searches, and only the common chunks are kept.** Meaning search always returns something, even for an
  unrelated question. Requiring a keyword match as well filters out most of that.
- **The common chunks are re-ranked with Reciprocal Rank Fusion (RRF).** Each search gives a chunk
  `1 / (60 + its position)`, and the two are added. It needs no extra model, and every position can be checked by hand.
- **Two chances to refuse.** If no chunk is common, the LLM is never called. If the chunks do not hold the
  answer, the prompt tells the LLM to say so.
- **Sources come from the app, not the LLM.** The LLM only writes excerpt numbers like [1]. The app matches them to
  the book and page.
- **Follow-up questions are rewritten first**, so "how does it form?" can be searched.

## Results

`python evaluate.py`, with `qwen3:4b-instruct`, on the sample notes (24 pages, one topic each):

| Check | Result |
|---|---|
| Right page among the chunks sent to the LLM | 24/24 |
| Answered, citing the right page | 24/24 |
| Refused when the answer is not in the notes | 10/10 (5 by search, 5 by the LLM) |

| Search method | Right page found |
|---|---|
| Meaning only, top 5 | 23/24 |
| Keyword only, top 5 | 24/24 |
| Common to both, in meaning order, up to 5 | 23/24 |
| Common to both, re-ranked, up to 5 | 24/24, with 2.8 chunks on average |

`python evaluate_deepeval.py` scores the same 24 questions with DeepEval:

| Metric | Score | What it asks |
|---|---|---|
| Contextual recall | 0.98 | Do the chunks hold everything in the ideal answer? |
| Contextual precision | 0.97 | Are the useful chunks ranked first? |
| Contextual relevancy | 0.48 | How much of the retrieved text is about the question? |
| Faithfulness | 0.99 | Does the answer avoid contradicting the chunks? |
| Answer relevancy | 0.94 | Does the answer stay on the question? |

The judge was the same local model that writes the answers, so its verdicts on low scores were also checked by
hand. DeepEval gave 0.99 for contextual precision. It is shown as 0.97 because the judge marked one unrelated chunk
as useful. Contextual relevancy is low because a chunk covers a whole topic and a question needs about one sentence.
After re-ranking was added, only the 3 questions whose chunks changed were scored again.

One run, December 2026. The sample notes and questions were written for this project and are small, so
expect lower scores on real textbooks. RRF was chosen after seeing results on these same questions. "Citing the right page" does not check every word of the answer.

## Limits

- A chunk that only one search finds is dropped. A question worded very differently from the book can be missed.
- Scanned PDFs need OCR first. The app flags them.
- Tables, diagrams and equations are not understood.
- The LLM can still make mistakes, so check the page.
