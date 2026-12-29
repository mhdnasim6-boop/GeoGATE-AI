"""Score the RAG pipeline with DeepEval's five RAG metrics: python evaluate_deepeval.py

An LLM judge compares each question, answer, retrieved chunks and ideal answer (goldens.json).
The judge is the local Ollama model, or OpenAI if JUDGE_MODEL is set, for example JUDGE_MODEL=gpt-4.1
"""
import json
import os
import sys

os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

import chromadb
from deepeval.metrics import (AnswerRelevancyMetric, ContextualPrecisionMetric, ContextualRecallMetric,
                              ContextualRelevancyMetric, FaithfulnessMetric)
from deepeval.models import OllamaModel
from deepeval.test_case import LLMTestCase

from rag import FOLDER, LLM_MODEL, StudyIndex, answer

METRICS = {"contextual recall": ContextualRecallMetric, "contextual precision": ContextualPrecisionMetric,
           "contextual relevancy": ContextualRelevancyMetric, "faithfulness": FaithfulnessMetric,
           "answer relevancy": AnswerRelevancyMetric}


def score(case: LLMTestCase, judge) -> dict:
    """Score one question. Verdicts are kept so a person can check the judge."""
    scores = {}
    for name, metric_class in METRICS.items():
        if not case.retrieval_context and name != "answer relevancy":
            # Nothing was retrieved: retrieval scores 0, and there is nothing to be faithful to
            scores[name] = {"score": None if name == "faithfulness" else 0.0}
            continue
        metric = metric_class(model=judge, include_reason=False, async_mode=False)
        try:
            metric.measure(case, _show_indicator=False)
            scores[name] = {"score": metric.score, "verdicts": metric.verbose_logs}
        except Exception as error:
            scores[name] = {"score": None, "error": repr(error)[:300]}
    return scores


def main():
    goldens = json.loads((FOLDER / "goldens.json").read_text())["answerable"]
    if len(sys.argv) > 1:
        goldens = goldens[:int(sys.argv[1])]  # a quick trial on the first few questions
    judge = os.getenv("JUDGE_MODEL") or OllamaModel(LLM_MODEL, generation_kwargs={"num_ctx": 4096})
    index = StudyIndex(chromadb.EphemeralClient())
    index.update([FOLDER / "resources" / "sample_geology_notes.pdf"])

    cases = []
    for golden in goldens:  # all answers first, so the judge and the generator do not take turns loading
        chunks = index.search(golden["question"])
        text, _ = answer(golden["question"], chunks)
        cases.append(LLMTestCase(input=golden["question"], actual_output=text,
                                 expected_output=golden["ideal_answer"],
                                 retrieval_context=[c["text"] for c in chunks]))
    results = []
    for case in cases:
        scores = score(case, judge)
        results.append({"question": case.input, "answer": case.actual_output, "ideal_answer": case.expected_output,
                        "chunks": case.retrieval_context, "scores": scores})
        shown = ", ".join(f"{name} {s['score']:.2f}" if s["score"] is not None else f"{name} n/a"
                          for name, s in scores.items())
        print(f"{case.input}\n  {shown}", flush=True)
        (FOLDER / "deepeval_results.json").write_text(json.dumps(results, indent=2))

    print("\nAverage score")
    for name in METRICS:
        values = [r["scores"][name]["score"] for r in results if r["scores"][name]["score"] is not None]
        print(f"  {name}: {sum(values) / len(values):.2f} ({len(values)} questions)" if values else f"  {name}: n/a")


if __name__ == "__main__":
    main()
