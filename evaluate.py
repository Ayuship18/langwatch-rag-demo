"""
evaluate.py

A small offline evaluation harness for the Merlin's Magical Mail RAG
pipeline.

Runs a fixed set of question / expected-answer pairs (data/eval_questions.json)
through the full pipeline - retrieval + local Ollama generation - and scores
each generated answer against the expected answer with ROUGE-1 and ROUGE-L.

Each question still goes through rag.answer_question_untraced(), which wraps
rag.answer_question() under the hood, so every evaluation run also produces
its own LangWatch trace and shows up in the LangWatch dashboard alongside
live chat traffic. That's what makes this more than "I followed a tutorial":
retrieval quality and generation quality are both inspectable per-question,
not just eyeballed in the Streamlit UI.

Usage:
    python evaluate.py
    python evaluate.py --output results/eval_results.json --top-k 3
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, TypedDict

from rouge_score import rouge_scorer

from rag import BASE_SYSTEM_PROMPT, answer_question_untraced

EVAL_SET_PATH = Path(__file__).parent / "data" / "eval_questions.json"


class EvalCase(TypedDict):
    question: str
    expected_answer: str


def load_eval_set() -> List[EvalCase]:
    with open(EVAL_SET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def run_evaluation(top_k: int = 3) -> List[dict]:
    """Run every case in the eval set through the live RAG pipeline and
    score the generated answer against the expected answer."""
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    cases = load_eval_set()
    results = []

    for case in cases:
        response = answer_question_untraced(
            question=case["question"],
            top_k=top_k,
            system_prompt=BASE_SYSTEM_PROMPT,
        )
        scores = scorer.score(case["expected_answer"], response.answer)

        results.append(
            {
                "question": case["question"],
                "expected_answer": case["expected_answer"],
                "generated_answer": response.answer,
                "retrieved_titles": [c.title for c in response.retrieved_chunks],
                "rouge1_f": round(scores["rouge1"].fmeasure, 3),
                "rougeL_f": round(scores["rougeL"].fmeasure, 3),
            }
        )

    return results


def summarize(results: List[dict]) -> dict:
    n = len(results) or 1
    return {
        "num_questions": len(results),
        "avg_rouge1_f": round(sum(r["rouge1_f"] for r in results) / n, 3),
        "avg_rougeL_f": round(sum(r["rougeL_f"] for r in results) / n, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline with ROUGE.")
    parser.add_argument(
        "--output",
        default="eval_results.json",
        help="Where to write the detailed per-question results (JSON).",
    )
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    results = run_evaluation(top_k=args.top_k)
    summary = summarize(results)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "results": results}, f, indent=2)

    print(f"Evaluated {summary['num_questions']} questions")
    print(f"Average ROUGE-1 F1:  {summary['avg_rouge1_f']}")
    print(f"Average ROUGE-L F1:  {summary['avg_rougeL_f']}")
    print(f"Full results written to {args.output}")


if __name__ == "__main__":
    main()
