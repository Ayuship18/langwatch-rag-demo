"""
rag.py

The core Retrieval-Augmented Generation pipeline for Merlin's Magical Mail.

Responsibilities:
    1. Retrieve the top-k most relevant knowledge base articles for a
       customer question using the FAISS-backed VectorStore.
    2. Assemble a prompt that injects the retrieved context.
    3. Call a locally running Ollama model (llama3.2) to generate an answer.
    4. Instrument the entire flow with LangWatch tracing so every request,
       its retrieved context, and the generated response show up in the
       LangWatch dashboard.

This module intentionally keeps the RAG logic simple (load -> embed ->
retrieve -> inject -> generate) so that the LangWatch tracing, experiments,
and ROUGE evaluation pieces of the demo stay front and center.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

import ollama

import langwatch
from langwatch.types import RAGChunk

from vector_store import RetrievedChunk, get_vector_store

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2")
DEFAULT_TOP_K = 3

FALLBACK_MESSAGE = "I couldn't find that information in our magical handbook."

# The base production system prompt used by the live Streamlit chat app.
BASE_SYSTEM_PROMPT = """You are a customer support employee at Merlin's Magical Mail.

Only answer from the supplied context.
Never invent company policies.
If the answer is missing say
'I couldn't find that information in our magical handbook.'"""

# ---------------------------------------------------------------------------
# Prompt Experiment: two candidate system prompts for LangWatch Experiments
# ---------------------------------------------------------------------------

# Prompt A: Very concise.
SYSTEM_PROMPT_A = """You are a Merlin's Magical Mail support assistant.
Answer ONLY using the provided context. Be brief and direct - one to two sentences.
Never invent policies. If the context does not contain the answer, reply exactly:
"I couldn't find that information in our magical handbook."."""

# Prompt B: Friendly, quotes company policy, explains reasoning.
SYSTEM_PROMPT_B = """You are a warm, helpful customer support employee at Merlin's Magical Mail,
a magical logistics company serving the wizarding realm.

When answering, ONLY rely on the context provided to you below - never invent or
guess at a company policy that isn't in the context. Explain your reasoning briefly,
and where useful, reference the relevant policy so the customer understands why.
Keep a friendly, reassuring tone, as if speaking to a valued customer at the counter.

If the provided context does not contain the answer, say exactly:
"I couldn't find that information in our magical handbook."
Do not apologize excessively or make up an alternative answer."""

PROMPT_VARIANTS = {
    "prompt_a_concise": SYSTEM_PROMPT_A,
    "prompt_b_friendly": SYSTEM_PROMPT_B,
}


@dataclass
class RagResponse:
    """The full result of a single RAG query, used by both the Streamlit
    app (for sidebar debugging) and the evaluation scripts."""

    answer: str
    retrieved_chunks: List[RetrievedChunk] = field(default_factory=list)
    full_prompt: str = ""
    system_prompt: str = ""
    model: str = OLLAMA_MODEL


def build_context_block(chunks: List[RetrievedChunk]) -> str:
    """Turn retrieved chunks into a numbered context block for the prompt."""
    if not chunks:
        return "No relevant context was found in the knowledge base."

    lines = []
    for i, chunk in enumerate(chunks, start=1):
        lines.append(f"[{i}] {chunk.title}\n{chunk.text}")
    return "\n\n".join(lines)


def build_user_prompt(question: str, chunks: List[RetrievedChunk]) -> str:
    """Assemble the final user-turn prompt with retrieved context injected."""
    context_block = build_context_block(chunks)
    return (
        "Context from the Merlin's Magical Mail knowledge base:\n"
        "-----------------------------------------------------\n"
        f"{context_block}\n"
        "-----------------------------------------------------\n\n"
        f"Customer question: {question}\n\n"
        "Answer the customer using only the context above."
    )


@langwatch.trace(name="merlins_mail_rag_query")
def answer_question(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    system_prompt: Optional[str] = None,
    model: str = OLLAMA_MODEL,
) -> RagResponse:
    """
    Run the full RAG pipeline for a single customer question:
    retrieve -> build prompt -> generate -> return structured response.

    Every call is wrapped in a LangWatch trace (via the decorator) and
    contains two nested spans: one "rag" span for retrieval and one "llm"
    span for the Ollama generation call, so the full pipeline is visible
    in the LangWatch dashboard.
    """
    system_prompt = system_prompt or BASE_SYSTEM_PROMPT

    trace = langwatch.get_current_trace()
    if trace is not None:
        trace.update(metadata={"model": model, "top_k": top_k})

    # ---- Retrieval span ---------------------------------------------------
    with langwatch.span(name="RetrieveKnowledgeBaseChunks", type="rag") as rag_span:
        store = get_vector_store()
        retrieved_chunks = store.search(question, top_k=top_k)

        rag_span.update(
            input=question,
            contexts=[
                RAGChunk(
                    document_id=chunk.title,
                    chunk_id=str(i),
                    content=chunk.text,
                )
                for i, chunk in enumerate(retrieved_chunks)
            ],
            output=[
                {"title": c.title, "score": c.score} for c in retrieved_chunks
            ],
        )

    user_prompt = build_user_prompt(question, retrieved_chunks)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    # ---- Generation span ----------------------------------------------------
    with langwatch.span(name="OllamaGenerate", type="llm", model=model, input=messages) as llm_span:
        response = ollama.chat(model=model, messages=messages)
        answer_text = response["message"]["content"].strip()
        llm_span.update(output=answer_text)

    if trace is not None:
        trace.update(output=answer_text)

    return RagResponse(
        answer=answer_text,
        retrieved_chunks=retrieved_chunks,
        full_prompt=f"[SYSTEM]\n{system_prompt}\n\n[USER]\n{user_prompt}",
        system_prompt=system_prompt,
        model=model,
    )


def answer_question_untraced(
    question: str,
    top_k: int = DEFAULT_TOP_K,
    system_prompt: Optional[str] = None,
    model: str = OLLAMA_MODEL,
) -> RagResponse:
    """
    A thin convenience wrapper identical to answer_question, kept as a
    separate name for call sites (like bulk ROUGE evaluation) that want to
    be explicit that each call still produces its own LangWatch trace.
    """
    return answer_question(
        question=question, top_k=top_k, system_prompt=system_prompt, model=model
    )