# Merlin's Magical Mail — Local RAG Support Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers customer support
questions for a fictional magical logistics company, using a fully local
stack: local embeddings (sentence-transformers), a local FAISS vector index,
and a locally-running LLM (Ollama). The entire pipeline is instrumented with
[LangWatch](https://langwatch.ai) so every retrieval and generation step is
traceable, and includes a small offline evaluation harness that scores
generated answers with ROUGE.

## Why I built this

I wanted to go past "call an LLM API and print the answer" and actually
build the pieces underneath a RAG system: chunk/retrieve, inject context
into a prompt, generate locally with Ollama, and then make the whole thing
observable and measurable rather than just eyeballing outputs. This project
was also a way to practice thinking about a RAG pipeline the way you'd have
to in a real support-automation setting — where a wrong or hallucinated
answer is a real cost, not just a quirky demo.

## What it does

1. A customer asks a question in the Streamlit chat UI (e.g. "Can I ship a
   dragon egg with a regular owl?").
2. The question is embedded locally and matched against a small knowledge
   base of support articles using a FAISS similarity index.
3. The top-k retrieved articles are injected into a prompt template.
4. The prompt is sent to a locally running Ollama model (`llama3.2` by
   default) to generate an answer grounded in that context.
5. The full pipeline — retrieval span and generation span — is traced with
   LangWatch, and the Streamlit sidebar shows retrieved chunks, similarity
   scores, and the exact prompt sent to the model.
6. `evaluate.py` can run a fixed set of Q&A pairs through the same pipeline
   and score the generated answers against expected answers with ROUGE-1
   and ROUGE-L.

## Architecture

```mermaid
flowchart TD
    A[User question<br/>Streamlit chat UI] --> B[Local embedding<br/>sentence-transformers]
    B --> C[FAISS similarity search<br/>vector_store.py]
    C --> D[Top-k retrieved articles<br/>data/knowledge_base.json]
    D --> E[Prompt construction<br/>rag.py]
    E --> F[Ollama LLM<br/>llama3.2, local]
    F --> G[Generated answer]
    G --> H[LangWatch tracing<br/>retrieval + generation spans]
    G --> I[Streamlit UI /<br/>evaluate.py + ROUGE]
```

## Tech stack

- **Python**
- **Streamlit** — chat UI and retrieval debug panel
- **Ollama** (`llama3.2`) — local LLM inference, no external API calls
- **sentence-transformers** (`all-MiniLM-L6-v2`) — local embeddings
- **FAISS** — in-memory vector similarity search
- **LangWatch** — tracing/observability for retrieval + generation spans
- **rouge-score** — offline evaluation of generated answers

## Project structure

```text
.
├── app.py                    # Streamlit chat UI
├── rag.py                    # Core RAG pipeline (retrieve -> prompt -> generate), LangWatch traced
├── vector_store.py           # FAISS + sentence-transformers vector store
├── evaluate.py                # ROUGE evaluation harness
├── requirements.txt
├── .gitignore
├── data/
│   ├── knowledge_base.json    # Support articles that get embedded & indexed
│   └── eval_questions.json    # Question / expected-answer pairs for evaluate.py
└── screenshots/
    └── README.md               # Where to drop LangWatch / app screenshots
```

## Setup

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd langwatch-rag-demo
```

### 2. Create a virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install Ollama and pull the model

This project generates answers locally with [Ollama](https://ollama.com):

```bash
ollama pull llama3.2
```

### 5. Configure environment variables

Create a `.env` file in the project root:

```text
LANGWATCH_API_KEY=your_langwatch_api_key_here
```

Get a free API key at [app.langwatch.ai](https://app.langwatch.ai). The app
still runs without it, but traces won't upload (the sidebar will show a
warning instead of "LangWatch tracing: connected").

**Never commit your `.env` file** — it's already excluded via `.gitignore`.

### 6. Run the app

```bash
streamlit run app.py
```

## Evaluation

`evaluate.py` runs a fixed set of question/expected-answer pairs
(`data/eval_questions.json`) through the live pipeline — real retrieval,
real Ollama generation (`llama3.2`) — and scores each generated answer
against the expected answer with ROUGE-1 and ROUGE-L. Every call also
produces its own LangWatch trace, so a low-scoring answer can be inspected
span-by-span (what was retrieved, what prompt was actually sent) rather
than guessed at.

```bash
python evaluate.py
```

This writes per-question scores plus an overall average to
`eval_results.json`. The eval set is intentionally small (7 questions) —
it's meant to demonstrate a measurable evaluation loop, not to be a
statistically rigorous benchmark.

### Results (actual run, `llama3.2`)

| # | Question | ROUGE-1 F1 | ROUGE-L F1 |
|---|----------|:---:|:---:|
| 1 | Can I ship a dragon egg with a regular owl? | 0.472 | 0.278 |
| 2 | My parcel arrived three days late, can I get my money back? | 0.388 | 0.317 |
| 3 | How much does insurance cost and what does it cover? | 0.914 | 0.886 |
| 4 | My delivery owl never showed up, what should I do? | 0.557 | 0.557 |
| 5 | Can I send a cursed object internationally? | 0.114 | 0.114 |
| 6 | What is the highest membership tier and what does it include? | 0.747 | 0.667 |
| 7 | Do you sell broomsticks in your branches? (out-of-scope) | 0.152 | 0.091 |
| | **Average** | **0.478** | **0.416** |

**What this actually shows, not just the score:**

- Question 3 (insurance cost) scores highest (0.91 ROUGE-1) because the
  knowledge base article's wording is specific and numeric, and the model
  largely repeated it back — a good sign that retrieval + grounding are
  working as intended.
- Question 2 scores lower not because the answer was wrong, but because
  the model added an unprompted, made-up follow-up step ("please confirm
  you've submitted a Lost Owl Report") that isn't part of the refund
  policy at all — a small hallucination that ROUGE only partially
  penalizes since the core refund answer was still correct.
- Question 5 (cursed objects) and question 7 (broomsticks, an
  intentionally out-of-scope question) both score low, but for different
  reasons worth calling out honestly: question 5's answer was
  *substantively correct* but phrased differently from the expected text,
  which is a known weakness of ROUGE (it rewards word overlap, not
  meaning). Question 7 is more concerning — the model should have said
  "I couldn't find that information in our magical handbook" per the
  system prompt, but instead answered from tangentially related context
  about courier access instead of admitting it didn't know. That's a real
  grounding failure worth fixing, not a scoring artifact.
- Net takeaway: ROUGE is a useful regression signal (did this prompt/model
  change make things worse?) but a low score doesn't always mean a wrong
  answer, and a fluent answer isn't always a grounded one - which is
  exactly why the LangWatch traces exist alongside the numbers.

## Observability

The RAG pipeline traces two spans per query in LangWatch: a `rag` span for
retrieval (question, retrieved chunks, similarity scores) and an `llm` span
for generation (full prompt, model, output).

**Streamlit chat UI**, with the retrieval debug panel showing which
knowledge-base articles were retrieved and their similarity scores:

![Streamlit chat UI](screenshots/streamlit-app.png)

**LangWatch Trace Explorer**, showing real queries against this app —
duration, token count, and model used per request:

![LangWatch trace explorer](screenshots/langwatch-traces.png)

## Known limitations & future improvements

- The knowledge base is a small, hand-written set of 8 articles — not a
  real production-scale document set.
- The ROUGE-based evaluation set is small and hand-labeled; it's useful for
  catching regressions, not for making statistically strong claims about
  answer quality.
- No re-ranking step after retrieval — top-k is purely FAISS cosine
  similarity.
- Ideas for extending this: compare multiple embedding models or chunking
  strategies, add retrieval precision/recall metrics, add a re-ranker, and
  run the two system-prompt variants already defined in `rag.py`
  (`PROMPT_VARIANTS`) as a proper A/B experiment through LangWatch.
