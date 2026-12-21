# Nilometer

**An AI academic assistant for Nile University CS students** — answers real questions about registration, prerequisites, academic plans, internships, and graduation requirements using verified, structured university data instead of general AI knowledge.

🔗 **Live demo:** https://nilometer-app.gentleground-2474f11c.eastus.azurecontainerapps.io/

> **Disclaimer:** Nilometer is an independent, unofficial student project. It is not built, endorsed, or operated by Nile University.

---

## What it is

Nilometer is a Retrieval-Augmented Generation (RAG) chatbot built specifically for Nile University Computer Science students. Instead of relying on a general-purpose AI model's guesses, every answer is grounded in a hand-verified knowledge base covering:

- **106+ FAQ entries** — registration, academic policy, internships, Moodle, financial matters, and more
- **Full course catalogs** for all 3 tracks (Big Data, Multimedia, General), including exact prerequisites and credit hours
- **8 structured academic plan cases**, covering every combination of stream, English placement, and track
- **Graduation requirements**, including track-specific and English-placement-conditional credit hour totals

The name references the ancient Egyptian device used to measure the Nile's flood level in advance — the idea being that this tool gives a student an honest, early reading of exactly where they stand academically, before it becomes a crisis.

## Why RAG, not just a chatbot

A plain LLM chatbot will confidently guess at things like grade-cap policies or prerequisite chains — and get them wrong. Nilometer instead:

1. Converts the student's question into a search against the verified knowledge base (semantic search via embeddings, or exact structured lookups for high-stakes questions like academic plans and prerequisite chains)
2. Retrieves only real, verified data — never the model's general training knowledge
3. Instructs the model to answer using *only* what was retrieved, with hard rules against inferring or estimating anything not explicitly present in the data

This is why Nilometer can correctly trace a multi-course prerequisite chain, compute exact remaining credit hours, or explain conditional graduation requirements — problems a plain FAQ chatbot can't reliably solve.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI |
| Vector database | ChromaDB |
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Frontend | Vanilla HTML/CSS/JavaScript (single-page, dark mode, mobile-responsive) |
| Logging | SQLite (anonymous, no PII collected) |
| Containerization | Docker |
| Deployment | Azure Container Apps (scale-to-zero) |

## Key engineering decisions

- **Hybrid retrieval**: exact structured lookups (prerequisite graph traversal, academic-plan matching, credit-hour arithmetic) are used wherever a wrong answer would be high-stakes; semantic search is reserved for open-ended FAQ-style questions.
- **GPT never does arithmetic on its own.** Credit-hour totals and remaining-course calculations are computed in Python and handed to the model as a pre-verified figure — testing showed GPT would otherwise assume uniform credit-hour values or recompute (and corrupt) an already-correct number.
- **Conditional data is made explicit, not assumed.** For example, one track's total graduation credit hours depends on the student's English placement test result — this conditional is written directly into the retrievable data, rather than left for the model to infer.
- **30+ real bugs found and fixed** across multiple rounds of adversarial testing — including retrieval logic that ignored conversation history, silent misrouting of ambiguous queries, and a data-coverage gap where a real institutional fact was never actually reaching the model.

## Project structure

```
src/
├── app.py               # FastAPI server, chat/feedback endpoints
├── retrieval.py          # Core retrieval logic: structured lookups + semantic search
├── data_loader.py         # Loads raw JSON into clean Python structures
├── text_converter.py      # Converts structured data into embeddable text chunks
├── ingest.py              # Builds/rebuilds the ChromaDB vector store
├── logger.py               # Anonymous conversation + feedback logging
├── fake_embeddings.py       # Deterministic mock embeddings for cost-free testing
├── test_app.py               # API-layer test suite (mocked, no API key required)
└── test_query.py               # CLI tool for manually inspecting retrieval results

static/
└── index.html            # Full frontend: chat UI, dark mode, export/regenerate

data/
├── courses_bigdata.json
├── courses_multimedia.json
├── courses_general.json
├── faq_policies.json
└── academic_plans.json
```

## Running it locally

```bash
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and add your own OpenAI API key.

**Build the knowledge base:**
```bash
cd src
python ingest.py
```

**Run the server:**
```bash
uvicorn app:app --reload
```
Visit `http://localhost:8000`.

**Run the test suite** (no API key needed — uses mocked embeddings):
```bash
cd src
python test_app.py
```

## Running it with Docker

```bash
docker build -t nilometer .
docker run -p 8000:8000 -e OPENAI_API_KEY=your_key_here nilometer
```

## Status

Deployed and live (private beta) as of July 2026. Public student launch planned for the start of the fall semester (October 2026), following a full re-verification pass against updated university data.

## License / usage

This code is publicly viewable for portfolio and educational purposes, but **not licensed for reuse, redistribution, or deployment elsewhere.** All rights reserved. If you're interested in using any part of this project (for learning, collaboration, or adapting it for another university), please reach out first rather than cloning it directly.
