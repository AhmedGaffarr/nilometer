# Nilometer

**An AI academic assistant for Nile University CS students** — answers real questions about registration, prerequisites, academic plans, internships, and graduation requirements using verified, structured university data instead of general AI knowledge.

**Live demo:** https://ca-nilometer.bluefield-53bfe71d.spaincentral.azurecontainerapps.io/

> **Disclaimer:** Nilometer is an independent, unofficial student project. It is not built, endorsed, or operated by Nile University.

---

## What it is

Nilometer is a Retrieval-Augmented Generation (RAG) chatbot built specifically for Nile University Computer Science students. Instead of relying on a general-purpose AI model's guesses, Nilometer is designed to ground its responses in a hand-verified knowledge base covering:

- **106 FAQ entries** — registration, academic policy, internships, Moodle, financial matters, and more.
- **182 course records** across all 3 tracks (Big Data, Multimedia, General), including exact prerequisites and credit hours.
- **8 structured academic plan cases**, covering every combination of stream, English placement, and track.
- **Graduation requirements**, including track-specific and English-placement-conditional credit hour totals.
- **298 embedded knowledge chunks** stored and indexed in ChromaDB.

The name references the ancient Egyptian device used to measure the Nile's flood level in advance — the idea being that this tool gives a student an honest, early reading of exactly where they stand academically, before it becomes a crisis.

## Why RAG, not just a chatbot

A plain LLM chatbot can confidently guess at things like grade-cap policies or prerequisite chains — and get them wrong. Nilometer instead:

1. Converts the student's question into a search against the verified knowledge base (semantic search via embeddings, or exact structured lookups for high-stakes questions like academic plans and prerequisite chains).
2. Retrieves relevant information from the university knowledge base.
3. Instructs the model to answer using only the retrieved information, with strict rules against inferring or estimating anything not explicitly present in the data.

This enables Nilometer to trace multi-course prerequisite chains, compute exact remaining credit hours, and explain conditional graduation requirements — problems a plain FAQ chatbot cannot reliably solve.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI |
| Vector Database | ChromaDB |
| LLM | OpenAI `gpt-4o-mini` |
| Embeddings | OpenAI `text-embedding-3-small` |
| Frontend | Vanilla HTML/CSS/JavaScript (single-page, dark mode, mobile-responsive) |
| Conversation Logging | SQLite |
| Containerization | Docker, Docker Compose |
| Continuous Integration | GitHub Actions |
| Container Registry | GitHub Container Registry (GHCR) |
| Cloud Deployment | Microsoft Azure Container Apps |
| Secrets Management | Azure Container Apps Secrets, GitHub Actions Secrets, Docker BuildKit Secrets |

## System Architecture

```text
Student
   │
   ▼
Web Interface
   │
   ▼
FastAPI Backend
   │
   ▼
Hybrid Retrieval Engine
   │
   ├── Structured Lookup
   │     ├── Prerequisite Graph Traversal
   │     ├── Academic Plan Matching
   │     └── Credit Hour Calculations
   │
   └── Semantic Search
         ├── OpenAI Embeddings
         └── ChromaDB Vector Search
   │
   ▼
Retrieved University Context
   │
   ▼
OpenAI GPT-4o-mini
   │
   ▼
Grounded Response
   │
   ▼
Student

SQLite: Conversation Logging & Feedback
```

## Key Engineering Decisions

- **Hybrid retrieval:** Exact structured lookups (prerequisite graph traversal, academic-plan matching, credit-hour arithmetic) are used for questions requiring precise answers, while semantic search handles open-ended questions.

- **Deterministic calculations:** Credit-hour totals and remaining-course calculations are computed in Python rather than relying on the LLM. Testing showed that GPT could otherwise assume uniform credit-hour values or incorrectly recompute an already-correct number. Remaining-course breakdowns can also be returned directly from Python.

- **Explicit conditional data:** Certain graduation requirements depend on the student's English placement test result. These conditions are represented directly in the knowledge base rather than being left for the model to infer.

- **Conversation-aware retrieval:** Recent conversation history is incorporated into retrieval to resolve follow-up questions, preserve academic context, and improve response relevance.

- **Extensive adversarial testing:** 30+ real bugs were identified and fixed across multiple testing rounds, including retrieval logic that ignored conversation history, silent misrouting of ambiguous queries, and data-coverage gaps.

- **Multi-stage Docker builds:** Separate validation and production build stages enable cost-free ingestion testing with mock embeddings and production builds with real OpenAI embeddings.

- **Prebuilt vector database:** Production Docker images include a populated ChromaDB knowledge base containing 298 embedded chunks, eliminating the need for manual ingestion after deployment or container replacement.

- **Automated container publishing:** GitHub Actions automates Docker image building, dependency validation, ingestion testing, production database validation, and versioned image publishing to GHCR.

- **Secure secrets management:** OpenAI API credentials are managed through GitHub Actions Secrets, Docker BuildKit secrets, and Azure Container Apps Secrets rather than being embedded in source code or container images.

## Deployment Architecture

```text
GitHub Repository
        │
        ▼
GitHub Actions (CI)
        │
        ├── Build Validation Image
        ├── Validate Python Dependencies
        ├── Test Ingestion with Mock Embeddings
        ├── Generate Real OpenAI Embeddings
        ├── Build Production Image
        └── Validate Populated ChromaDB
        │
        ▼
GitHub Container Registry (GHCR)
        │
        ├── Latest Image Tag
        └── Commit-Specific Image Tag
        │
        ▼
Microsoft Azure Container Apps
        │
        ├── FastAPI Backend
        ├── Web Frontend
        ├── Prebuilt ChromaDB
        ├── SQLite Conversation Logging
        └── Azure Secrets
        │
        ▼
Public HTTPS Application
```

The application is containerized using Docker and deployed on Azure Container Apps under the Consumption workload profile.

GitHub Actions automatically builds, validates, and publishes container images whenever changes are pushed to the main branch. Azure deployment currently uses manually selected, versioned container images.

## Project Structure

```text
nilometer/
│
├── .github/
│   └── workflows/
│       └── docker-build.yml      # Automated Docker build, testing and publishing
│
├── src/
│   ├── app.py                   # FastAPI server and API endpoints
│   ├── retrieval.py             # Structured lookups and semantic search
│   ├── data_loader.py           # Loads and processes raw JSON data
│   ├── text_converter.py        # Converts structured data into text chunks
│   ├── ingest.py                # Builds the ChromaDB vector store
│   ├── logger.py                # Conversation and feedback logging
│   ├── fake_embeddings.py       # Deterministic mock embeddings
│   ├── test_app.py              # API-layer test suite
│   └── test_query.py            # CLI retrieval testing tool
│
├── static/
│   ├── index.html               # Chat interface
│   └── ...                      # Branding assets and application icons
│
├── data/
│   ├── courses_bigdata.json
│   ├── courses_multimedia.json
│   ├── courses_general.json
│   ├── faq_policies.json
│   └── academic_plans.json
│
├── Dockerfile                   # Multi-stage Docker build
├── docker-compose.yml           # Local container orchestration configuration
├── .dockerignore                # Docker build exclusions
├── .gitignore                   # Git exclusions
├── .env.example                 # Environment variable template
├── requirements.txt             # Python dependencies
└── README.md
```

## Running Locally

### 1. Create a virtual environment

```bash
python -m venv venv
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and add your own OpenAI API key.

```env
OPENAI_API_KEY=your_openai_api_key_here
```

### 4. Build the knowledge base

```bash
cd src
python ingest.py
```

To test the ingestion pipeline without consuming OpenAI API credits:

```bash
python ingest.py --dry-run
```

Dry-run mode generates mock embeddings for testing purposes only. Run real ingestion before using semantic retrieval.

### 5. Run the application

From the `src` directory:

```bash
uvicorn app:app --reload
```

Visit `http://localhost:8000`.

### 6. Run the API test suite

From the `src` directory:

```bash
python test_app.py
```

## Running with Docker

For authorized local usage, pull the prebuilt production image from GitHub Container Registry:

```bash
docker pull ghcr.io/ahmedgaffarr/nilometer:latest
```

Configure your OpenAI API key in a local `.env` file, then run:

```bash
docker run --rm -p 8000:8000 --env-file .env ghcr.io/ahmedgaffarr/nilometer:latest
```

Visit `http://localhost:8000`.

The production image includes all application dependencies, frontend assets, university datasets, and the prebuilt ChromaDB knowledge base. Manual ingestion is not required.

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | Serves the chatbot interface |
| POST | `/chat` | Processes questions through the RAG pipeline |
| POST | `/feedback` | Records user feedback on generated responses |
| GET | `/health` | Application health check |
| GET | `/docs` | Interactive FastAPI Swagger documentation |

## Security and Data Management

- API credentials are excluded from version control and container images.
- OpenAI API keys are securely configured through deployment and build secrets.
- Input validation and rate limiting are implemented at the API level.
- Conversation history and question lengths are capped to control API usage.
- SQLite stores conversations and feedback without explicitly collecting student identifiers.
- Conversation logs currently use temporary container storage and are not guaranteed to persist across container replacements.

## Status

Deployed on Microsoft Azure Container Apps with a containerized RAG backend, a prebuilt vector database, and an automated Docker image build, validation, and publishing pipeline using GitHub Actions.

The application has successfully passed cloud-based ingestion, semantic retrieval, dependency validation, health checks, and end-to-end backend testing.

**Live demo:** https://ca-nilometer.bluefield-53bfe71d.spaincentral.azurecontainerapps.io/

## License / Usage

This code is publicly viewable for portfolio and educational purposes, but **not licensed for reuse, redistribution, or deployment elsewhere.** All rights reserved.

If you're interested in using any part of this project for learning, collaboration, or adaptation for another university, please reach out first.
