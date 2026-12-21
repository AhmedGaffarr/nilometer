"""
ingest.py
Main ingestion pipeline. Run this once (or after any data update) to:
  1. Load course tracks, FAQ/policy entries, and academic plan cases
  2. Convert each into a natural-language chunk
  3. Embed each chunk using OpenAI's embedding model
  4. Store everything in a local persistent ChromaDB collection

Usage:
    python ingest.py              # real embeddings, needs OPENAI_API_KEY
    python ingest.py --dry-run    # fake embeddings, no API key/cost needed
                                   # (validates plumbing only, not retrieval
                                   # quality - see fake_embeddings.py)

Requires OPENAI_API_KEY set in your environment or a .env file (unless
using --dry-run).
"""

import argparse
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from data_loader import load_all_tracks, load_faqs, load_academic_plans, load_graduation_requirements
from text_converter import course_to_chunk, faq_to_chunk, plan_to_chunk, graduation_requirements_to_chunk
from fake_embeddings import fake_embed_texts

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "nile_cs_bot"


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Calls OpenAI's embedding API in a single batch request."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
    return [item.embedding for item in response.data]


def build_all_chunks() -> list[dict]:
    """Loads all three data sources and converts each into chunks."""
    print("Loading course data from all tracks...")
    courses = load_all_tracks()
    print(f"  Loaded {len(courses)} course records")
    course_chunks = [course_to_chunk(c) for c in courses]

    print("Loading FAQ/policy data...")
    faqs = load_faqs()
    print(f"  Loaded {len(faqs)} FAQ records")
    faq_chunks = [faq_to_chunk(f) for f in faqs]

    print("Loading academic plan data...")
    plans = load_academic_plans()
    print(f"  Loaded {len(plans)} academic plan cases")
    plan_chunks = [plan_to_chunk(p) for p in plans]

    print("Loading graduation requirements data...")
    grad_reqs = load_graduation_requirements()
    print(f"  Loaded {len(grad_reqs)} graduation requirement records")
    grad_req_chunks = [graduation_requirements_to_chunk(r) for r in grad_reqs]

    return course_chunks + faq_chunks + plan_chunks + grad_req_chunks


def run_ingestion(dry_run: bool = False):
    chunks = build_all_chunks()
    texts = [c["text"] for c in chunks]

    if dry_run:
        print(f"[DRY RUN] Generating {len(chunks)} FAKE embeddings (no API call, no cost)...")
        embeddings = fake_embed_texts(texts)
    else:
        print(f"Embedding {len(chunks)} total chunks with {EMBEDDING_MODEL}...")
        embeddings = embed_texts(texts)

    print("Storing in ChromaDB...")
    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    # Delete and recreate collection so re-running ingest.py always
    # reflects the current state of the JSON files, not stale old data.
    try:
        chroma_client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass
    collection = chroma_client.create_collection(COLLECTION_NAME)

    collection.add(
        ids=[c["id"] for c in chunks],
        embeddings=embeddings,
        documents=texts,
        metadatas=[c["metadata"] for c in chunks],
    )

    mode_note = " (DRY RUN - fake embeddings, not semantically meaningful)" if dry_run else ""
    print(f"Done. Stored {len(chunks)} chunks in '{COLLECTION_NAME}' at {CHROMA_DIR}{mode_note}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest course/FAQ/academic-plan data into ChromaDB")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use fake local embeddings instead of the OpenAI API - no key or cost needed. "
        "Validates the pipeline mechanics only, not retrieval quality.",
    )
    args = parser.parse_args()
    run_ingestion(dry_run=args.dry_run)


