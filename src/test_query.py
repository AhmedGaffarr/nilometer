"""
test_query.py
Quick manual sanity-check tool for the ingested ChromaDB collection.
Run this AFTER ingest.py to confirm retrieval actually works, before the
FastAPI endpoint exists.

Usage:
    python test_query.py "how do I register for courses"
    python test_query.py "what is the minimum attendance rate" --n 5
    python test_query.py "internship hours" --type faq
    python test_query.py "registration" --dry-run   # match a --dry-run ingest
"""

import argparse
import os
from pathlib import Path

import chromadb
from dotenv import load_dotenv

from fake_embeddings import fake_embed_texts

load_dotenv()

EMBEDDING_MODEL = "text-embedding-3-small"
CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "nile_cs_bot"


def embed_query(text: str) -> list[float]:
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
    return response.data[0].embedding


def main():
    parser = argparse.ArgumentParser(description="Test retrieval against the ingested collection")
    parser.add_argument("question", help="The question to search for")
    parser.add_argument("--n", type=int, default=3, help="Number of results to show (default 3)")
    parser.add_argument(
        "--type",
        choices=["course", "faq", "academic_plan"],
        help="Optionally filter to only one source_type",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Use fake local embeddings (must match how ingest.py was run - "
        "if you ran `ingest.py --dry-run`, use this flag here too, since "
        "real and fake embeddings aren't comparable to each other).",
    )
    args = parser.parse_args()

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    try:
        collection = chroma_client.get_collection(COLLECTION_NAME)
    except Exception:
        print(f"Could not find collection '{COLLECTION_NAME}' at {CHROMA_DIR}.")
        print("Did you run `python ingest.py` (or `python ingest.py --dry-run`) first?")
        return

    print(f"Collection has {collection.count()} total chunks.\n")

    if args.dry_run:
        print("[DRY RUN] Using fake query embedding - results are NOT semantically meaningful,\n"
              "this only checks that querying/filtering mechanics work.\n")
        query_embedding = fake_embed_texts([args.question])[0]
    else:
        query_embedding = embed_query(args.question)

    where = {"source_type": args.type} if args.type else None
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=args.n,
        where=where,
    )

    print(f'Query: "{args.question}"')
    if args.type:
        print(f"(filtered to source_type = {args.type})")
    print(f"Top {args.n} results:\n")

    ids = results["ids"][0]
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    for i, (id_, doc, meta, dist) in enumerate(zip(ids, docs, metas, distances), start=1):
        print(f"--- Result {i} (id={id_}, distance={dist:.4f}) ---")
        print(f"source_type: {meta.get('source_type')}")
        print(doc)
        print()


if __name__ == "__main__":
    main()

