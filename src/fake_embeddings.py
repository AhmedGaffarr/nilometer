"""
fake_embeddings.py
Deterministic, offline stand-in for OpenAI's embedding API. Used only in
dry-run mode (no OPENAI_API_KEY needed / spent) to validate that the rest
of the pipeline - data loading, chunking, ChromaDB storage, and retrieval
mechanics - works end-to-end before spending real money on embeddings.

IMPORTANT: these are NOT semantically meaningful. Two similar sentences
will NOT necessarily get similar fake vectors. This only proves the
plumbing works (chunks get created, stored, and retrieved without
crashing) - it does not prove retrieval QUALITY. That still requires real
embeddings via OPENAI_API_KEY.
"""

import hashlib

EMBEDDING_DIM = 1536  # matches text-embedding-3-small's output dimension


def _fake_embed_one(text: str) -> list[float]:
    """Turns text into a deterministic pseudo-random unit-ish vector."""
    seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16) % (2**32)
    # Simple linear congruential generator, no numpy dependency needed
    vec = []
    x = seed
    for _ in range(EMBEDDING_DIM):
        x = (1103515245 * x + 12345) % (2**31)
        vec.append((x / (2**31)) * 2 - 1)  # scale to roughly [-1, 1]
    return vec


def fake_embed_texts(texts: list[str]) -> list[list[float]]:
    """Drop-in replacement for embed_texts() that needs no API key or network."""
    return [_fake_embed_one(t) for t in texts]
