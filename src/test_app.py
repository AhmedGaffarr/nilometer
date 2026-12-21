"""
test_app.py
Runs the FastAPI app through a set of test scenarios WITHOUT needing a
real OPENAI_API_KEY - mocks the two functions that would otherwise call
the real OpenAI API (embed_query, generate_answer), so you can verify all
the routing/logic/error-handling/feedback/logging works correctly before
spending any real money.

This validates: request routing, the clarifying-question logic, the
feedback endpoint, input validation (length limits), and error handling.
It does NOT validate real retrieval quality or real GPT answer quality -
that still requires a real API key (see ingest.py / app.py without
--dry-run for that).

Usage:
    python test_app.py
"""

import retrieval
import app
from fake_embeddings import fake_embed_texts
from fastapi.testclient import TestClient


def run_tests():
    # Mock the two functions that would otherwise need a real OPENAI_API_KEY
    retrieval.embed_query = lambda text: fake_embed_texts([text])[0]
    app.generate_answer = lambda question, chunks, history=None: (
        f"[MOCKED ANSWER using {len(chunks)} chunks, history_len={len(history or [])}]"
    )

    with TestClient(app.app) as client:
        print("=== Test 1: normal question (mocked answer + disclaimer + conversation_id) ===")
        r = client.post("/chat", json={"question": "how do i register for courses"})
        print(r.status_code, r.json())
        conv_id = r.json().get("conversation_id")
        print()

        print("=== Test 2: plan question missing fields -> should ask clarifying question ===")
        r = client.post("/chat", json={"question": "what should i take next semester as a sophomore"})
        print(r.status_code, r.json())
        print()

        print("=== Test 3: plan question with all 3 fields -> should use structured lookup ===")
        r = client.post(
            "/chat",
            json={
                "question": "I am a scientific sciences student, normal english, big data track, "
                "what is my sophomore spring plan"
            },
        )
        print(r.status_code, r.json())
        print()

        if conv_id is not None:
            print("=== Test 4: submit thumbs-up feedback on Test 1's conversation ===")
            r = client.post("/feedback", json={"conversation_id": conv_id, "rating": 1})
            print(r.status_code, r.json())
            print()

        print("=== Test 5: feedback with invalid conversation_id -> should 404 ===")
        r = client.post("/feedback", json={"conversation_id": 999999, "rating": 1})
        print(r.status_code, r.json())
        print()

        print("=== Test 6: feedback with out-of-range rating -> should 422 ===")
        r = client.post("/feedback", json={"conversation_id": conv_id or 1, "rating": 5})
        print(r.status_code, r.json())
        print()

        print("=== Test 7: question too long (over 500 chars) -> should 422 ===")
        r = client.post("/chat", json={"question": "x" * 600})
        print(r.status_code, r.json())
        print()

        print("=== Test 8: empty question -> should 422 ===")
        r = client.post("/chat", json={"question": ""})
        print(r.status_code, r.json())
        print()

        print("=== Test 9: simulate an OpenAI failure -> should get graceful fallback, error=True ===")
        original_embed = retrieval.embed_query

        def broken_embed(text):
            raise Exception("simulated API failure")

        retrieval.embed_query = broken_embed
        r = client.post("/chat", json={"question": "how do i register for courses"})
        print(r.status_code, r.json())
        retrieval.embed_query = original_embed
        print()

        print("=== Test 10: health check ===")
        r = client.get("/health")
        print(r.status_code, r.json())

    print("\nAll tests completed. Review each result above against its expected behavior in the comments.")


if __name__ == "__main__":
    run_tests()
