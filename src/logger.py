"""
logger.py
Private, local-only logging of student questions and answers to a SQLite
database, for the bot owner's own analytics (e.g. "what do students ask
about most"). Deliberately stores NO identifying information - no IP
address, no session ID, no student identifier of any kind. Just the
question, the answer, which source_type matched, and a timestamp.

This file (nile_bot_logs.db) lives locally next to the project - delete it
whenever you want to clear all logged history (e.g. at project shutdown).
"""

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "nile_bot_logs.db"


def init_db():
    """Creates the conversations table if it doesn't already exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            matched_source_types TEXT,
            used_structured_lookup INTEGER,
            rating INTEGER
        )
        """
    )
    conn.commit()
    conn.close()


def log_conversation(question: str, answer: str, matched_source_types: list[str], used_structured_lookup: bool) -> int:
    """Inserts one Q&A record. No identifying information is stored.
    Returns the new row's id, so the frontend can later attach a thumbs
    up/down rating to this specific conversation via set_feedback()."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        """
        INSERT INTO conversations (timestamp, question, answer, matched_source_types, used_structured_lookup, rating)
        VALUES (?, ?, ?, ?, ?, NULL)
        """,
        (
            datetime.now(timezone.utc).isoformat(),
            question,
            answer,
            ",".join(matched_source_types),
            int(used_structured_lookup),
        ),
    )
    conn.commit()
    conversation_id = cursor.lastrowid
    conn.close()
    return conversation_id


def set_feedback(conversation_id: int, rating: int) -> bool:
    """
    Records a thumbs up/down rating for a previously logged conversation.
    rating should be 1 (thumbs up) or -1 (thumbs down).
    Returns True if a matching row was found and updated, False otherwise.
    """
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        "UPDATE conversations SET rating = ? WHERE id = ?",
        (rating, conversation_id),
    )
    conn.commit()
    updated = cursor.rowcount > 0
    conn.close()
    return updated


def get_feedback_summary() -> dict:
    """Quick analytics helper: how many thumbs up vs down vs unrated."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        "SELECT rating, COUNT(*) FROM conversations GROUP BY rating"
    )
    rows = cursor.fetchall()
    conn.close()
    summary = {"up": 0, "down": 0, "unrated": 0}
    for rating, count in rows:
        if rating == 1:
            summary["up"] = count
        elif rating == -1:
            summary["down"] = count
        else:
            summary["unrated"] = count
    return summary


def get_category_breakdown() -> list[tuple]:
    """Quick analytics helper: counts of questions by matched source_type combo."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute(
        "SELECT matched_source_types, COUNT(*) as count FROM conversations "
        "GROUP BY matched_source_types ORDER BY count DESC"
    )
    rows = cursor.fetchall()
    conn.close()
    return rows


def get_total_count() -> int:
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.execute("SELECT COUNT(*) FROM conversations")
    count = cursor.fetchone()[0]
    conn.close()
    return count


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at {DB_PATH}")
    print(f"Total logged conversations: {get_total_count()}")
    print("Breakdown by matched source types:")
    for source_types, count in get_category_breakdown():
        print(f"  {source_types or '(none)'}: {count}")
    print("Feedback summary:")
    feedback = get_feedback_summary()
    print(f"  Thumbs up: {feedback['up']}, Thumbs down: {feedback['down']}, Unrated: {feedback['unrated']}")
