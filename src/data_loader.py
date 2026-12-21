"""
data_loader.py
Loads all course, FAQ/policy, and academic plan JSON files and returns
flat lists of records, each tagged appropriately for downstream chunking.
Course codes can legitimately repeat across tracks with different
prerequisites (e.g. CSCI415), so every record is scoped by track rather
than deduplicated by code.
"""

import json
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"

TRACK_FILES = {
    "Big Data": "courses_bigdata.json",
    "Multimedia": "courses_multimedia.json",
    "General": "courses_general.json",
}

FAQ_FILE = "faq_policies.json"
ACADEMIC_PLANS_FILE = "academic_plans.json"


def load_all_tracks() -> list[dict]:
    """
    Returns a flat list of course dicts, each with a 'track' field added.
    Example record:
    {
        "code": "CSCI415",
        "name": "Compiler Design",
        "prerequisites": ["CSCI311"],
        "credit_hours": 3.0,
        "category": "CS Core",
        "track": "Big Data"
    }
    """
    all_courses = []
    for track_name, filename in TRACK_FILES.items():
        filepath = DATA_DIR / filename
        with open(filepath, "r", encoding="utf-8") as f:
            track_data = json.load(f)

        for course in track_data["courses"]:
            record = dict(course)
            record["track"] = track_name
            all_courses.append(record)

    return all_courses


def load_graduation_requirements() -> list[dict]:
    """
    Returns a flat list of graduation-requirements dicts, one per track that
    defines them (Big Data, Multimedia - General has none, since it is not a
    final track choice; students pick Big Data or Multimedia starting 3rd
    year). Each record has a 'track' field added.

    IMPORTANT - the two tracks use DIFFERENT key shapes here, callers must
    handle both, not assume one:
      - Big Data: a single unconditional "total_credit_hours" key (135,
        regardless of English placement).
      - Multimedia: two CONDITIONAL keys instead -
        "total_credit_hours_normal_load" (138) and
        "total_credit_hours_if_B1_placement_intensive_english" (135, which
        equals Big Data's total exactly). Which one applies depends on the
        student's English placement test result, not a fixed number.

    This function previously did not exist, and this data was never loaded
    anywhere in the pipeline - meaning any answer about a track's total
    graduation credit hours was not actually grounded in retrieved context.
    See HANDOFF_NOTES for the bug this was found from: a student was told a
    flat "135 vs 138" difference between tracks, which is factually wrong
    for any Multimedia student placed at B1 (whose real total is 135,
    identical to Big Data).
    """
    records = []
    for track_name, filename in TRACK_FILES.items():
        filepath = DATA_DIR / filename
        with open(filepath, "r", encoding="utf-8") as f:
            track_data = json.load(f)
        grad_reqs = track_data.get("graduation_requirements")
        if grad_reqs is None:
            continue
        record = dict(grad_reqs)
        record["track"] = track_name
        records.append(record)
    return records


def load_faqs() -> list[dict]:
    """
    Returns a flat list of FAQ/policy dicts straight from faq_policies.json.
    Each record has at least 'id', 'category', 'answer' - 'question' may be
    missing on a small number of entries, callers should handle that.
    """
    filepath = DATA_DIR / FAQ_FILE
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["faqs"]


def load_academic_plans() -> list[dict]:
    """
    Returns a flat list of the 8 academic plan case dicts straight from
    academic_plans.json. Each record has 'case_number', 'stream',
    'english_placement', 'track', 'total_credit_hours', and 'years' (a dict
    of 8 semester keys -> {courses: [...], credit_hours: N, note?: str}).
    """
    filepath = DATA_DIR / ACADEMIC_PLANS_FILE
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data["cases"]


if __name__ == "__main__":
    courses = load_all_tracks()
    print(f"Loaded {len(courses)} total course records across all tracks")

    by_track = {}
    for c in courses:
        by_track.setdefault(c["track"], 0)
        by_track[c["track"]] += 1
    for track, count in by_track.items():
        print(f"  {track}: {count} courses")

    faqs = load_faqs()
    print(f"Loaded {len(faqs)} FAQ/policy records")

    plans = load_academic_plans()
    print(f"Loaded {len(plans)} academic plan cases")

    grad_reqs = load_graduation_requirements()
    print(f"Loaded {len(grad_reqs)} graduation requirement records")
    for req in grad_reqs:
        print(f"  {req['track']}: {req}")

