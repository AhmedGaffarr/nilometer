"""
text_converter.py
Converts structured records (courses, FAQ/policy entries, academic plan
cases) into natural-language chunks of text, plus metadata dicts, ready
for embedding. One chunk per course, one chunk per FAQ entry, and one
chunk per academic plan case (all 8 semesters together, so a student
asking for "my plan" or a specific semester both get full context from a
single retrieved chunk).
"""


def course_to_text(course: dict) -> str:
    """Builds a natural-language description of a single course."""
    code = course["code"]
    name = course["name"]
    track = course["track"]
    category = course.get("category", "")
    credits = course.get("credit_hours")
    prereqs = course.get("prerequisites", [])
    options = course.get("options")

    parts = [f"{code} ({name}) is part of the {track} track"]
    if category:
        parts.append(f" in the {category} category")

    if credits is not None:
        parts.append(f". It is worth {credits} credit hours")
    else:
        parts.append(". Its credit hours are not yet confirmed")

    if prereqs:
        prereq_list = ", ".join(prereqs)
        parts.append(f". Prerequisite(s): {prereq_list}")
    else:
        parts.append(". It has no prerequisites")

    if options:
        opt_list = ", ".join(options)
        parts.append(f". Students choose from these options: {opt_list}")

    return "".join(parts) + "."


def course_to_chunk(course: dict) -> dict:
    """
    Returns a dict with 'text' (for embedding) and 'metadata' (for filtering
    and citing back to the student, e.g. 'according to the Big Data track').
    ChromaDB metadata cannot contain None, so unconfirmed credit_hours are
    represented as -1 in metadata (the natural-language text already says
    "credit hours are not yet confirmed" for these cases).
    """
    credit_hours = course.get("credit_hours")
    return {
        "id": f"course::{course['track']}::{course['code']}",
        "text": course_to_text(course),
        "metadata": {
            "source_type": "course",
            "code": course["code"],
            "name": course["name"],
            "track": course["track"],
            "category": course.get("category", ""),
            "credit_hours": credit_hours if credit_hours is not None else -1,
        },
    }


def faq_to_text(faq: dict) -> str:
    """Builds a natural-language Q&A chunk from a single FAQ/policy entry."""
    question = faq.get("question")
    answer = faq["answer"]

    if question:
        return f"Q: {question}\nA: {answer}"
    # A small number of entries (e.g. policy_retake_course) have no
    # 'question' field - fall back to a readable label from the id.
    label = faq["id"].replace("_", " ").replace("policy ", "").strip()
    return f"Regarding {label}: {answer}"


def faq_to_chunk(faq: dict) -> dict:
    """
    Returns a dict with 'text' (for embedding) and 'metadata' for a single
    FAQ/policy entry.
    """
    return {
        "id": f"faq::{faq['id']}",
        "text": faq_to_text(faq),
        "metadata": {
            "source_type": "faq",
            "faq_id": faq["id"],
            "category": faq.get("category", ""),
            "question": faq.get("question", ""),
        },
    }


def plan_to_text(case: dict) -> str:
    """
    Builds a natural-language description of one full 4-year academic plan
    case, covering all 8 semesters, so a single retrieved chunk gives
    complete context whether the student asks for the whole plan or just
    one semester of it.
    """
    stream = case["stream"]
    placement = case["english_placement"]
    track = case["track"]
    total = case["total_credit_hours"]

    parts = [
        f"Academic plan for {stream} stream students with {placement} "
        f"English placement in the {track} track. Total degree "
        f"requirement: {total} credit hours across 8 semesters."
    ]

    year_labels = {
        "year1_fall": "Year 1, Fall",
        "year1_spring": "Year 1, Spring",
        "year2_fall": "Year 2, Fall (Sophomore, 1st semester)",
        "year2_spring": "Year 2, Spring (Sophomore, 2nd semester)",
        "year3_fall": "Year 3, Fall (Junior, 1st semester)",
        "year3_spring": "Year 3, Spring (Junior, 2nd semester)",
        "year4_fall": "Year 4, Fall (Senior, 1st semester)",
        "year4_spring": "Year 4, Spring (Senior, 2nd semester)",
    }

    for year_key, label in year_labels.items():
        year_data = case["years"].get(year_key)
        if not year_data:
            continue
        courses = ", ".join(year_data["courses"])
        credits = year_data["credit_hours"]
        sentence = f" {label}: {courses} ({credits} credit hours)."
        note = year_data.get("note")
        if note:
            note_text = note if note.endswith(".") else note + "."
            sentence += f" Note: {note_text}"
        parts.append(sentence)

    return "".join(parts)


def plan_to_chunk(case: dict) -> dict:
    """
    Returns a dict with 'text' (for embedding) and 'metadata' for one
    academic plan case. Metadata carries stream/placement/track/case_number
    as exact-match fields, since there are only 8 discrete cases - a
    structured metadata filter is more reliable here than relying purely on
    semantic similarity to pick the right one.
    """
    return {
        "id": f"plan::case{case['case_number']}",
        "text": plan_to_text(case),
        "metadata": {
            "source_type": "academic_plan",
            "case_number": case["case_number"],
            "stream": case["stream"],
            "english_placement": case["english_placement"],
            "track": case["track"],
            "total_credit_hours": case["total_credit_hours"],
        },
    }


def graduation_requirements_to_text(req: dict) -> str:
    """
    Builds a natural-language description of one track's total graduation
    credit-hour requirement. Deliberately explicit about the CONDITIONAL
    nature of Multimedia's total (it depends on the student's English
    placement test result) - stating it as a single flat number would be
    actively wrong for a B1-placed Multimedia student, whose real total
    (135) is identical to Big Data's, not the 138 "normal load" figure.

    This function exists specifically because this data was previously
    absent from the retrievable knowledge base entirely - a real student
    question ("do the tracks have the same credit hours") got an answer
    that stated a flat, unconditional difference, missing this nuance.
    """
    track = req["track"]
    min_gpa = req["minimum_gpa"]
    b = req.get("breakdown", {})
    breakdown_text = (
        f"Category breakdown: Math/CS core {b.get('math_and_cs_core')} CH, "
        f"technical elective {b.get('technical_elective')} CH, "
        f"Senior Project I & II {b.get('senior_project_1_and_2')} CH, "
        f"internships (COMM401+CSCI490 combined) {b.get('internships_comm401_csci490')} CH, "
        f"English {b.get('english')} CH, "
        f"general education electives {b.get('gened_electives_huma_ssci_nsci_arts_psyc')} CH."
    )

    if "total_credit_hours" in req:
        # Big Data: single, unconditional total - does not depend on
        # English placement at all.
        total = req["total_credit_hours"]
        return (
            f"{track} track graduation requirements: total of {total} credit "
            f"hours (CH) required to graduate. This total is FIXED and does "
            f"NOT change based on English placement test result - it is the "
            f"same {total} CH regardless of whether the student needed "
            f"Intensive English (ENGL001) or not. Minimum GPA required: "
            f"{min_gpa}. {breakdown_text}"
        )
    else:
        # Multimedia: CONDITIONAL total - depends on English placement.
        normal = req["total_credit_hours_normal_load"]
        b1 = req["total_credit_hours_if_B1_placement_intensive_english"]
        return (
            f"{track} track graduation requirements: total credit hours (CH) "
            f"DEPENDS on the student's English placement test result - it is "
            f"NOT a single fixed number, unlike Big Data. Normal load "
            f"(English placement B2, C1, or C2 - Intensive English ENGL001 "
            f"NOT required): {normal} total CH. If placed at B1 on the "
            f"English placement test (ENGL001 Intensive English IS "
            f"required): {b1} total CH instead - and this {b1} figure is "
            f"IDENTICAL to Big Data track's total, meaning a B1-placed "
            f"Multimedia student and a Big Data student require the exact "
            f"same total credit hours, with NO difference between the two "
            f"tracks in that specific case. Only compare Multimedia's normal-"
            f"load total ({normal}) against Big Data ({req.get('total_credit_hours', 135)}) "
            f"when the student is confirmed NOT to be B1-placed. Minimum GPA "
            f"required: {min_gpa}. {breakdown_text} Note: this breakdown "
            f"corresponds to the {b1}-CH (B1 placement) case; a separate "
            f"itemized breakdown for the {normal}-CH normal-load case is not "
            f"available in the data - if asked for a category-level "
            f"breakdown specifically under normal load, say this isn't "
            f"confirmed rather than guessing, and suggest the student check "
            f"with their advisor."
        )


def graduation_requirements_to_chunk(req: dict) -> dict:
    """
    Returns a dict with 'text' (for embedding) and 'metadata' for one
    track's graduation requirements record. Tagged as source_type "faq" so
    it flows through the existing FAQ search bucket in
    multi_type_semantic_search() without needing a new source_type category
    wired in separately.
    """
    track = req["track"]
    return {
        "id": f"graduation_requirements::{track.lower().replace(' ', '_')}",
        "text": graduation_requirements_to_text(req),
        "metadata": {
            "source_type": "faq",
            "track": track,
            "category": "Graduation Requirements",
        },
    }


if __name__ == "__main__":
    from data_loader import load_all_tracks, load_faqs, load_academic_plans, load_graduation_requirements

    courses = load_all_tracks()
    sample = [c for c in courses if c["code"] == "CSCI415"]

    print("Sample: CSCI415 appears in multiple tracks with different data\n")
    for course in sample:
        chunk = course_to_chunk(course)
        print(f"[{chunk['id']}]")
        print(chunk["text"])
        print()

    faqs = load_faqs()
    print("Sample FAQ chunk:\n")
    chunk = faq_to_chunk(faqs[0])
    print(f"[{chunk['id']}]")
    print(chunk["text"])
    print()

    plans = load_academic_plans()
    print("Sample academic plan chunk:\n")
    chunk = plan_to_chunk(plans[0])
    print(f"[{chunk['id']}]")
    print(chunk["text"])
    print()

    grad_reqs = load_graduation_requirements()
    print("Graduation requirements chunks (both tracks, to compare Big Data's unconditional total vs Multimedia's conditional one):\n")
    for req in grad_reqs:
        chunk = graduation_requirements_to_chunk(req)
        print(f"[{chunk['id']}]")
        print(chunk["text"])
        print()

