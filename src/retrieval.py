"""
retrieval.py
Handles turning a student's question into retrieved context chunks from
ChromaDB. Two retrieval paths:

1. Generic semantic search - embeds the question and finds the top-N most
   similar chunks across all source types (course/faq/academic_plan).
2. Structured academic plan lookup - if the question (or conversation)
   clearly specifies stream + english_placement + track, we do an exact
   metadata match instead of relying on semantic similarity. There are
   only 8 discrete plan cases, so an exact match is far more reliable
   than hoping the embedding model picks the right one.
"""

import difflib
import os
import re
from pathlib import Path

import chromadb

CHROMA_DIR = Path(__file__).parent.parent / "chroma_db"
COLLECTION_NAME = "nile_cs_bot"
EMBEDDING_MODEL = "text-embedding-3-small"

_chroma_client = None
_collection = None


def get_collection():
    """Lazily connects to the persistent ChromaDB collection (read-only use)."""
    global _chroma_client, _collection
    if _collection is None:
        _chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _chroma_client.get_collection(COLLECTION_NAME)
    return _collection


def reset_collection_cache():
    """Call this after re-running ingest.py while the server is still up,
    so the next request reconnects to the freshly rebuilt collection
    instead of holding a stale reference."""
    global _chroma_client, _collection
    _chroma_client = None
    _collection = None


def embed_query(text: str) -> list[float]:
    """Embeds a single query string using the real OpenAI API."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    response = client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
    return response.data[0].embedding


# --- Structured academic plan detection -------------------------------

# Stream detection uses regex word-patterns rather than exact phrases,
# since real students type typos and plurals ("scientefic maths", "sci
# science") that a plain substring match on "scientific math" would miss.
# Anything starting with "scien" catches "scientific"/"scientefic"/
# "science"/"sciences"; "sci" alone is also accepted as shorthand.
_SCIENCE_PREFIX_RE = r"\b(?:scien\w*|sci)\b"
_MATH_WORD_RE = r"\bmaths?\b(?!\s*\d)"
_SCIENCE_WORD_RE = r"\bsciences?\b(?!\s*\d)"

PLACEMENT_KEYWORDS = {
    "Intensive (B1)": ["intensive"],
    "Normal (B2 or C1)": ["normal english", "normal placement", " normal "],
}

TRACK_KEYWORDS = {
    "Big Data": ["big data", "bigdata"],
    "Multimedia": ["multimedia" ,],
}

# Detects the student hasn't chosen a track yet - genuinely common for
# freshmen/sophomores, since NU has students choose at the start of third
# year, not before. When matched, mapped to "Big Data" as an arbitrary
# stand-in value, NOT a guess about their eventual choice - years 1-2 are
# identical either way (verified against the actual course data: all 56
# courses shared between tracks have identical prerequisites and credit
# hours; only the later specialization electives differ), so either
# track's data computes the same correct answer for an early student.
#
# Built as a PATTERN (negation word within ~20 chars of a choice-verb
# stem), not an exact-phrase list. This was a confirmed real bug, twice:
# an exact list of phrases like "haven't chosen"/"haven't decided" missed
# "i havent choosen a track yet" (typo: "choosen") and "i didnt choose a
# track yet" (different grammar: "didn't" + present-tense "choose") -
# both genuinely common ways a student would phrase this, neither an edge
# case. A growing list of exact phrases is exactly the failure mode that
# caused this - matching the STRUCTURE (negation + choice-verb stem,
# using verb stems like "chos"/"choos"/"decid"/"pick"/"select" so
# choose/chose/chosen/choosing/deciding/picked/selected all match via one
# stem, typos included) generalizes far better than enumerating phrases.
_TRACK_UNDECIDED_PATTERN = re.compile(
    r"\b(haven'?t|have\s+not|didn'?t|did\s+not|not|no|don'?t\s+know|dont\s+know)\b"
    r"[^.!?]{0,20}"
    r"\b(decid\w*|chos\w*|choos\w*|pick\w*|select\w*)\w*\b",
    re.IGNORECASE,
)


_NEGATION_WORDS_BEFORE = ("not ", "n't ", "isn't", "aren't", "no ")


def _is_negated_before(text: str, match_start: int) -> bool:
    """
    Checks the ~20 characters immediately before a matched keyword's
    position for a negation word, so "I'm not big data" doesn't get
    misread as the student stating "big data" as their track - a real
    bug found via testing: naive substring matching has no concept of
    negation, so "not big data" contains "big data" as a literal
    substring and matched it anyway. This is a narrow, local check (not
    full NLP negation handling) - good enough for the short, direct
    phrasings students actually use here.
    """
    window = text[max(0, match_start - 20):match_start]
    return any(neg in window for neg in _NEGATION_WORDS_BEFORE)


def _detect_stream(lowered: str) -> str | None:
    """
    Looks for a science-family word (scientific/scientefic/science/sci)
    combined with either "math(s)" or "science(s)" elsewhere in the text,
    tolerating typos/plurals that plain substring matching would miss.
    """
    import re

    has_science_prefix = re.search(_SCIENCE_PREFIX_RE, lowered) is not None
    has_math_word = re.search(_MATH_WORD_RE, lowered) is not None
    has_science_word = re.search(_SCIENCE_WORD_RE, lowered) is not None

    if not has_science_prefix:
        return None
    if has_math_word:
        return "Scientific Math"
    if has_science_word:
        return "Scientific Sciences"
    return None


def detect_plan_case_fields(text: str) -> dict:
    """
    Scans the given text (usually the student's message, but could include
    recent conversation history) for explicit mentions of stream, English
    placement, and track. Returns whichever of the 3 fields it's confident
    about - callers should check which keys are present, since not all 3
    may be found.
    """
    lowered = f" {text.lower()} "
    found = {}

    stream = _detect_stream(lowered)
    if stream:
        found["stream"] = stream

    for value, keywords in PLACEMENT_KEYWORDS.items():
        if any(kw in lowered for kw in keywords):
            found["english_placement"] = value
            break

    for value, keywords in TRACK_KEYWORDS.items():
        matched = False
        for kw in keywords:
            idx = lowered.find(kw)
            if idx != -1 and not _is_negated_before(lowered, idx):
                matched = True
                break
        if matched:
            found["track"] = value
            break
    else:
        if _TRACK_UNDECIDED_PATTERN.search(lowered):
            found["track"] = "Big Data"  # shared-curriculum stand-in - see _TRACK_UNDECIDED_PATTERN comment above

    return found


def is_track_undecided(text: str) -> bool:
    """
    Separately checks whether the track field (if resolved) came from an
    explicit statement ("Big Data", "Multimedia") or from the undecided
    stand-in path ("haven't decided", etc.) - deliberately kept OUT of
    detect_plan_case_fields()'s returned dict, since adding a 4th key
    there would silently break every len(detected) == 3 check elsewhere
    in this file (a real mistake caught during implementation - the dict
    is used as a field-count signal, not just a lookup, so its key count
    matters as much as its contents).

    Re-checks the same TRACK_KEYWORDS/_TRACK_UNDECIDED_PATTERN logic
    independently: returns True only when no explicit (non-negated) track
    keyword matches, but an undecided-phrase does.
    """
    lowered = f" {text.lower()} "
    for keywords in TRACK_KEYWORDS.values():
        for kw in keywords:
            idx = lowered.find(kw)
            if idx != -1 and not _is_negated_before(lowered, idx):
                return False
    return bool(_TRACK_UNDECIDED_PATTERN.search(lowered))


def get_academic_plan_case(stream: str, english_placement: str, track: str) -> dict | None:
    """
    Exact metadata lookup for one of the 8 academic plan cases. Returns the
    matching chunk dict (document + metadata) or None if not found.
    """
    collection = get_collection()
    results = collection.get(
        where={
            "$and": [
                {"stream": stream},
                {"english_placement": english_placement},
                {"track": track},
            ]
        },
    )
    if not results["ids"]:
        return None
    return {
        "id": results["ids"][0],
        "document": results["documents"][0],
        "metadata": results["metadatas"][0],
    }


def get_raw_academic_plan_case(stream: str, english_placement: str, track: str) -> dict | None:
    """
    Like get_academic_plan_case(), but returns the RAW structured case dict
    (with its full 'years' breakdown intact) straight from
    academic_plans.json via data_loader - bypassing ChromaDB entirely.
    ChromaDB metadata can only hold flat scalar values, so the nested
    per-semester course lists aren't retrievable from the chunk's metadata
    - this is needed for compute_remaining_plan(), which needs to inspect
    each semester's actual course list.
    """
    for case in load_academic_plans():
        if (
            case["stream"] == stream
            and case["english_placement"] == english_placement
            and case["track"] == track
        ):
            return case
    return None


_SHARED_SEMESTER_LABELS = {
    "year1_fall": "Year 1, Fall",
    "year1_spring": "Year 1, Spring",
    "year2_fall": "Year 2, Fall (Sophomore, 1st semester)",
    "year2_spring": "Year 2, Spring (Sophomore, 2nd semester)",
}


def build_shared_early_years_context(stream: str, english_placement: str, track_stand_in: str) -> list[dict]:
    """
    Builds a YEARS-1-AND-2-ONLY plan chunk for a student who hasn't chosen
    a track yet, instead of showing the full 4-year plan under one
    specific (arbitrarily defaulted) track name.

    This fixes a confirmed real bug found via testing: a student who said
    "I haven't decided" got shown a full "Big Data track" plan (using the
    internal stand-in value from TRACK_UNDECIDED_KEYWORDS) as if that were
    their confirmed track - then explicitly pushed back ("I'm not big
    data") after seeing it, since the answer never made clear the track
    name was just a placeholder.

    track_stand_in is used ONLY to fetch a real case to read from - years
    1-2 are identical across tracks (verified against the actual course
    data: all 56 shared courses have identical prerequisites/credit hours;
    only later specialization electives differ). The returned text
    deliberately never names that track: years 3-4 (where tracks actually
    diverge) are dropped entirely, with an explicit instruction not to
    reveal or imply them. Once the student states a real track, this
    function is bypassed entirely and the full 4-year plan is shown as
    before (see retrieve_context's use of is_track_undecided()).
    """
    raw_case = get_raw_academic_plan_case(stream, english_placement, track_stand_in)
    if not raw_case:
        return []

    # Individual courses in academic_plans.json's "years" breakdown are
    # just codes with a SEMESTER total, not a per-course credit-hour value
    # - that lives separately, in the course catalog. Look each one up so
    # a follow-up like "list each course's CH" has real per-course figures
    # instead of "not confirmed" for everything but the semester total.
    all_courses = load_all_tracks()
    courses_by_code = {}
    for c in all_courses:
        if c["track"] == track_stand_in:
            courses_by_code.setdefault(c["code"], c)
    for c in all_courses:
        courses_by_code.setdefault(c["code"], c)

    lines = []
    for key, label in _SHARED_SEMESTER_LABELS.items():
        semester = raw_case["years"].get(key)
        if not semester:
            continue
        course_parts = []
        for code in semester["courses"]:
            course = courses_by_code.get(code)
            if course:
                course_parts.append(f"{code} ({course['credit_hours']} CH)")
            else:
                course_parts.append(code)
        course_list = ", ".join(course_parts)
        lines.append(f"{label}: {course_list} - semester total {semester['credit_hours']} credit hours")

    document = (
        f"Shared first-and-second-year curriculum for the {stream} stream, "
        f"{english_placement} English placement (identical regardless of "
        "track - Big Data and Multimedia only diverge starting in the 3rd "
        "year, verified against the actual course data). "
        + " | ".join(lines)
        + ". IMPORTANT: this student has NOT chosen a track yet (Nile "
        "University has students choose at the start of third year) - do "
        "NOT name a specific track (Big Data or Multimedia) anywhere in "
        "your answer, and do NOT show, list, or imply any 3rd/4th-year "
        "courses, since those depend on a track choice not yet made. If "
        "asked for the full 4-year plan, explain that years 3-4 depend on "
        "their eventual track choice and ask which track they'd like to "
        "see - once they answer with an actual track, the full plan "
        "becomes available. ALSO IMPORTANT: this context has NO "
        "information about which specific year/semester the student is "
        "CURRENTLY in - no completed courses have been stated anywhere in "
        "the conversation. If the student asks generically about \"this "
        "semester\" or \"which courses to register\" WITHOUT stating which "
        "completed courses they have or which year/semester they're "
        "currently in, do NOT guess or arbitrarily pick a single semester "
        "from the 4 listed above to present as \"this semester\" - there is "
        "no basis for guessing which one applies to them. Instead, either "
        "(a) show all 4 semesters listed above, clearly labeled, so the "
        "student can identify which one matches where they actually are, "
        "or (b) ask them which year/semester they're currently in, or what "
        "courses they've already completed, before narrowing to one "
        "semester specifically."
    )
    return [{
        "id": f"shared_early_years::{stream}::{english_placement}",
        "document": document,
        "metadata": {"source_type": "academic_plan"},
    }]


# --- Generic semantic search --------------------------------------------

from data_loader import load_all_tracks, load_academic_plans

_COURSE_CODE_RE = r"\b([A-Za-z]{2,5})[\s-]*(\d{3}[A-Za-z]?)\b"
_SUBSTITUTION_KEYWORDS = [
    # substitution / "what can I take instead"
    "instead of", "place of", "replace", "substitute",
    # "I already have this course done"
    "already finished", "already passed", "already took", "already taken",
    "already completed", "already done", "finished early", "completed early",
    "having passed", "having finished", "having completed", "now that i passed",
    "now that i finished", "now that i completed", "after completing",
    "after finishing",
    # forward-looking "what opens up"
    "become available", "becomes available", "after i pass", "after passing",
    "unlock", "unlocked by", "what can i take after", "next courses after",
    "opens up", "opens the door", "leads to", "builds on", "follow up course",
    "follow-up course", "what's next after", "what comes after",
    "what should i take after",
    # reverse dependency ("what needs X")
    "depend on", "depends on", "dependent on", "relies on", "rely on",
    "requires this course", "need this course", "needs this course",
    "what courses need", "which courses need", "what courses require",
    "which courses require",
]


def _match_course_names_in_text(text: str) -> list[str]:
    """
    Finds course codes by matching course NAMES appearing in the text,
    not just course codes. Students often refer to a course by name
    ("Senior Project I") rather than its code ("CSCI495"), and relying on
    code-regex matching alone misses these entirely. Matches are
    case-insensitive, word-boundary-aware (so "Senior Project I" does NOT
    incorrectly match inside "Senior Project II" - a plain substring check
    would wrongly match here since "I" is literally contained in "II").

    Also catches casual/partial phrasing that the exact full-name check
    above misses entirely - e.g. "Datamining" (spaces dropped) or "Data
    Mining" (trailing generic word "Analytics" dropped) for "Data Mining
    Analytics". This was a real bug: a student asking for the "full
    prerequisite chain for Datamining" got zero course codes detected,
    silently skipping the structured get_full_prerequisite_chain() lookup
    entirely and leaving GPT to (incompletely) improvise a chain from
    whatever unrelated context happened to be retrieved instead. The
    fallback tries each word-prefix (2+ words) of a course's name with
    spaces/punctuation stripped from both sides, but ONLY accepts a match
    when that prefix is unique across ALL courses - this preserves the
    original Senior-Project-I-vs-II guarantee, since "senior project"
    alone is a shared prefix of both and is deliberately never matched by
    this fallback (only the exact full-name check above can resolve that
    kind of genuinely ambiguous case).
    """
    all_courses = load_all_tracks()
    lowered_text = text.lower()

    def _normalize(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s)

    # Map every course's word-prefixes (2+ words, normalized) to the set of
    # course codes sharing that exact normalized prefix, so the fallback
    # below can tell a unique prefix ("data mining") from an ambiguous one
    # ("senior project", shared by CSCI495's and CSCI496's own prefixes).
    prefix_to_codes: dict[str, set] = {}
    for course in all_courses:
        words = course["name"].lower().split()
        for n_words in range(2, len(words) + 1):
            key = _normalize(" ".join(words[:n_words]))
            if len(key) >= 8:
                prefix_to_codes.setdefault(key, set()).add(course["code"])

    matched_codes = []
    for course in all_courses:
        name = course["name"].lower()
        # Avoid overly short/generic names causing false matches (e.g. a
        # 2-3 character name matching random text) - require a reasonably
        # substantive name before attempting a match.
        if len(name) < 6:
            continue
        if re.search(r"\b" + re.escape(name) + r"\b", lowered_text):
            matched_codes.append(course["code"])
            continue
        words = name.split()
        for n_words in range(len(words), 1, -1):
            word_slice = words[:n_words]
            key = _normalize(" ".join(word_slice))
            if len(key) < 8:
                continue
            if prefix_to_codes.get(key) != {course["code"]}:
                continue  # ambiguous prefix shared with another course - never guess
            # Boundary-safe match: \s* lets spaces between words be
            # missing/collapsed ("Datamining"), while \b at each end still
            # requires a real word boundary - so "senior project i" can
            # never match inside "senior project ii" even via this more
            # lenient path, preserving the guarantee described above.
            pattern = r"\b" + r"\s*".join(re.escape(w) for w in word_slice) + r"\b"
            if re.search(pattern, lowered_text):
                matched_codes.append(course["code"])
                break

    # Typo-tolerant last resort: a real bug found via testing - "machine
    # intellegence" (one letter transposed) matched nothing above, since
    # every prior tier requires an exact (if lenient) spelling. Only tried
    # for courses not already matched, and gated by the SAME uniqueness
    # guard as the prefix fallback above (a word-slice's normalized key
    # must map to exactly this one course), so this can only ever ADD a
    # match where none existed - it can't introduce the Senior-Project-
    # I-vs-II style ambiguity, since an ambiguous slice is skipped just
    # like it is above.
    text_words = re.findall(r"[a-z0-9]+", lowered_text)

    def _word_present(word: str) -> bool:
        if word in text_words:
            return True
        if len(word) < 4:
            # Short words (roman numerals like "i"/"ii", etc.) require an
            # EXACT match, never fuzzy - these are often exactly what
            # disambiguates two similar names (Senior Project I vs II),
            # and fuzzy-matching a 1-2 character word is meaningless
            # anyway. A real regression was caught here during testing:
            # allowing fuzzy/skipping short words let "senior project i"
            # match inside "senior project ii" text, since "i" was
            # filtered out of the check entirely and only "senior"/
            # "project" (both present in either) were verified.
            return False
        return bool(difflib.get_close_matches(word, text_words, n=1, cutoff=0.82))

    for course in all_courses:
        code = course["code"]
        if code in matched_codes:
            continue
        name = course["name"].lower()
        if len(name) < 6:
            continue
        words = name.split()
        for n_words in range(len(words), 1, -1):
            word_slice = words[:n_words]
            key = _normalize(" ".join(word_slice))
            if len(key) < 8 or prefix_to_codes.get(key) != {code}:
                continue
            if all(_word_present(w) for w in word_slice):
                matched_codes.append(code)
                break

    return list(dict.fromkeys(matched_codes))


_BULK_COMPLETION_KEYWORDS = [
    "i finished", "i've finished", "i have finished",
    "i completed", "i've completed", "i have completed",
    "i took", "i've taken", "i have taken", "i passed", "i've passed",
    "i have passed", "courses i finished", "courses i completed",
    "courses i took", "courses i've taken",
]


def detect_bulk_completed_courses(text: str) -> list[str]:
    """
    Detects when a student is listing MULTIPLE completed courses at once
    (e.g. "i finished CSCI101, CSCI102, ENGL001...") as opposed to asking
    about a single course substitution. Requires completion language AND
    at least 2 distinct course codes/names - a single course with this
    language is handled by detect_substitution_intent() instead (e.g.
    "already finished CSCI217, what can I take instead").

    This distinction matters a lot: computing total credit hours for a
    whole list of completed courses is exactly the kind of arithmetic-over-
    real-data task that must NEVER be left to GPT to eyeball or estimate -
    course credit hours vary (0, 1, 2, 3, or 4 CH in this data) and GPT
    has shown a real tendency to assume a uniform value (e.g. "every
    course is 3 credit hours") when it doesn't have every course's exact
    figure directly in front of it. See compute_credit_hours_for_courses().
    """
    lowered = text.lower()
    if not any(kw in lowered for kw in _BULK_COMPLETION_KEYWORDS):
        return []
    code_matches = [match.upper() for match in ["".join(m) for m in re.findall(_COURSE_CODE_RE, text)]]
    name_matches = _match_course_names_in_text(text)
    codes = list(dict.fromkeys(code_matches + name_matches))
    return codes if len(codes) >= 2 else []


def compute_credit_hours_for_courses(course_codes: list[str], track: str | None = None) -> dict:
    """
    Looks up the REAL credit_hours for each given course code directly
    from the course data and sums them - this is a direct data
    computation, never an estimate. Returns:
    {
        "breakdown": [{"code": ..., "name": ..., "credit_hours": ... or None}, ...],
        "total": float,           # sum of all COURSES WITH KNOWN credit_hours
        "unconfirmed_codes": [...],  # codes not found in the data at all,
                                       # or found but with unconfirmed (None) credit_hours
    }
    Track, when given, is preferred but falls back to any track if the
    exact code isn't found there (some courses/codes aren't present in
    every track's file even though they're required by that track's plan -
    a real data gap, not something to silently paper over).
    """
    all_courses = load_all_tracks()
    by_code_in_track = {}
    by_code_any = {}
    for c in all_courses:
        by_code_any.setdefault(c["code"], c)
        if track and c["track"] == track:
            by_code_in_track.setdefault(c["code"], c)

    breakdown = []
    total = 0.0
    unconfirmed = []

    for code in course_codes:
        course = by_code_in_track.get(code) or by_code_any.get(code)
        if course is None:
            breakdown.append({"code": code, "name": None, "credit_hours": None})
            unconfirmed.append(code)
            continue
        ch = course.get("credit_hours")
        breakdown.append({"code": code, "name": course["name"], "credit_hours": ch})
        if ch is None:
            unconfirmed.append(code)
        else:
            total += ch

    return {"breakdown": breakdown, "total": total, "unconfirmed_codes": unconfirmed}


def build_bulk_credit_hours_context(course_codes: list[str], track: str | None = None) -> list[dict]:
    """
    Builds an authoritative context chunk stating the EXACT, pre-computed
    total credit hours for a list of courses the student says they've
    completed - directly from course data, not GPT arithmetic. Explicitly
    instructs GPT to use this exact total rather than computing its own,
    and to flag any course it couldn't confirm rather than assuming a
    default credit-hour value for it.
    """
    result = compute_credit_hours_for_courses(course_codes, track=track)
    lines = []
    for item in result["breakdown"]:
        if item["credit_hours"] is None:
            lines.append(f"{item['code']}: NOT FOUND / credit hours unconfirmed - do not assume a value for this course")
        else:
            lines.append(f"{item['code']} ({item['name']}): {item['credit_hours']} credit hours")

    text = (
        "PRE-COMPUTED credit hour breakdown for the courses the student listed as completed "
        "(computed directly from course data - use this EXACT total, do not recompute or "
        "estimate credit hours yourself, and NEVER assume a uniform credit-hour value like 3 "
        f"for courses not listed here):\n{chr(10).join(lines)}\n\n"
        f"TOTAL confirmed credit hours completed: {result['total']}."
    )
    if result["unconfirmed_codes"]:
        text += (
            f" IMPORTANT: the following course code(s) could not be confirmed in the data: "
            f"{', '.join(result['unconfirmed_codes'])} - their credit hours are NOT included in "
            f"the total above. Tell the student this total may be incomplete because of these "
            f"specific unconfirmed course(s), rather than presenting the total as fully complete."
        )

    return [{
        "id": "bulk_credit_hours_lookup",
        "document": text,
        "metadata": {"source_type": "prerequisite_lookup"},
    }]


_REMAINING_BREAKDOWN_KEYWORDS = [
    "remaining courses", "courses remaining", "courses left", "list the remaining",
    "list remaining", "how many ch", "ch left", "credit hours left",
    "credit hours remaining", "what's left", "what is left", "how many credit",
    "list every course", "list the courses", "list of remaining",
]


def _wants_remaining_breakdown(question: str) -> bool:
    """
    Narrow check for whether THIS specific question is asking for the
    remaining-courses/credit-hours breakdown itself, as opposed to a more
    open-ended question that happens to be asked in the same established
    plan conversation (e.g. "should I worry about my remaining courses").
    Only the former should bypass GPT for a direct, guaranteed-correct
    answer - the latter genuinely needs GPT's conversational judgment.
    """
    lowered = question.lower()
    return any(kw in lowered for kw in _REMAINING_BREAKDOWN_KEYWORDS)


def compute_remaining_plan(case: dict, completed_codes: set[str]) -> dict:
    """
    Computes which courses in a student's academic plan case are still
    remaining, semester by semester - a direct set-difference against the
    plan's real structure, never something to leave GPT to reconstruct by
    reading the full 8-semester plan text alongside a separate completed-
    courses list. GPT has shown it can badly scramble this: misplacing
    courses into the wrong semester, or even listing an already-completed
    course as still remaining, when asked to do this itself from raw text.

    Returns:
    {
        "semesters": [
            {"label": "Year 1, Fall", "remaining_courses": [...], "remaining_credit_hours": N},
            ...  # only semesters with at least 1 remaining course are included
        ],
        "total_credit_hours": int,      # the case's real total degree requirement
        "completed_credit_hours": float,
        "remaining_credit_hours": float,
    }
    """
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
    all_courses = load_all_tracks()
    ch_by_code = {}
    for c in all_courses:
        if c["track"] == case["track"]:
            ch_by_code.setdefault(c["code"], c.get("credit_hours"))

    semesters = []
    completed_ch = 0.0
    remaining_ch = 0.0
    unresolved_codes = []

    for year_key, label in year_labels.items():
        year_data = case["years"].get(year_key)
        if not year_data:
            continue
        remaining_in_sem = [c for c in year_data["courses"] if c not in completed_codes]
        for code in year_data["courses"]:
            ch = ch_by_code.get(code)
            if ch is None:
                if code not in completed_codes:
                    unresolved_codes.append(code)
                continue
            if code in completed_codes:
                completed_ch += ch
            else:
                remaining_ch += ch
        if remaining_in_sem:
            sem_remaining_ch = sum(ch_by_code.get(c) or 0 for c in remaining_in_sem)
            semesters.append({
                "label": label,
                "remaining_courses": remaining_in_sem,
                "remaining_credit_hours": sem_remaining_ch,
            })

    return {
        "semesters": semesters,
        "total_credit_hours": case["total_credit_hours"],
        "completed_credit_hours": completed_ch,
        "remaining_credit_hours": remaining_ch,
        "unresolved_codes": unresolved_codes,
    }


def build_remaining_plan_context(case: dict, completed_codes: list[str]) -> list[dict]:
    """
    Builds an authoritative context chunk stating the EXACT remaining
    courses per semester, and the exact remaining credit-hour total -
    computed directly via compute_remaining_plan(), not GPT arithmetic or
    manual re-bucketing of the raw 8-semester plan text.
    """
    result = compute_remaining_plan(case, set(completed_codes))

    # Need per-course credit hours, not just each semester's course list -
    # compute_remaining_plan only tracks the aggregate per semester, so
    # look up each individual course's credit hours here for display.
    all_courses = load_all_tracks()
    ch_by_code = {}
    for c in all_courses:
        if c["track"] == case["track"]:
            ch_by_code.setdefault(c["code"], c.get("credit_hours"))

    lines = []
    for sem in result["semesters"]:
        course_details = []
        for code in sem["remaining_courses"]:
            ch = ch_by_code.get(code)
            course_details.append(f"{code} ({ch} CH)" if ch is not None else f"{code} (CH not specified)")
        count = len(sem["remaining_courses"])
        lines.append(
            f"{sem['label']} - exactly {count} course(s), list ALL {count} when answering, do not "
            f"omit any: {', '.join(course_details)} "
            f"[semester total: {sem['remaining_credit_hours']} credit hours remaining]"
        )

    text = (
        "PRE-COMPUTED remaining academic plan (computed directly by comparing the student's "
        "completed courses against the real plan structure - use this EXACT breakdown "
        "verbatim, do NOT re-derive or re-bucket it yourself from the full plan text, and do "
        "NOT list any course here as remaining if it was already stated as completed). "
        "IMPORTANT: elsewhere in the context, the full academic plan lists semester-level "
        "AGGREGATE credit-hour totals (e.g. 'Year 3 Fall: ... (19 credit hours)') - those "
        "aggregate totals include courses the student has ALREADY completed and do NOT match "
        "the remaining-only totals below. Do NOT try to reconcile, adjust, or back-derive any "
        "individual course's credit hours to make them fit that other aggregate number - the "
        "per-course figures below are already correct and final on their own:\n"
        f"{chr(10).join(lines) if lines else '(no semesters with remaining courses found)'}\n\n"
        f"Total degree requirement: {result['total_credit_hours']} credit hours. "
        f"Completed (from confirmed courses): {result['completed_credit_hours']} credit hours. "
        f"Remaining (from confirmed courses): {result['remaining_credit_hours']} credit hours."
    )
    if result["unresolved_codes"]:
        text += (
            f" IMPORTANT: {', '.join(result['unresolved_codes'])} appear in the remaining plan "
            f"but are placeholder/elective slots without a specific confirmed credit-hour value "
            f"in the data (e.g. 'choose any technical elective'). Their credit hours are NOT "
            f"included in the remaining total above, so tell the student the true remaining "
            f"total is at least the figure given, possibly higher once those electives are "
            f"chosen - do not present the remaining total as fully final."
        )
    return [{
        "id": "remaining_plan_lookup",
        "document": text,
        "metadata": {"source_type": "prerequisite_lookup"},
    }]


def build_remaining_plan_direct_answer(case: dict, completed_codes: list[str]) -> str:
    """
    Builds the FINAL, ready-to-serve student-facing answer text directly in
    Python - not a context chunk for GPT to relay, an actual answer.

    Why this exists: testing repeatedly showed GPT re-scrambling or
    mislabeling this exact breakdown even when handed a chunk explicitly
    marked "use verbatim, do not re-derive" - courses ending up under the
    wrong semester header, individual figures getting corrupted while
    trying to reconcile against other context, items silently dropped from
    long lists. Multiple mitigations (removing competing context, explicit
    per-course values, count-checks, reordering) each fixed a real issue
    but a new failure shape kept resurfacing. For this specific, high-
    stakes calculation, the only fully reliable fix is to stop asking GPT
    to reproduce the data at all: construct the answer text once, here,
    from the same proven-correct computation, and serve it directly.
    """
    result = compute_remaining_plan(case, set(completed_codes))
    all_courses = load_all_tracks()
    ch_by_code = {}
    for c in all_courses:
        if c["track"] == case["track"]:
            ch_by_code.setdefault(c["code"], c.get("credit_hours"))

    lines = [
        f"You have **{result['remaining_credit_hours']} credit hours remaining** "
        f"out of {result['total_credit_hours']} total "
        f"(you've completed {result['completed_credit_hours']}).",
        "",
        "Here are your remaining courses by semester:",
    ]
    for sem in result["semesters"]:
        lines.append(f"\n**{sem['label']}:**")
        for code in sem["remaining_courses"]:
            ch = ch_by_code.get(code)
            name = next((c["name"] for c in all_courses if c["code"] == code and c["track"] == case["track"]), None)
            label = f"{code} ({name})" if name else code
            ch_text = f"{ch} credit hours" if ch is not None else "credit hours not specified"
            lines.append(f"- {label}: {ch_text}")
        lines.append(f"*Semester total: {sem['remaining_credit_hours']} credit hours remaining*")

    if result["unresolved_codes"]:
        lines.append(
            f"\nNote: {', '.join(result['unresolved_codes'])} are elective placeholder slots "
            f"without a specific confirmed credit-hour value - your true remaining total may be "
            f"slightly higher once you choose those electives."
        )

    lines.append(
        "\nAlways confirm this with your academic advisor before registering, since course "
        "offerings and timing can vary by term."
    )
    return "\n".join(lines)


def detect_substitution_intent(text: str) -> list[str]:
    """
    Detects when a question is asking about substituting/replacing a
    specific course (e.g. "what can I take instead of CSCI221") and
    returns any course codes mentioned - by code (e.g. "CSCI221") or by
    name (e.g. "Senior Project I"), deduplicated, preserving order.
    Returns an empty list if the question doesn't seem to be a
    substitution-type question.
    """
    lowered = text.lower()
    if not any(kw in lowered for kw in _SUBSTITUTION_KEYWORDS):
        return []
    code_matches = [match.upper() for match in ["".join(m) for m in re.findall(_COURSE_CODE_RE, text)]]
    name_matches = _match_course_names_in_text(text)
    return list(dict.fromkeys(code_matches + name_matches))


def find_courses_requiring(course_code: str, track: str | None = None) -> list[dict]:
    """
    Reverse-prerequisite lookup: given a course code, returns every course
    that lists it as a prerequisite. This is a direct lookup over the raw
    course data, NOT a ChromaDB/semantic search - prerequisites are a
    one-directional relationship in the data (course Y lists X as a
    prerequisite; there's no reverse index), and semantic search cannot
    reliably find "what depends on X" since a course's own text chunk
    doesn't semantically resemble the course that requires it.

    If track is given, only returns courses from that specific track -
    without this filter, a course from an unrelated track (e.g. a
    Multimedia-only or General-elective-only course) could get suggested
    to a Big Data student, which would be inaccurate since that course
    isn't actually part of their curriculum path.
    """
    all_courses = load_all_tracks()
    matches = [c for c in all_courses if course_code in c.get("prerequisites", [])]
    if track:
        matches = [c for c in matches if c["track"] == track]
    return matches


def build_substitution_context(course_codes: list[str], track: str | None = None) -> list[dict]:
    """
    Builds extra 'chunk'-shaped entries (matching the shape of a
    ChromaDB result) describing which courses require each given course
    code as a prerequisite, so this can be injected into GPT's context
    alongside normal retrieval results. Filters to the given track when
    known, so students don't get suggested courses from a track they're
    not actually in.
    """
    extra_chunks = []
    for code in course_codes:
        dependents = find_courses_requiring(code, track=track)
        # Same course repeats once per track it appears in - dedupe by
        # code+name so the answer doesn't list "CSCI311" three times.
        unique_dependents = {}
        for c in dependents:
            unique_dependents[(c["code"], c["name"])] = c.get("prerequisites", [])
        track_note = f" in the {track} track" if track else " across any track"
        if unique_dependents:
            # Annotate each candidate with its own full prerequisite list, so
            # GPT can (and must) check whether the student has actually
            # PASSED all of them before suggesting it - a candidate whose
            # other prerequisites aren't done yet is not a valid suggestion.
            parts = []
            for (dep_code, dep_name), dep_prereqs in unique_dependents.items():
                prereq_note = f" (its own prerequisites: {', '.join(dep_prereqs)})" if dep_prereqs else " (no prerequisites)"
                parts.append(f"{dep_code} ({dep_name}){prereq_note}")
            names = "; ".join(parts)
            text = (
                f"Courses{track_note} that list {code} as a prerequisite (i.e. would be "
                f"delayed or could potentially be taken instead, if {code} is already "
                f"completed): {names}. IMPORTANT: only suggest one of these as something the "
                f"student can register now if ALL of that course's own prerequisites have "
                f"already been PASSED by the student - university policy does not allow "
                f"registering a course while its prerequisite is still in progress in the "
                f"same semester (only rare advisor-approved exceptions exist). If a "
                f"candidate's prerequisites are in the student's CURRENT semester or not "
                f"yet taken, do not present it as registrable now."
            )
        else:
            text = f"No other course{track_note} lists {code} as a prerequisite."
        extra_chunks.append({
            "id": f"prereq_lookup::{code}::{track or 'any'}",
            "document": text,
            "metadata": {"source_type": "prerequisite_lookup", "course_code": code},
        })
    return extra_chunks


_DIRECT_PREREQ_KEYWORDS = [
    "prerequisite", "prerequisites", "pre-requisite", "pre-requisites",
    "must i finish before", "must i complete before", "must i take before",
    "must i pass before", "required before", "requirement before",
    "requirements before", "requirements for", "requirements to take",
    "needed before", "need before", "what do i need before",
    "what comes before", "what leads up to", "before i can take",
    "before taking", "before registering for", "what's needed for",
    "what is needed for", "need to pass before", "need to complete before",
    "need to finish before", "eligibility for", "eligible for",
    "qualify for", "what do i need to take", "what should i take before",
]

_CHAIN_PREREQ_KEYWORDS = [
    "full chain", "prerequisite chain",
    "chain of prerequisites", "full prerequisite", "all prerequisites",
    "entire chain", "whole chain",
]


def detect_forward_prereq_intent(text: str) -> tuple[list[str], str]:
    """
    Detects when a question is asking what a specific course actually
    requires (e.g. "what are the prerequisites for CSCI495", "which
    courses must I finish before Senior Project I", "what is the full
    prerequisite chain for Operating Systems") and returns (course_codes,
    mode) where mode is "chain" or "direct".

    The distinction matters: a plain "what are the prerequisites for X"
    question should get just X's direct, immediate prerequisite(s) - not
    an overwhelming full recursive chain the student didn't ask for.
    Only questions that explicitly ask about a "chain" or what's
    "blocking" them get the full recursive traversal. Chain-keywords are
    checked first since a chain question often also contains the word
    "prerequisite" itself (e.g. "full prerequisite chain").

    This is the forward counterpart to detect_substitution_intent() - that
    one answers "what depends on X", this one answers "what does X depend
    on". Both are direct data lookups rather than semantic search, since a
    course's actual prerequisites are exact data, not something to infer
    from how courses happen to be sequenced in a suggested academic plan.
    """
    lowered = text.lower()
    # Normalize common variants ("pre requisite", "pre-requisite") to the
    # single word every keyword below is written as. This was a confirmed
    # real bug: "full pre requisite chain for X" (exactly as a student
    # typed it, with a space) matched NONE of the chain/direct keywords
    # below, since they're all written as one word - silently falling all
    # the way through to mode="direct" with zero codes detected, which
    # then fell through further to a generic semantic search that gave an
    # incomplete, factually wrong answer. This has nothing to do with a
    # new vs. existing conversation - it fails identically every time
    # "prerequisite" is typed with a space or hyphen, regardless of
    # context.
    lowered = re.sub(r"pre[\s-]+requisite", "prerequisite", lowered)
    if any(kw in lowered for kw in ("blocking me", "blocking my")):
        mode = "chain_blocking"
    elif any(kw in lowered for kw in _CHAIN_PREREQ_KEYWORDS):
        mode = "chain"
    elif any(kw in lowered for kw in _DIRECT_PREREQ_KEYWORDS):
        mode = "direct"
    else:
        return [], "direct"
    code_matches = [match.upper() for match in ["".join(m) for m in re.findall(_COURSE_CODE_RE, text)]]
    name_matches = _match_course_names_in_text(text)
    codes = list(dict.fromkeys(code_matches + name_matches))
    return codes, mode


def get_course_prerequisites(course_code: str, track: str | None = None) -> dict | None:
    """
    Direct lookup of a course's actual prerequisites field. If track is
    given, looks in that track specifically; otherwise returns the first
    match found across tracks (prerequisites are usually identical across
    tracks for shared foundational courses, but not guaranteed).
    """
    all_courses = load_all_tracks()
    candidates = [c for c in all_courses if c["code"] == course_code]
    if track:
        track_matches = [c for c in candidates if c["track"] == track]
        if track_matches:
            candidates = track_matches
    return candidates[0] if candidates else None


def get_full_prerequisite_chain(course_code: str, track: str | None = None) -> list[str]:
    """
    Recursively walks the FULL prerequisite chain for a course - not just
    its direct prerequisites, but the prerequisites of those prerequisites,
    and so on, all the way back. This is a direct data traversal, not
    something GPT should ever be asked to infer or trace through raw
    context on its own - prerequisite chains can be several courses deep
    (e.g. Operating Systems requires CSCI311, which requires CSCI221,
    which requires PHYS101), and manually tracing that through unstructured
    text is exactly the kind of thing that invites errors or omissions.
    Returns codes in the order discovered (a rough "closest first" order,
    not guaranteed to be a strict topological depth ordering).
    """
    all_courses = load_all_tracks()
    courses_by_code = {}
    for c in all_courses:
        if track is None or c["track"] == track:
            courses_by_code.setdefault(c["code"], c)
    # Fall back to any track for courses not found in the given track,
    # since foundational courses are usually shared/identical across tracks.
    if track is not None:
        for c in all_courses:
            courses_by_code.setdefault(c["code"], c)

    chain = []

    def _walk(code):
        course = courses_by_code.get(code)
        if not course:
            return
        for prereq in course.get("prerequisites", []):
            if prereq not in chain:
                chain.append(prereq)
                _walk(prereq)

    _walk(course_code)
    return chain


def get_full_prerequisite_chain_edges(course_code: str, track: str | None = None) -> list[tuple[str, str, list[str]]]:
    """
    Same recursive traversal as get_full_prerequisite_chain(), but returns
    each course's own direct prerequisites alongside it - (code, name,
    direct_prerequisites) - for the target course plus every course in its
    chain, instead of a flat, order-ambiguous list of codes.

    Why this exists: get_full_prerequisite_chain()'s flat list (e.g.
    "CSCI305, CSCI217, CSCI207, ...") gives GPT no explicit signal about
    which course requires which - testing showed GPT just recited the flat
    list back verbatim instead of presenting it as an ordered sequence,
    even when asked for "the sequence order, what is a prerequisite for
    what". Returning explicit (course, its own prerequisites) edges lets
    the chunk state each requirement relationship directly, so rendering a
    correct ordered sequence becomes a formatting task instead of
    something GPT has to reconstruct/infer from an unordered list.
    """
    all_courses = load_all_tracks()
    courses_by_code = {}
    for c in all_courses:
        if track is None or c["track"] == track:
            courses_by_code.setdefault(c["code"], c)
    if track is not None:
        for c in all_courses:
            courses_by_code.setdefault(c["code"], c)

    edges = []
    seen = set()

    def _walk(code):
        if code in seen:
            return
        seen.add(code)
        course = courses_by_code.get(code)
        if not course:
            return
        edges.append((code, course["name"], course.get("prerequisites", [])))
        for prereq in course.get("prerequisites", []):
            _walk(prereq)

    _walk(course_code)
    return edges


def get_full_prerequisite_chain_registration_order(course_code: str, track: str | None = None) -> list[tuple[str, str]]:
    """
    Returns the full prerequisite chain in root-first, topologically valid
    order - i.e. the order a student could actually take these courses in,
    where every course appears only after ALL of its own prerequisites
    already appear earlier in the list. The target course itself appears
    last. This is the REVERSE direction of get_full_prerequisite_chain_edges()
    (which states "X requires Y" facts, target-first) - this instead
    directly answers "what do I need to take, in order, to eventually take
    X", which is what students actually mean by "what's blocking me from
    taking X" (they want a to-do sequence, not a facts list).

    Built as a DFS post-order traversal (visit every prerequisite fully
    before appending the course itself) - this is a correct topological
    sort for any DAG, including branching cases (e.g. a course requiring
    two unrelated prerequisite branches that merge back together).
    """
    all_courses = load_all_tracks()
    courses_by_code = {}
    for c in all_courses:
        if track is None or c["track"] == track:
            courses_by_code.setdefault(c["code"], c)
    if track is not None:
        for c in all_courses:
            courses_by_code.setdefault(c["code"], c)

    order = []
    visited = set()

    def _visit(code):
        if code in visited:
            return
        visited.add(code)
        course = courses_by_code.get(code)
        if not course:
            return
        for prereq in course.get("prerequisites", []):
            _visit(prereq)
        order.append((code, course["name"]))

    _visit(course_code)
    return order


def get_full_prerequisite_chain_grouped_text(course_code: str, track: str | None = None) -> str:
    """
    Builds a root-first "what do I need to complete, in order" description
    of the full prerequisite chain, correctly representing a branch point
    (a course requiring 2+ independent prerequisites) AT ANY DEPTH in the
    chain - not just at the top level.

    Why this exists: get_full_prerequisite_chain_registration_order()
    returns a flat "A -> B -> C -> D" string, which reads as one strict
    sequence - but that's only correct for a genuinely linear chain. If
    any node partway through has 2+ independent prerequisites (e.g.
    CSCI208 needs both CSCI207's path and MATH211's path, which have no
    relationship to each other), flattening them into one arrow line
    falsely implies one path depends on/follows the other. This was a
    confirmed bug: even courses where the TARGET itself has only one
    direct prerequisite (e.g. CSCI417 -> CSCI208) still hit this, because
    the actual branch point (CSCI208) was buried one level deeper - a
    fix that only checked the target's own prerequisite count entirely
    missed this case. This function checks for branching recursively at
    every node instead, so it's caught no matter how deep it occurs.

    Produces "(branch A) AND (branch B) -> X(name)" wherever a genuine
    branch point exists, using recursion so nested/multiple branch points
    anywhere in the chain are all handled the same way. For a purely
    linear chain (no branch point anywhere), this produces the exact same
    flat "A -> B -> C -> D" string as
    get_full_prerequisite_chain_registration_order() - grouping
    parentheses only appear where a real branch exists.
    """
    all_courses = load_all_tracks()
    courses_by_code = {}
    for c in all_courses:
        if track is None or c["track"] == track:
            courses_by_code.setdefault(c["code"], c)
    if track is not None:
        for c in all_courses:
            courses_by_code.setdefault(c["code"], c)

    def _describe(code: str) -> str:
        course = courses_by_code.get(code)
        if not course:
            return code
        label = f"{code}({course['name']})"
        prereqs = course.get("prerequisites", [])
        if not prereqs:
            return label
        if len(prereqs) == 1:
            return f"{_describe(prereqs[0])} -> {label}"
        branch_descriptions = [f"({_describe(p)})" for p in prereqs]
        return " AND ".join(branch_descriptions) + f" -> {label}"

    return _describe(course_code)


def build_forward_prereq_context(course_codes: list[str], track: str | None = None, mode: str = "direct") -> list[dict]:
    """
    Builds context chunks stating each course's ACTUAL prerequisites,
    directly from the data, explicitly including the case where it's
    empty, so GPT states "no prerequisite is listed" honestly instead of
    inferring one from plan sequencing.

    mode="direct" (default): only the course's immediate, direct
    prerequisite(s) - what a plain "what are the prerequisites for X"
    question should get, without overwhelming the student with an
    unrequested full chain.

    mode="chain": the full recursive prerequisite chain (prerequisites of
    prerequisites, all the way back), presented target-first as "X requires
    Y" facts - for questions that explicitly ask about a "chain" ("full
    prerequisite chain", "entire chain", etc).

    mode="chain_blocking": same full recursive chain, but presented
    root-first as a take-able sequence ("do A, then B, then C to reach X")
    - specifically for "what's blocking me from X" phrasing, which asks a
    different question (what do I need to do, in order) than "chain" mode
    (what does X require). Kept as a SEPARATE mode rather than including
    both presentations in one chunk - mixing them previously caused the
    reversed order to leak into explicit "full chain" answers too, since
    GPT would pick either one somewhat inconsistently, which was the wrong
    fix; keeping the two modes structurally separate removes that
    ambiguity at the code level instead of leaving it to GPT to sort out.
    """
    extra_chunks = []
    for code in course_codes:
        course = get_course_prerequisites(code, track=track)
        if course is None:
            text = f"{code} was not found in the course data - cannot confirm its prerequisites."
        elif course["prerequisites"]:
            prereq_list = ", ".join(course["prerequisites"])
            if mode in ("chain", "chain_blocking"):
                full_chain = get_full_prerequisite_chain(code, track=track)
                if len(full_chain) > len(course["prerequisites"]):
                    edges = get_full_prerequisite_chain_edges(code, track=track)
                    edge_lines = []
                    for c_code, c_name, c_prereqs in edges:
                        if c_prereqs:
                            edge_lines.append(f"{c_code} ({c_name}) requires: {', '.join(c_prereqs)}")
                        else:
                            edge_lines.append(f"{c_code} ({c_name}) has no further prerequisites - this is a starting point with nothing required before it")
                    if mode == "chain":
                        # Explicit "full chain"/"prerequisite chain" phrasing:
                        # present as "X requires Y" facts, target-first - this
                        # is the ONLY presentation given for this mode, so
                        # there's no ambiguity for GPT to mis-pick between two
                        # styles (that ambiguity was a real bug: mixing both
                        # styles into one chunk caused this ordering to leak
                        # into "what's blocking me" answers and vice versa).
                        chain_text = (
                            " The FULL prerequisite chain (including indirect prerequisites of "
                            "prerequisites, computed directly from the course data), stated as "
                            "explicit requirement relationships: "
                            + " | ".join(edge_lines) + ". IMPORTANT when a course has TWO OR MORE "
                            "prerequisites listed together (e.g. \"X requires: A, B\") - both A and "
                            "B are prerequisites of X specifically, together, not of two different "
                            "unrelated courses; keep them grouped under X's own step, never split "
                            "across separate disconnected steps, and NEVER omit/drop one of the two "
                            "just for brevity - both branches must appear in your answer every "
                            "time, with none skipped. This applies EVEN IF this course is one of "
                            "several courses being asked about at once in the same message (a "
                            "batch/multi-course question) - do not shorten or drop a branch for "
                            "any one course just because there are other courses to also cover in "
                            "the same answer; give every course its own complete chain, in full."
                        )
                    else:
                        # mode == "chain_blocking": "what's blocking me from X"
                        # phrasing specifically - present the root-first,
                        # take-able order (the reverse direction from "chain"
                        # mode above), and make clear every course in the
                        # chain counts as a blocker, not just the direct one.
                        # Uses get_full_prerequisite_chain_grouped_text(),
                        # which correctly groups branch points with "AND" +
                        # parentheses wherever they occur (at any depth) -
                        # for a purely linear chain this produces the exact
                        # same flat "A -> B -> C" string as before.
                        grouped_text = get_full_prerequisite_chain_grouped_text(code, track=track)
                        chain_text = (
                            " Here is the FULL prerequisite chain, already computed in the exact "
                            "order/structure a student would need to complete it in (earliest/root "
                            "course(s) first, ending with the target course itself): "
                            + grouped_text + ". Present your answer by reusing this EXACT string "
                            "above verbatim, including each course's name in parentheses - do NOT "
                            "strip the names out and show bare codes only, and do NOT abbreviate "
                            "it as a placeholder pattern like \"A -> B -> C\". If the string "
                            "contains \"(...) AND (...)\" - this means those are TWO SEPARATE, "
                            "INDEPENDENT branches that both must be completed but have NO "
                            "relationship to each other and can be done in any relative order - "
                            "present them as clearly separate paths/branches (e.g. under separate "
                            "headings or bullet groups), and NEVER merge them into a single "
                            "flattened arrow chain (e.g. never write \"...-> MATH111 -> MATH211 "
                            "->...\" as if one branch followed the other), since that would "
                            "falsely imply one branch depends on or follows the other - reproduce "
                            "the AND-grouping structure, not a flattened version of it. If there "
                            "is no \"AND\" in the string (a purely linear chain), present it as a "
                            "single arrow chain exactly as given. Reproduce the actual codes AND "
                            "names shown, ending with " + code + " itself, exactly as given. NOT "
                            "a numbered list. Do not reformat it into \"X requires Y\" facts "
                            "either - that phrasing belongs to \"full chain\" questions, not this "
                            "one. This also means EVERY course in this structure blocks the "
                            "student from " + code + " until completed, not just the one direct "
                            "prerequisite - a course several steps back still blocks them, since "
                            "they can't reach " + code + " without passing through it first. Do "
                            "not answer with only the direct prerequisite when this structure has "
                            "more than one course in it."
                        )
                else:
                    chain_text = ""
            else:
                chain_text = ""
            text = (
                f"{code} ({course['name']})'s ACTUAL direct listed prerequisite(s), taken "
                f"directly from the course data: {prereq_list}.{chain_text} Do not add any "
                f"other course as a prerequisite for {code} beyond what is listed here, even "
                f"if other courses appear earlier in a suggested semester plan - appearing "
                f"earlier in a plan sequence is not the same as being an official prerequisite."
            )
        else:
            text = (
                f"{code} ({course['name']}) has NO prerequisites listed in the course data. "
                f"Do not state or imply that any specific course is required before {code} - "
                f"if it appears later in a suggested semester plan, that reflects the plan's "
                f"suggested sequencing only, not an official prerequisite requirement."
            )
        extra_chunks.append({
            "id": f"forward_prereq_lookup::{code}::{track or 'any'}",
            "document": text,
            "metadata": {"source_type": "prerequisite_lookup", "course_code": code},
        })
    return extra_chunks


def semantic_search(question: str, n_results: int = 5, source_type: str | None = None) -> list[dict]:
    """
    Embeds the question and retrieves the top-N most similar chunks.
    Optionally restrict to one source_type ('course', 'faq', 'academic_plan').
    """
    collection = get_collection()
    query_embedding = embed_query(question)

    where = {"source_type": source_type} if source_type else None
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where,
    )

    chunks = []
    for id_, doc, meta, dist in zip(
        results["ids"][0], results["documents"][0], results["metadatas"][0], results["distances"][0]
    ):
        chunks.append({"id": id_, "document": doc, "metadata": meta, "distance": dist})
    return chunks


_SCHEDULE_INTENT_KEYWORDS = [
    "academic plan", "what should i take", "what to take",
    "which courses should i take", "credit hours remaining", "next semester",
    "what courses", "course load", "my plan", "ch left", "ch remaining",
    "credit hours left", "hours left", "credits left", "credits remaining",
    "how many ch", "remaining courses", "courses remaining", "courses left",
    "semester total", "every semester", "list every course",
]
_YEAR_WORDS = ["sophomore", "junior", "senior", "freshman"]


def is_schedule_related(question: str) -> bool:
    """
    Detects whether a question is actually asking about a semester
    schedule/academic plan, as opposed to just mentioning a year level
    ("I'm a sophomore, is retaking with a D allowed?") while asking about
    something else entirely (a policy question, in that example). A bare
    year word alone is NOT enough - it must be combined with actual
    schedule-intent language (or a strong standalone phrase like "academic
    plan"), otherwise questions that merely self-identify a year get
    wrongly routed into asking for stream/placement/track.
    """
    lowered = question.lower()
    if any(kw in lowered for kw in _SCHEDULE_INTENT_KEYWORDS):
        return True
    has_year_word = any(kw in lowered for kw in _YEAR_WORDS)
    # Word-boundary match required here - a plain substring check on "take"
    # would wrongly match inside "retake", which has the opposite meaning
    # (repeating a course already taken, not planning what to take next).
    has_schedule_verb = re.search(r"\b(take|register|schedule|plan)\b", lowered) is not None
    return has_year_word and has_schedule_verb


def multi_type_semantic_search(question: str, per_type_n: dict | None = None) -> list[dict]:
    """
    Runs semantic search separately per source_type (course/faq/academic_plan)
    and merges the results, sorted by distance.

    Why this matters: a single flat search across all 236+ chunks structurally
    favors whichever type has the most chunks (courses: 179, vs faq: 50,
    vs academic_plan: 8), since ChromaDB's underlying search is an
    approximate nearest-neighbor algorithm, not a brute-force check of
    every chunk. With a small n_results and a heavily imbalanced pool, a
    genuinely closer FAQ/plan chunk can get crowded out by several
    "close enough" course chunks purely because there are so many more of
    them - not because they're semantically better matches. Searching each
    type separately guarantees fair representation regardless of how many
    chunks exist in each category.

    per_type_n defaults to {"faq": 5, "course": 3, "academic_plan": 2} -
    FAQ gets more room than the others because FAQ entries frequently
    cluster around overlapping topics (e.g. "grades" touches Moodle
    grades, official transcript requests, AND the Self-Service grades
    report - 3 different entries competing for the same conceptual
    space), so a tight top-3 cutoff risks losing the genuinely best match
    to close-but-wrong neighbors. Courses/plans don't cluster this way
    nearly as often.
    """
    if per_type_n is None:
        per_type_n = {"course": 3, "faq": 5, "academic_plan": 2}
    all_chunks = []
    for source_type, n in per_type_n.items():
        all_chunks.extend(semantic_search(question, n_results=n, source_type=source_type))
    all_chunks.sort(key=lambda c: c["distance"])
    return all_chunks


def dual_semantic_search(question: str, retrieval_query: str, per_type_n: dict | None = None) -> list[dict]:
    """
    Runs multi_type_semantic_search on both the bare current question and
    the history-augmented retrieval_query (see retrieve_context), then
    merges results by chunk id, keeping the better (lower) distance
    wherever both searches found the same chunk.

    Why: retrieval_query alone caused a regression - a self-contained
    question with an almost-verbatim FAQ match ("how to apply for medium
    of instruction") got its otherwise-excellent direct match diluted when
    an unrelated, lengthy PREVIOUS turn's text was prepended into the
    embedding query, shifting it away from the actual topic. Genuine
    follow-ups ("are both of those overall gpa?") still need that
    augmentation to resolve at all. Running both and merging gets the
    benefit for follow-ups without the cost for self-contained questions -
    a chunk that's a great match for the bare question still surfaces even
    if the augmented query drifted elsewhere.

    Only runs a second search when retrieval_query actually differs from
    question (i.e. there's history to blend in) - otherwise this would
    just double the embedding calls for no benefit.
    """
    primary = multi_type_semantic_search(question, per_type_n=per_type_n)
    if retrieval_query == question:
        return primary
    augmented = multi_type_semantic_search(retrieval_query, per_type_n=per_type_n)
    best_by_id: dict[str, dict] = {}
    for c in primary + augmented:
        existing = best_by_id.get(c["id"])
        if existing is None or c["distance"] < existing["distance"]:
            best_by_id[c["id"]] = c
    merged = list(best_by_id.values())
    merged.sort(key=lambda c: c["distance"])
    return merged


def retrieve_context(
    question: str,
    n_results: int = 5,
    conversation_text: str = "",
    recent_turn_text: str = "",
    last_assistant_message: str = "",
) -> dict:
    """
    Main retrieval entry point used by the FastAPI endpoint. Returns:
    {
        "chunks": [...],           # the chunks to feed to GPT as context
        "used_structured_lookup": bool,
        "missing_plan_fields": [...],  # non-empty only if question seems
                                         # plan-related but fields are
                                         # incomplete - caller can decide
                                         # to ask a clarifying question
    }

    conversation_text: the student's PRIOR messages from this conversation
    (concatenated). Field detection scans both this and the current
    question, so a student who said "I'm scientific sciences, normal,
    big data" two messages ago doesn't get re-asked for those fields on
    every follow-up. Schedule-INTENT detection, by contrast, only looks at
    the current question - whether THIS message is asking about a plan is
    a property of this message, not of the conversation's past.

    recent_turn_text: the last exchange (previous question + previous
    answer), used ONLY to build retrieval_query below for semantic search -
    see retrieval_query's own comment for why. Never fed into intent
    detectors, which must only see the current question.
    """
    combined_text = f"{conversation_text} {question}" if conversation_text else question

    # Short follow-ups ("are you talking in terms of overall gpa?", "what
    # about the second one?") carry almost no retrievable signal on their
    # own - embedded alone, they match whatever generic chunk happens to
    # share a keyword, not the chunk the PREVIOUS answer was actually
    # about. Prepending the last exchange gives the embedding something to
    # anchor to. Only used for semantic search below - never passed to
    # intent detectors (is_schedule_related, _wants_remaining_breakdown,
    # substitution/forward-prereq detection), which need to judge only
    # what THIS message says, not what was just discussed.
    retrieval_query = f"{recent_turn_text} {question}" if recent_turn_text else question

    detected = detect_plan_case_fields(combined_text)
    # Field-count alone is NOT used as an independent signal here, even at
    # 3/3 fields - a student can state their full academic identity
    # (stream + placement + track) purely as self-description while
    # asking about something completely unrelated (e.g. "As a senior
    # [full identity], how do I apply for Medium of Instruction"), and
    # routing that into the narrow plan-lookup branch would starve it of
    # the wider FAQ search it actually needs. Detected fields are only
    # USED (to do the exact plan-case lookup) once genuine schedule-intent
    # language already confirms this really is a schedule question.
    seems_plan_related = is_schedule_related(question)

    # "What courses ..." is one of the _SCHEDULE_INTENT_KEYWORDS (meant for
    # things like "what courses should I take next semester"), but the same
    # opening phrase also legitimately starts forward-prerequisite/chain
    # questions ("what courses are blocking me from X") and substitution
    # questions ("what courses can I take instead of X") - neither of which
    # needs the student's stream/placement/track at all, since a course's
    # actual prerequisites don't depend on those. This was a real bug: "What
    # courses are blocking me from taking Computer Vision Systems?" got
    # routed into asking for stream/placement/track before ever reaching the
    # correct, self-contained get_full_prerequisite_chain() lookup - fields
    # the question never needed, for a course whose chain is identical
    # regardless of the student's own plan. If this message resolves to an
    # actual forward-prereq or substitution match, that structured lookup
    # takes priority and suppresses schedule-intent routing entirely.
    if seems_plan_related:
        _fwd_codes, _ = detect_forward_prereq_intent(question)
        _sub_codes = detect_substitution_intent(question)
        if _fwd_codes or _sub_codes:
            seems_plan_related = False

    # If the assistant's IMMEDIATELY PRECEDING turn was itself the plan-
    # fields clarifying question ("could you tell me your stream/English
    # placement/track"), treat this reply as continuing that flow even if
    # it has no schedule-intent language of its own. This was a real,
    # confirmed bug: a bare "Scientific Sciences, Normal" answering that
    # exact question has none of is_schedule_related()'s trigger words, so
    # seems_plan_related was False, len(detected) was only 2/3 (no track
    # given), and NEITHER branch below fired - the request fell through to
    # the generic semantic-search fallback, which returned
    # missing_plan_fields=[] and silently retrieved a real (but arbitrary,
    # unconfirmed) academic-plan chunk via similarity alone. The student
    # never said a track, but got a fully confident, detailed 8-semester
    # plan back anyway, quietly guessing one. Checking for the clarifying
    # question's own distinctive phrasing in the prior turn is a precise,
    # low-risk signal - it can only match a message this exact code wrote.
    if not seems_plan_related and last_assistant_message:
        plan_clarifying_markers = (
            "Big Data or Multimedia",
            "Scientific Math or Scientific Sciences",
            "Intensive or Normal",
        )
        if any(marker in last_assistant_message for marker in plan_clarifying_markers):
            seems_plan_related = True

    # Narrow intent check for whether THIS question actually wants the
    # heavy CH/remaining-courses data, as opposed to merely being asked in
    # a conversation where completed courses were mentioned earlier. Reused
    # below to gate extra_structured_chunks/remaining_plan_chunks so an
    # unrelated follow-up (e.g. "my schedule got rejected, what do i do",
    # asked right after establishing plan context) doesn't get buried under
    # an irrelevant CH data dump that crowds out the FAQ answer it needs.
    wants_breakdown = seems_plan_related or _wants_remaining_breakdown(question)

    # Bulk "I finished these N courses" detection scans combined_text (not
    # just the current question) for the same reason plan-field detection
    # does above: a student states their completed course list once, then
    # asks follow-ups like "give me the credit hours for each" - that
    # follow-up alone contains no course codes at all, so without also
    # scanning history, detection would silently fail on every turn after
    # the first, and GPT would fall back to guessing credit hours from its
    # own (unreliable) memory of the conversation instead of using the
    # grounded, pre-computed lookup.
    #
    # Bulk detection takes priority over single-course substitution/
    # forward-prereq detection - a student listing 22 completed courses is
    # clearly not asking "what can I take instead of THIS one course" for
    # each of them, and running that detection too would dump 22
    # irrelevant reverse-prerequisite paragraphs into context alongside
    # the actually-needed credit-hour breakdown.
    bulk_completed_codes = detect_bulk_completed_courses(combined_text)
    if bulk_completed_codes and wants_breakdown:
        extra_structured_chunks = build_bulk_credit_hours_context(
            bulk_completed_codes, track=detected.get("track")
        )
    elif bulk_completed_codes:
        # Completed courses were mentioned earlier in the conversation, but
        # THIS question isn't actually asking about credit hours/remaining
        # courses - skip the heavy CH chunks rather than stuffing them into
        # context ahead of whatever this question actually needs. Bulk
        # detection still takes priority over substitution/forward-prereq
        # below (unchanged reasoning: a student who's listed completed
        # courses isn't asking a single-course substitution question).
        extra_structured_chunks = []
    else:
        substitution_codes = detect_substitution_intent(question)
        substitution_chunks = (
            build_substitution_context(substitution_codes, track=detected.get("track"))
            if substitution_codes else []
        )

        forward_prereq_codes, forward_prereq_mode = detect_forward_prereq_intent(question)
        forward_prereq_chunks = (
            build_forward_prereq_context(forward_prereq_codes, track=detected.get("track"), mode=forward_prereq_mode)
            if forward_prereq_codes else []
        )
        extra_structured_chunks = substitution_chunks + forward_prereq_chunks

    # Once the student has established BOTH their full profile (all 3
    # fields) AND their completed courses earlier in the conversation,
    # that combination is itself strong evidence every subsequent message
    # is still part of the same plan/progress conversation - even if THIS
    # specific message doesn't happen to contain a schedule-intent
    # keyword (e.g. "how many CH left", "list every course CH" - neither
    # matches any fixed phrase, but both are obviously still about the
    # student's plan given what's already been established).
    plan_context_established = len(detected) == 3 and bool(bulk_completed_codes)

    if (seems_plan_related or plan_context_established) and len(detected) == 3:
        if is_track_undecided(combined_text):
            # Student hasn't chosen a track yet - show only the shared
            # years-1-2 curriculum, never naming a specific track or
            # revealing 3rd/4th-year courses. See
            # build_shared_early_years_context()'s docstring for the real
            # bug this fixes. Once the student states an actual track,
            # is_track_undecided() returns False and the full 4-year plan
            # below runs exactly as before.
            shared_chunks = build_shared_early_years_context(
                detected["stream"], detected["english_placement"], detected["track"]
            )
            extra = dual_semantic_search(question, retrieval_query)
            return {
                "chunks": shared_chunks + extra_structured_chunks + extra,
                "used_structured_lookup": True,
                "missing_plan_fields": [],
            }

        case_chunk = get_academic_plan_case(
            detected["stream"], detected["english_placement"], detected["track"]
        )
        if case_chunk:
            # If the student has ALSO stated which courses they've
            # completed (anywhere in this conversation), compute the real
            # remaining-courses-per-semester breakdown directly, rather
            # than handing GPT the full 8-semester plan text plus a
            # separate completed-courses list and hoping it can correctly
            # subtract one from the other itself - this is exactly the
            # kind of set-difference/re-bucketing operation GPT has been
            # shown to get badly wrong when left to do it from raw text.
            remaining_plan_chunks = []
            direct_answer = None
            if bulk_completed_codes and wants_breakdown:
                raw_case = get_raw_academic_plan_case(
                    detected["stream"], detected["english_placement"], detected["track"]
                )
                if raw_case:
                    remaining_plan_chunks = build_remaining_plan_context(raw_case, bulk_completed_codes)
                    # Only bypass GPT with the direct answer when THIS
                    # question specifically asks for the remaining-courses
                    # breakdown - not for every message once a plan
                    # conversation is established (e.g. "should I worry
                    # about my remaining courses" deserves a real
                    # conversational answer, not a raw data dump).
                    if _wants_remaining_breakdown(question):
                        direct_answer = build_remaining_plan_direct_answer(raw_case, bulk_completed_codes)

            # Also grab generic semantic matches (FAQ/course context
            # relevant to the specific question) alongside the exact plan
            # case. Uses the balanced multi-type search (not a narrow flat
            # search) specifically because plan_context_established (above)
            # can route a genuinely UNRELATED later question into this
            # branch too (e.g. "how do I apply for medium of instruction",
            # asked after establishing plan context earlier in the same
            # conversation) - a narrow search here would risk starving that
            # kind of question of the FAQ answer it actually needs, the
            # same crowding bug fixed earlier for self-study/medium-of-
            # instruction. Widening this is the mitigation for that risk.
            #
            # academic_plan is EXCLUDED from this search whenever
            # remaining_plan_chunks exists - otherwise this generic search
            # can independently smuggle back in a full-plan chunk (the same
            # one just deliberately dropped below, or even a DIFFERENT
            # case's chunk) showing competing aggregate semester totals,
            # completely bypassing the case_chunk removal.
            if remaining_plan_chunks:
                extra = dual_semantic_search(question, retrieval_query, per_type_n={"course": 3, "faq": 5})
            else:
                extra = dual_semantic_search(question, retrieval_query)

            # When the remaining-plan breakdown was successfully built, the
            # full 8-semester case_chunk is DROPPED entirely rather than
            # merely reordered/de-emphasized. Testing showed that even with
            # the authoritative chunk placed first and explicitly labeled
            # "verbatim, do not reconcile" - GPT still tried to cross-
            # reference the case_chunk's semester-level AGGREGATE totals
            # (which include already-completed courses) against the
            # remaining-only breakdown, corrupting individual course
            # figures that were separately proven correct in isolation.
            # Removing the competing signal outright is more reliable than
            # instructing the model to ignore it.
            #
            # More generally, case_chunk is a large block of text - only
            # worth including when this question actually concerns the
            # plan itself (wants_breakdown). When we're only in this branch
            # because plan_context_established routed a genuinely unrelated
            # follow-up here (the FAQ safety-net case described above),
            # including case_chunk would just crowd out the FAQ answer with
            # irrelevant plan text - so it's dropped in that case too, and
            # `extra` (the widened FAQ/course search) is returned alone.
            if remaining_plan_chunks:
                chunks_to_return = extra
            elif wants_breakdown:
                chunks_to_return = [case_chunk] + extra
            else:
                chunks_to_return = extra

            return {
                # Authoritative, pre-computed chunks (remaining_plan_chunks,
                # extra_structured_chunks - e.g. bulk credit-hour totals) go
                # first.
                "chunks": remaining_plan_chunks + extra_structured_chunks + chunks_to_return,
                "used_structured_lookup": True,
                "missing_plan_fields": [],
                "direct_answer": direct_answer,
            }

    if seems_plan_related and len(detected) < 3:
        all_fields = {"stream", "english_placement", "track"}
        missing = list(all_fields - set(detected.keys()))
        # Still return generic semantic results so the endpoint has
        # something to fall back on if it decides not to ask a
        # clarifying question, but flag what's missing either way.
        return {
            "chunks": dual_semantic_search(question, retrieval_query) + extra_structured_chunks,
            "used_structured_lookup": False,
            "missing_plan_fields": missing,
        }

    return {
        "chunks": dual_semantic_search(question, retrieval_query) + extra_structured_chunks,
        "used_structured_lookup": False,
        "missing_plan_fields": [],
    }
