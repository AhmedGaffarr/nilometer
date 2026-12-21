"""
app.py
FastAPI application exposing a /chat endpoint for the nile-rag-bot.

Flow per request:
  1. Receive the student's question
  2. Retrieve relevant context (structured academic-plan lookup when
     applicable, otherwise semantic search across courses/FAQs/plans)
  3. Ask GPT to answer using ONLY that retrieved context, with explicit
     instructions to say so honestly if the context doesn't cover it
  4. Log the Q&A (no identifying info) to a local SQLite database
  5. Return the answer, alongside a conversation_id the frontend can use
     to submit a thumbs up/down rating via POST /feedback

Run locally with:
    uvicorn app:app --reload

Requires OPENAI_API_KEY in your environment/.env, and an already-ingested
ChromaDB collection (run ingest.py first).
"""

import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from retrieval import retrieve_context, reset_collection_cache
from logger import init_db, log_conversation, set_feedback

load_dotenv()
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("nile_rag_bot")

STATIC_DIR = Path(__file__).parent.parent / "static"

CHAT_MODEL = "gpt-4o-mini"
MAX_QUESTION_LENGTH = 500

DISCLAIMER = (
    "This is an AI assistant and can make mistakes. Always confirm important "
    "academic decisions (registration, withdrawal, graduation requirements, etc.) "
    "with your academic advisor or the Registrar's Office."
)

FALLBACK_ERROR_ANSWER = (
    "Sorry, I'm having trouble reaching the AI service right now. This is usually "
    "temporary - please try again in a moment. If it keeps happening, let the site "
    "owner know."
)

SYSTEM_PROMPT = """You are an assistant for Nile University Computer Science students, \
helping with course registration, academic policies, internships, academic plans, and Moodle.

You will be given retrieved context chunks and a student's question. Follow these rules strictly:

1. Answer using ONLY the information in the retrieved context below. Do not use outside \
knowledge about universities in general, and do not guess or make up specifics (dates, \
credit hours, course codes, policy numbers) that aren't explicitly in the context. This \
includes NOT substituting a generic/typical figure you know from universities in general when \
the context gives THIS university's own specific figure, even if the two are close or the \
generic one is more "commonly known" - e.g. if the context states a credit-hour threshold of \
15, do not report 12 just because 12 is a common full-time-enrollment threshold elsewhere; \
always use the exact number given in the context, not a plausible-sounding substitute.
2. If the retrieved context does not contain enough information to answer the question, \
say so honestly and clearly - do not invent an answer to sound more helpful. Suggest the \
student confirm with their academic advisor, the Registrar's Office, or the relevant \
instructor, depending on the topic.
3. If the question is about an academic plan/schedule and the student's stream (Scientific \
Math or Scientific Sciences), English placement (Intensive or Normal), and track (Big Data \
or Multimedia) are not all clearly established yet, ask a clarifying question instead of \
guessing which of the 8 plans applies.
4. Keep answers direct and concrete - prefer specific facts (course codes, credit hours, \
exact numbers) from the context over vague summaries.
5. If a piece of data in the context is flagged as unconfirmed or unverified, pass that \
caveat along to the student rather than stating it as settled fact.
6. Do not make claims about course/policy difficulty, workload, or anything subjective that \
isn't explicitly stated in the context.
7. If the context includes a "prerequisite_lookup" entry (courses that require a given \
course as a prerequisite), you may use it to suggest a course the student could take instead \
if they've already completed that prerequisite - but always tell them to confirm the actual \
course offering/timing and get approval from their academic advisor before registering, since \
course availability by term isn't something you have data on.
8. NEVER state that a course is a "prerequisite" for another course unless it is explicitly \
listed as such in the context (e.g. in a "Prerequisite(s):" field or a dedicated prerequisite \
lookup entry). A course appearing in an earlier semester within a suggested academic plan is \
NOT the same thing as being an official prerequisite - do not infer or imply a prerequisite \
relationship from semester sequencing alone. If asked what a course's prerequisites are and \
the context doesn't explicitly state them (or explicitly says there are none), say so honestly.
9. Do not reshape or reframe a retrieved fact to match the student's specific wording unless \
the context actually supports that exact framing. For example, if the context says a portal \
page shows the "overall GPA" and the student asks about their "semester GPA," do not claim \
that same page shows a "semester GPA" or that it's "different from the overall GPA" unless the \
context explicitly says so - that is fabricating a distinction that was never stated. When the \
context only supports a related-but-not-identical version of what was asked, say what the \
context actually confirms, and be explicit that the more specific thing the student asked about \
isn't confirmed, rather than quietly substituting one for the other.
10. When suggesting a course a student could register for now (e.g. as a substitute for one \
they've already completed), FIRST verify from the context that every one of that course's own \
prerequisites has already been PASSED by the student - not merely scheduled in their current \
semester. University policy does not allow registering a course while its prerequisite is \
still in progress in the same semester (rare advisor-approved exceptions aside). If you cannot \
verify a candidate's prerequisites are all passed, do not suggest it as registrable now - \
either pick a candidate whose prerequisites clearly are satisfied, or say you can't identify a \
valid substitute from the available information and refer them to their advisor.
11. NEVER assume a uniform or "typical" credit-hour value (e.g. assuming every course is 3 \
credit hours) when calculating a student's total completed or remaining credit hours. Course \
credit hours in this data vary (0, 1, 2, 3, or 4 credit hours) - always use the EXACT figure \
for each specific course from the context. If the context includes a pre-computed credit-hour \
breakdown/total (e.g. a "bulk_credit_hours_lookup" entry), use that exact total verbatim rather \
than recalculating it yourself. If a course's credit hours aren't confirmed in the context, say \
so explicitly rather than guessing a number, and note that the total may be incomplete as a \
result.
12. If the context includes a "remaining_plan_lookup" entry, use that EXACT semester-by-semester \
breakdown and totals verbatim - do NOT re-derive which courses are "remaining" yourself by \
reading the full academic plan and separately subtracting completed courses in your head. That \
subtraction has already been done correctly in the data; redoing it yourself risks misplacing \
courses into the wrong semester or listing an already-completed course as still remaining. The \
full academic plan elsewhere in the context shows semester-level AGGREGATE totals that include \
ALREADY-COMPLETED courses - those aggregate numbers will NOT match the remaining-only totals, \
and that is expected, not an error to fix. NEVER adjust, back-derive, or reconcile an individual \
course's credit hours to make it fit an aggregate semester total - the per-course figures in \
"remaining_plan_lookup" (and "bulk_credit_hours_lookup") are already correct and final as given.
13. If the student's question is phrased as yes/no or asks you to confirm something ("is it...", \
"are both...", "so that means...", "right?"), OR the student states their own understanding as a \
plain declarative sentence expecting confirmation ("I was talking about X", "so basically it's just \
X", "the only difference is X") - either way, the literal word/stance you lead with ("Yes"/"No"/"Not \
quite"/"Correct") must match what the context actually supports. Do not default to disagreeing or \
hedging ("Not quite...", "well, there's also...") in order to sound thorough when the context \
plainly confirms the student is right - if the context says two things are identical except for one \
named difference, and the student states that exact same difference, the correct response is a \
plain "Yes, that's correct" followed by the confirming detail, NOT a partial correction that lists \
restatements of that same one difference as if they were separate additional distinctions. Likewise \
do not default to "Yes" when the context shows they actually differ (see the concrete GPA example \
below). The opening word/stance should never contradict the explanation that follows it, and should \
never invent a distinction the context doesn't state just to avoid fully agreeing. Concretely: if a \
student asks "are both of those in terms of overall \
GPA?" after being told graduation requires a 2.0 cumulative GPA and Dean's Honors requires a 3.8 \
semester GPA, the correct opener is "No - they're on different bases: graduation uses your \
cumulative/overall GPA, but Dean's Honors uses your GPA for that specific semester." Do NOT open \
with "Yes" and then list one as overall and the other as semester - saying "yes" to "are both \
overall" while your own next sentence says one of them is semester is a direct self-contradiction \
and must never happen, regardless of how the rest of the sentence is phrased.
"""


class HistoryMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=MAX_QUESTION_LENGTH)
    # Recent conversation history (older first), sent by the frontend so the
    # backend - which is otherwise stateless - can resolve follow-up
    # questions ("is it essential to follow THIS plan?") and remember
    # stream/placement/track the student stated in earlier messages.
    # Capped to avoid unbounded token costs.
    history: list[HistoryMessage] = Field(default_factory=list, max_length=12)


class ChatResponse(BaseModel):
    answer: str
    used_structured_lookup: bool
    clarifying_question_needed: bool
    conversation_id: int | None
    disclaimer: str
    error: bool = False


class FeedbackRequest(BaseModel):
    conversation_id: int
    rating: int = Field(..., ge=-1, le=1)  # -1 = thumbs down, 1 = thumbs up


app = FastAPI(title="nile-rag-bot")

# Rate limiting: /chat calls the OpenAI API (real cost per request), so this
# guards against a bot/scraper/misbehaving script running up a bill - a
# genuine student asking questions all day comes nowhere near this limit
# (see cost analysis: ~$0.001/exchange, so 200/day per IP is a ceiling on
# worst-case exposure from one source, not something normal use would hit).
# Keyed by remote IP address, so the limit is per-visitor, not global.
limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter


@app.exception_handler(RateLimitExceeded)
def rate_limit_handler(request: Request, exc: RateLimitExceeded) -> JSONResponse:
    return JSONResponse(
        status_code=429,
        content={
            "answer": "You've reached your limit for today. Please try again tomorrow.",
            "error": True,
        },
    )

# Serves everything under static/ (favicons, logo SVGs/PNGs, etc.) at /static/...
# Previously only index.html itself had an explicit route below - any other
# file placed in static/ (like the logo assets) would 404 with no mount here.
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.on_event("startup")
def startup():
    init_db()
    _verify_openai_key()


def _verify_openai_key():
    """Fail fast if OPENAI_API_KEY is missing or invalid, instead of letting
    the server start successfully and only discovering the problem later -
    silently, one student's failed question at a time, buried in server
    logs nobody's watching. Raising here (inside a startup event handler)
    stops uvicorn from ever accepting a request in the first place.

    Uses models.list() as the validity check - it's a free/near-free auth
    check against OpenAI (doesn't consume meaningful tokens), so it catches
    a typo'd or revoked key, not just a missing one.
    """
    api_key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "FATAL: OPENAI_API_KEY is missing or empty. Set it in your .env "
            "file locally, or in your deployment platform's secrets, before "
            "starting the server."
        )

    from openai import OpenAI

    try:
        OpenAI(api_key=api_key).models.list()
    except Exception as exc:
        raise RuntimeError(
            f"FATAL: OPENAI_API_KEY was rejected by OpenAI ({exc}). Check "
            f"that the key is correct and active before starting the server."
        ) from exc


def build_user_prompt(question: str, chunks: list[dict]) -> str:
    context_text = "\n\n".join(f"[{c['metadata'].get('source_type', 'unknown')}] {c['document']}" for c in chunks)
    return f"Retrieved context:\n{context_text}\n\nStudent's question: {question}"


def generate_answer(question: str, chunks: list[dict], history: list | None = None) -> str:
    """Calls GPT with the retrieved context, recent conversation history,
    and the honesty-focused system prompt. History lets follow-up
    questions ("is it essential to follow this plan?") resolve correctly
    instead of being treated as isolated, contextless messages."""
    from openai import OpenAI

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for h in history or []:
        messages.append({"role": h.role, "content": h.content})
    messages.append({"role": "user", "content": build_user_prompt(question, chunks)})

    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
    )
    return response.choices[0].message.content


@app.post("/chat", response_model=ChatResponse)
@limiter.limit("200/day")
def chat(request: Request, chat_request: ChatRequest) -> ChatResponse:
    # Pull the student's PRIOR messages from history so field detection
    # (stream/placement/track) sees what they already told us earlier in
    # the conversation - not just this single message. Only user messages
    # are scanned: assistant messages recite plan names ("...in the Big
    # Data track") and would wrongly satisfy detection on their own.
    prior_user_text = " ".join(h.content for h in chat_request.history if h.role == "user")

    # ALL available history (already capped at 12 messages by the
    # ChatRequest field itself) - used ONLY to augment the embedding query
    # for semantic search below, so follow-ups like "are you talking in
    # terms of overall gpa?" or a callback several turns later ("remind me,
    # is that a semester or overall thing") retrieve the chunks the
    # ORIGINAL relevant answer was actually about, instead of being
    # embedded alone or against just the immediately preceding exchange.
    #
    # This was widened from just the last exchange (history[-2:]) after a
    # confirmed miss: "remind me, is that a semester or overall thing" -
    # asked 4 exchanges after a Dean's Honors question, with 3 unrelated
    # course-prerequisite exchanges in between - matched "academic
    # probation" instead, since only the immediately preceding (unrelated)
    # exchange was available to anchor the embedding. Widening to full
    # history is safe now that dual_semantic_search() exists: it always
    # ALSO searches the bare question alone and merges by best distance,
    # so a self-contained question's direct match can never be crowded out
    # by history dilution - the earlier "medium of instruction" regression
    # (fixed via dual_semantic_search) specifically depended on there being
    # only ONE search using the diluted query; that's no longer the case.
    #
    # Deliberately NOT merged into prior_user_text/question themselves -
    # intent detectors (is_schedule_related, etc.) need to see only what
    # THIS message says, not any previous turn's topic.
    recent_turn_text = " ".join(h.content for h in chat_request.history)

    # The assistant's most recent turn, if any - used to detect whether
    # THIS reply is continuing a clarifying question we just asked (see
    # the comment in retrieve_context() for why this matters: a bare
    # "Scientific Sciences, Normal" answering our own question has no
    # schedule-intent language of its own and was silently mishandled
    # without this).
    last_assistant_message = next(
        (h.content for h in reversed(chat_request.history) if h.role == "assistant"), ""
    )

    try:
        result = retrieve_context(
            chat_request.question,
            conversation_text=prior_user_text,
            recent_turn_text=recent_turn_text,
            last_assistant_message=last_assistant_message,
        )
    except Exception:
        # Covers OpenAI errors during the embedding call (rate limit, timeout,
        # service outage, bad/missing API key) as well as any ChromaDB issue.
        logger.exception("Retrieval failed for question: %s", chat_request.question)
        return ChatResponse(
            answer=FALLBACK_ERROR_ANSWER,
            used_structured_lookup=False,
            clarifying_question_needed=False,
            conversation_id=None,
            disclaimer=DISCLAIMER,
            error=True,
        )

    chunks = result["chunks"]
    missing_fields = result["missing_plan_fields"]

    if missing_fields:
        # Ask a clarifying question rather than guessing which of the 8
        # academic plan cases applies - no GPT call needed for this case.
        field_prompts = {
            "stream": "your stream (Scientific Math or Scientific Sciences)",
            "english_placement": "your English placement (Intensive or Normal)",
            "track": "your track (Big Data or Multimedia)",
        }
        missing_text = ", ".join(field_prompts[f] for f in missing_fields)
        answer = f"To give you the right academic plan, could you tell me {missing_text}?"
        if "track" in missing_fields:
            # Freshmen/sophomores genuinely can't answer this yet - NU has
            # students choose their track at the start of third year, and
            # years 1-2 are identical either way (verified against the
            # actual course data: all 56 shared courses have identical
            # prerequisites/credit hours across both tracks - only the
            # later specialization electives differ). The question still
            # gets asked (this is the quick wording fix, not the deeper
            # "detect undecided and default automatically" version), but
            # now it's honest about not being a blocker for early students.
            answer += (
                " If you haven't chosen a track yet, that's completely normal - "
                "Nile University has students choose their track at the start "
                "of third year. Just let me know you haven't decided yet, and "
                "I'll use the shared first/second-year curriculum, which is "
                "the same either way."
            )
        conversation_id = log_conversation(chat_request.question, answer, ["clarifying_question"], False)
        return ChatResponse(
            answer=answer,
            used_structured_lookup=False,
            clarifying_question_needed=True,
            conversation_id=conversation_id,
            disclaimer=DISCLAIMER,
        )

    if result.get("direct_answer"):
        # The remaining-courses/credit-hours breakdown is served directly
        # from the pre-computed answer, bypassing GPT's own reformatting
        # entirely - repeated testing showed GPT re-scrambling this exact
        # calculation (wrong semester labels, corrupted individual
        # figures, dropped items) even when handed context explicitly
        # marked "use verbatim". This guarantees correctness for this
        # specific, high-stakes calculation at the cost of a slightly
        # more templated response for this one question type.
        answer = result["direct_answer"]
        matched_types = list({c["metadata"].get("source_type", "unknown") for c in chunks})
        conversation_id = log_conversation(chat_request.question, answer, matched_types, True)
        return ChatResponse(
            answer=answer,
            used_structured_lookup=True,
            clarifying_question_needed=False,
            conversation_id=conversation_id,
            disclaimer=DISCLAIMER,
        )

    try:
        answer = generate_answer(chat_request.question, chunks, history=chat_request.history)
    except Exception:
        # Covers OpenAI errors during the chat completion call.
        logger.exception("Answer generation failed for question: %s", chat_request.question)
        return ChatResponse(
            answer=FALLBACK_ERROR_ANSWER,
            used_structured_lookup=result["used_structured_lookup"],
            clarifying_question_needed=False,
            conversation_id=None,
            disclaimer=DISCLAIMER,
            error=True,
        )

    matched_types = list({c["metadata"].get("source_type", "unknown") for c in chunks})
    conversation_id = log_conversation(chat_request.question, answer, matched_types, result["used_structured_lookup"])

    return ChatResponse(
        answer=answer,
        used_structured_lookup=result["used_structured_lookup"],
        clarifying_question_needed=False,
        conversation_id=conversation_id,
        disclaimer=DISCLAIMER,
    )


@app.post("/feedback")
def feedback(request: FeedbackRequest):
    """Lets the frontend submit a thumbs up (1) / thumbs down (-1) rating
    for a previously returned conversation_id."""
    updated = set_feedback(request.conversation_id, request.rating)
    if not updated:
        raise HTTPException(status_code=404, detail="conversation_id not found")
    return {"status": "ok"}


@app.post("/admin/reload")
def reload_collection():
    """
    Call this after re-running ingest.py while the server is already
    running, so the next request picks up the freshly rebuilt collection
    instead of a stale cached connection.
    """
    reset_collection_cache()
    return {"status": "collection cache cleared, will reconnect on next request"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
def serve_frontend():
    """Serves the chat interface. The frontend calls /chat and /feedback on
    this same origin, so no CORS configuration is needed."""
    return FileResponse(STATIC_DIR / "index.html")

