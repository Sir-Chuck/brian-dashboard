"""
Brian's Dashboard AI - a tiny custom MCP server.

Exposes tools that read Brian's personal life-log data and call the
Anthropic API live, on demand, to generate fresh content for Brian's
Dashboard (a Claude Dashboard-type Artifact). The Dashboard artifact
can't call the Anthropic API directly from inside its own sandbox, but
it CAN call a connector's tools - that's what this server is for.

Current tools:
  - get_reminder: surfaces one genuinely interesting, possibly-forgotten
    memory from a fresh random sample of Brian's life-log entries.
  - generate_counterpoint: reads one specific Writing essay or Thoughts
    entry (the dashboard passes its full text in) and writes a fresh,
    honest critique of it - a different angle, a counter-argument, or a
    few holes poked in the reasoning.
  - annotate_entry: reads one specific Writing essay or Thoughts entry and
    returns several verbatim-quoted passages each paired with a short
    margin-note comment, for the dashboard to render as inline annotations
    over the original text instead of one flowing critique.
  - whats_wrong_with_me: given a random sample of Brian's Thoughts and
    Writing entries, picks ONE that reflects a personal or external
    struggle and writes a short answer to "What's wrong with me?" in a
    lighthearted-therapist/thoughtful-friend voice.
  - unpack: summarizes one Thought, Writing essay, or pasted article, then
    offers a few different viewpoints/critiques/ways to go deeper, written
    in a "future-Brian talking to present-Brian" voice calibrated from a
    sample of his own writing - then continues as an open, multi-turn
    conversation across later calls (the dashboard passes the growing
    conversation back in each time; this server stays stateless).

Add more tools here over time (e.g. a live Thoughts Q&A tool) the same
way: write a function, decorate it with @mcp.tool(...), redeploy.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
from pathlib import Path
from typing import Any

from anthropic import Anthropic
from mcp.server.mcpserver import MCPServer
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse
from starlette.routing import Route

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("brians-dashboard-mcp")

DATA_DIR = Path(__file__).parent / "data"

# Cheapest/fastest current model as of Nov 2026. If Anthropic ships a newer
# Haiku later, update this (or just set CLAUDE_MODEL in Render's env vars
# instead of touching code).
DEFAULT_MODEL = "claude-haiku-4-5-20251001"
MODEL = os.environ.get("CLAUDE_MODEL", DEFAULT_MODEL)

# Shared secret Brian sets both here (Render env var) and in claude.ai's
# custom-connector setup (as the connector's bearer token). Keeps randoms
# on the internet from finding the URL and burning his API credits.
AUTH_TOKEN = os.environ.get("MCP_AUTH_TOKEN")

SAMPLE_SIZE = 30
# A handful of entries (the old 2017/2018 "Daily Journal" docs sometimes
# have full essay-length days) run into the thousands of characters. Cap
# what goes into the prompt so one long entry can't blow up token usage -
# the model only needs enough of it to judge whether it's interesting.
SNIPPET_CHAR_CAP = 500
VALID_CATEGORIES = [
    "Family & Friends",
    "Travel & Places",
    "Funny & Random",
    "Milestones & Firsts",
    "Work & Career",
    "Nights Out & Social",
]

# The Anthropic() constructor reads ANTHROPIC_API_KEY from the environment
# automatically - set that in Render, never hardcode it here.
_anthropic_client: Anthropic | None = None


def _get_anthropic_client() -> Anthropic:
    global _anthropic_client
    if _anthropic_client is None:
        _anthropic_client = Anthropic()
    return _anthropic_client


def _load_rows() -> list[dict[str, str]]:
    """Flatten life_days.csv and month_highlights.csv into one pool of
    dated text snippets. Keep this dumb and literal - no filtering for
    "interesting", that's the model's job at generation time, not ours
    at load time (the whole point is a fresh random sample each call)."""
    rows: list[dict[str, str]] = []

    life_days_path = DATA_DIR / "life_days.csv"
    if life_days_path.exists():
        with life_days_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                text = (r.get("text") or "").strip()
                if not text:
                    continue
                day = (r.get("day") or "").strip()
                try:
                    month_num = int(r["month_num"])
                except (KeyError, ValueError):
                    continue
                if day:
                    date = f"{r['year']}-{month_num:02d}-{int(day):02d}"
                    kind = "day"
                else:
                    date = f"{r['year']}-{month_num:02d}"
                    kind = "month-recap"
                rows.append({"date": date, "text": text, "kind": kind})
    else:
        log.warning("missing %s", life_days_path)

    mh_path = DATA_DIR / "month_highlights.csv"
    if mh_path.exists():
        with mh_path.open(newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                text = (r.get("summary") or "").strip() or (r.get("top_event") or "").strip()
                if not text:
                    continue
                try:
                    month_num = int(r["month_num"])
                except (KeyError, ValueError):
                    continue
                date = f"{r['year']}-{month_num:02d}"
                rows.append({"date": date, "text": text, "kind": "month-highlight"})
    else:
        log.warning("missing %s", mh_path)

    return rows


_ALL_ROWS = _load_rows()
log.info("loaded %d candidate life-log rows", len(_ALL_ROWS))


def _truncate(text: str, cap: int = SNIPPET_CHAR_CAP) -> str:
    text = " ".join(text.split())  # collapse newlines/whitespace for a one-line snippet
    if len(text) <= cap:
        return text
    return text[:cap].rsplit(" ", 1)[0] + " […]"


def _build_prompt(sample: list[dict[str, str]], category: str | None) -> str:
    snippets = "\n".join(f"- [{r['date']}] {_truncate(r['text'])}" for r in sample)

    steer = ""
    if category:
        steer = (
            f' Lean toward something in the spirit of "{category}" if a good fit '
            "exists in the sample below, but pick whatever is genuinely most "
            "interesting if nothing fits that well."
        )

    return f"""Below is a random sample of {len(sample)} raw entries from Brian's personal day-by-day life log, spanning 2017-2026. Each line is one dated entry, in Brian's own shorthand notes (fragments, names, imperfect grammar - that's normal, it's a personal diary, not polished writing).

Pick exactly ONE entry that reads as a genuinely interesting, funny, or meaningful moment he might not have thought about in a while - a family gathering, a funny story, a trip, a milestone, a callback to a recurring person or place. Skip anything purely routine (a plain workday, errands, logistics) unless it's phrased memorably.{steer}

Respond with ONLY a JSON object, no other text before or after it, in exactly this shape:
{{"date": "<the entry's date exactly as given>", "title": "<a punchy 3-7 word title you write>", "blurb": "<1-2 sentences in second person ('You...'/'Your...'), paraphrasing the raw entry into something readable while keeping every specific name, place and detail it contains - never invent anything the entry doesn't imply>", "category": "<one of: {', '.join(VALID_CATEGORIES)}>"}}

Entries:
{snippets}"""


def _parse_model_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        if raw[:4].lower() == "json":
            raw = raw[4:]
        raw = raw.strip()
    return json.loads(raw)


mcp = MCPServer(
    name="brians-dashboard-ai",
    title="Brian's Dashboard AI",
    instructions=(
        "Tools that read Brian's personal life-log data and generate fresh, "
        "on-demand content with Claude for Brian's Dashboard."
    ),
)


@mcp.tool(
    description=(
        "Scan a fresh random sample of Brian's day-by-day and monthly life-log "
        "entries (2017-2026) and surface ONE genuinely interesting, possibly-"
        "forgotten memory: a funny story, a family gathering, a trip, a "
        "milestone. Optionally steer toward a category. Runs a real Claude "
        "call every time - nothing is pre-written or cached."
    )
)
def get_reminder(category: str | None = None) -> dict[str, Any]:
    if not _ALL_ROWS:
        return {"error": "no life-log data is bundled with this server"}

    sample = random.sample(_ALL_ROWS, k=min(SAMPLE_SIZE, len(_ALL_ROWS)))
    prompt = _build_prompt(sample, category)

    try:
        client = _get_anthropic_client()
        resp = client.messages.create(
            model=MODEL,
            max_tokens=300,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:  # noqa: BLE001 - surface it to the caller, not just the logs
        log.exception("Anthropic API call failed")
        return {
            "error": (
                "the call to Claude's API failed - check ANTHROPIC_API_KEY is set "
                "correctly in Render and that the account has credit"
            ),
            "detail": f"{type(exc).__name__}: {exc}",
        }

    raw_text = "".join(
        block.text for block in resp.content if getattr(block, "type", None) == "text"
    )

    try:
        result = _parse_model_json(raw_text)
    except json.JSONDecodeError:
        log.warning("model output wasn't valid JSON: %r", raw_text)
        return {"error": "the model's response wasn't valid JSON", "raw": raw_text}

    return result


COUNTERPOINT_TEXT_CHAR_CAP = 30000  # generous - even the longest essay (~4k words) fits


def _build_counterpoint_prompt(category: str, title: str, date: str, text: str) -> str:
    noun = "a Writing essay" if category == "writing" else "a Thoughts entry"
    when = f" (written {date})" if date else ""
    return f"""Below is {noun} Brian wrote, titled "{title}"{when}. Read it carefully, then write a genuine counterpoint: a sharp, specific critique, a different perspective, or 2-4 concrete holes in the reasoning or blind spots in what he wrote. Ground it in the SPECIFIC content and claims of this particular piece - never generic, never a pep talk, never sycophantic. Do not summarize the piece back to him; assume he already knows what he wrote. Write as a sharp, well-read friend pushing back in good faith - direct, concise, intellectually honest, willing to disagree. Plain prose only: no bullet points, no markdown headers, no bold. Aim for 150-250 words. End with one pointed, specific question that pushes him to address the strongest counter-argument or blind spot you raised.

Respond with ONLY the counterpoint text itself - no preamble, no "Here's a counterpoint:", no JSON, just the prose.

--- {title} ---
{text}"""


@mcp.tool(
    description=(
        "Read one specific Writing essay or Thoughts entry (its full text is "
        "passed in) and write a fresh, honest counterpoint: a different angle, "
        "a counter-argument, or a few holes poked in the reasoning. Runs a "
        "real Claude call every time - nothing is pre-written or cached."
    )
)
def generate_counterpoint(category: str, title: str, text: str, date: str | None = None) -> dict[str, Any]:
    if category not in ("writing", "thoughts"):
        return {"error": "category must be 'writing' or 'thoughts'"}
    if not text or not text.strip():
        return {"error": "no entry text was provided"}

    clipped = text[:COUNTERPOINT_TEXT_CHAR_CAP]
    prompt = _build_counterpoint_prompt(category, title or "Untitled", date or "", clipped)

    try:
        client = _get_anthropic_client()
        resp = client.messages.create(
            model=MODEL,
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:  # noqa: BLE001 - surface it to the caller, not just the logs
        log.exception("Anthropic API call failed")
        return {
            "error": (
                "the call to Claude's API failed - check ANTHROPIC_API_KEY is set "
                "correctly in Render and that the account has credit"
            ),
            "detail": f"{type(exc).__name__}: {exc}",
        }

    counterpoint = "".join(
        block.text for block in resp.content if getattr(block, "type", None) == "text"
    ).strip()

    if not counterpoint:
        return {"error": "the model returned an empty response"}

    return {"counterpoint": counterpoint, "title": title, "category": category}


ANNOTATE_MAX_TOKENS = 1200


def _build_annotate_prompt(category: str, title: str, date: str, text: str) -> str:
    noun = "a Writing essay" if category == "writing" else "a Thoughts entry"
    when = f" (written {date})" if date else ""
    return f"""Below is {noun} Brian wrote, titled "{title}"{when}. Read it carefully, then annotate it: pick 4-8 specific passages worth pushing back on, questioning, or noting something about - an assumption, a leap in logic, a claim worth testing, a place where he undersells something or contradicts himself elsewhere in the piece. Vary it - not every note needs to be a critique; a sharp observation or a question is fine too, but avoid generic praise or vague encouragement.

For each passage, quote a short span EXACTLY as it appears in the text below - copied character-for-character, no paraphrasing, no ellipses, no fixing typos - a few words up to one sentence. Then write one direct, specific comment about it (1-2 sentences).

Respond with ONLY a JSON object, no other text before or after it, in exactly this shape:
{{"annotations": [{{"quote": "<verbatim span copied exactly from the text>", "comment": "<your note>"}}, ...]}}

--- {title} ---
{text}"""


@mcp.tool(
    description=(
        "Read one specific Writing essay or Thoughts entry (its full text is "
        "passed in) and annotate it: pick several specific passages, quoted "
        "verbatim, and attach a short, sharp margin-note style comment to "
        "each (a pushback, a question, a noticed assumption). Returns the "
        "quotes and comments for the dashboard to render inline over the "
        "original text. Runs a real Claude call every time - nothing is "
        "pre-written or cached."
    )
)
def annotate_entry(category: str, title: str, text: str, date: str | None = None) -> dict[str, Any]:
    if category not in ("writing", "thoughts"):
        return {"error": "category must be 'writing' or 'thoughts'"}
    if not text or not text.strip():
        return {"error": "no entry text was provided"}

    clipped = text[:COUNTERPOINT_TEXT_CHAR_CAP]
    prompt = _build_annotate_prompt(category, title or "Untitled", date or "", clipped)

    try:
        client = _get_anthropic_client()
        resp = client.messages.create(
            model=MODEL,
            max_tokens=ANNOTATE_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:  # noqa: BLE001 - surface it to the caller, not just the logs
        log.exception("Anthropic API call failed")
        return {
            "error": (
                "the call to Claude's API failed - check ANTHROPIC_API_KEY is set "
                "correctly in Render and that the account has credit"
            ),
            "detail": f"{type(exc).__name__}: {exc}",
        }

    raw_text = "".join(
        block.text for block in resp.content if getattr(block, "type", None) == "text"
    )

    try:
        parsed = _parse_model_json(raw_text)
    except json.JSONDecodeError:
        log.warning("model output wasn't valid JSON: %r", raw_text)
        return {"error": "the model's response wasn't valid JSON", "raw": raw_text}

    raw_annotations = parsed.get("annotations") if isinstance(parsed, dict) else None
    if not isinstance(raw_annotations, list):
        return {"error": "the model's response wasn't shaped as expected"}

    # Only keep annotations whose quote is an exact, verbatim substring of
    # the real text -- that's what lets the dashboard anchor a highlight to
    # it. Anything the model paraphrased or mangled gets dropped rather than
    # shown as a comment floating nowhere.
    clean: list[dict[str, str]] = []
    for item in raw_annotations:
        if not isinstance(item, dict):
            continue
        quote = str(item.get("quote") or "").strip()
        comment = str(item.get("comment") or "").strip()
        if quote and comment and quote in clipped:
            clean.append({"quote": quote, "comment": comment})

    if not clean:
        return {"error": "couldn't anchor any annotations to the text"}

    return {"annotations": clean, "title": title, "category": category}


WWM_ENTRY_CHAR_CAP = 1500  # per-entry cap when sampling across many Thoughts/Writing entries
WWM_MAX_TOKENS = 500


def _build_wwm_prompt(entries: list[dict[str, str]]) -> str:
    blocks = []
    for e in entries:
        src = "Writing" if e["source"] == "writing" else "Thoughts"
        when = f" ({e['date']})" if e["date"] else ""
        blocks.append(f'[{src}] "{e["title"]}"{when}\n{e["text"]}')
    joined = "\n\n---\n\n".join(blocks)

    return f"""Below is a random sample of {len(entries)} entries from Brian's personal Thoughts and Writing archive. Each is labeled with its source (Writing or Thoughts), title, and date.

Pick exactly ONE entry that reflects a time Brian was genuinely grappling with something - a personal struggle, an external frustration, self-doubt, a hard decision, grief, anxiety, conflict. Then write a 150-220 word answer to the literal question "What's wrong with me?", in the voice of a warm, witty, lightly irreverent close friend who also happens to have real therapist-level insight: validating but never coddling, a little playful, concise. No clinical jargon or therapy-speak cliches ("it sounds like..."), no disclaimers, no bullet points. Address Brian directly as "you." Ground the answer specifically in the chosen entry's content (you may quote at most a short phrase) so it's clearly about something real he wrote, not generic advice.

Respond with ONLY a JSON object, no other text before or after it, in exactly this shape:
{{"title": "<the chosen entry's title>", "date": "<its date, or empty string if none>", "source": "<'writing' or 'thoughts'>", "answer": "<your answer text>"}}

Entries:
{joined}"""


@mcp.tool(
    description=(
        "Given a random sample of Brian's Thoughts and Writing entries (each "
        "with source, title, date, text - the dashboard passes these in), pick "
        "ONE that reflects a time Brian was grappling with something personal "
        "or external, and write a short, warm, lightly funny answer to the "
        "question 'What's wrong with me?' in a thoughtful-friend/lighthearted-"
        "therapist voice, grounded in that entry's specific content. Runs a "
        "real Claude call every time - nothing is pre-written or cached."
    )
)
def whats_wrong_with_me(entries: list[dict[str, Any]]) -> dict[str, Any]:
    clean_entries: list[dict[str, str]] = []
    for e in entries or []:
        if not isinstance(e, dict):
            continue
        text = str(e.get("text") or "").strip()
        if not text:
            continue
        clean_entries.append(
            {
                "source": "writing" if e.get("source") == "writing" else "thoughts",
                "title": str(e.get("title") or "Untitled"),
                "date": str(e.get("date") or ""),
                "text": text[:WWM_ENTRY_CHAR_CAP],
            }
        )
    if not clean_entries:
        return {"error": "no entries were provided"}

    prompt = _build_wwm_prompt(clean_entries)

    try:
        client = _get_anthropic_client()
        resp = client.messages.create(
            model=MODEL,
            max_tokens=WWM_MAX_TOKENS,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:  # noqa: BLE001 - surface it to the caller, not just the logs
        log.exception("Anthropic API call failed")
        return {
            "error": (
                "the call to Claude's API failed - check ANTHROPIC_API_KEY is set "
                "correctly in Render and that the account has credit"
            ),
            "detail": f"{type(exc).__name__}: {exc}",
        }

    raw_text = "".join(
        block.text for block in resp.content if getattr(block, "type", None) == "text"
    )

    try:
        result = _parse_model_json(raw_text)
    except json.JSONDecodeError:
        log.warning("model output wasn't valid JSON: %r", raw_text)
        return {"error": "the model's response wasn't valid JSON", "raw": raw_text}

    if not isinstance(result, dict) or not str(result.get("answer") or "").strip():
        return {"error": "the model's response wasn't shaped as expected"}

    return {
        "title": result.get("title", ""),
        "date": result.get("date", ""),
        "source": result.get("source", ""),
        "answer": result.get("answer", ""),
    }


UNPACK_TEXT_CHAR_CAP = 20000
UNPACK_VOICE_SAMPLE_CHAR_CAP = 8000
UNPACK_MAX_TOKENS = 700
UNPACK_MAX_CONVERSATION_TURNS = 40  # guard against an ever-growing prompt in a very long session


def _build_unpack_system_prompt(source_type: str, title: str, date: str, url: str, voice_sample: str) -> str:
    noun = {"thought": "a Thoughts entry", "writing": "a Writing essay", "article": "a news article"}.get(
        source_type, "a piece of writing"
    )
    when = f", written {date}" if date else ""
    source_line = f" (originally from {url})" if url else ""
    voice_block = (
        "\n\nHere is a sample of Brian's own writing, to calibrate how he actually thinks and talks - "
        "vocabulary, rhythm, the kinds of things he tends to notice, question, or push back on. Use it "
        "to calibrate voice only, never to invent facts about his life beyond what's given here:\n"
        f"{voice_sample}\n"
        if voice_sample
        else ""
    )

    return (
        f'You are having a running conversation with Brian about {noun} titled "{title}"{when}{source_line}.\n\n'
        'Your voice in this conversation is "future-Brian talking to present-Brian" - not a neutral '
        "assistant, but a thoughtful, well-read version of Brian himself, reflecting the piece back at "
        "him in his own idiom, without literally impersonating him word-for-word."
        f"{voice_block}\n"
        "On your FIRST reply: give a short, neutral summary of what the piece actually says, then 2-4 "
        "distinct additional angles - different viewpoints, sharp critiques, counterarguments, or ways "
        "to go deeper or add missing context. Be substantive and specific to this particular piece, "
        "never generic or a listicle. End by inviting Brian to push back or ask something.\n\n"
        "On every LATER reply: continue this same open conversation naturally, responding directly to "
        "what Brian just said, staying grounded in the original piece and everything said so far.\n\n"
        "Plain prose only - no markdown headers, no bullet points, no bold text."
    )


def _build_unpack_messages(
    text: str, conversation: list[dict[str, Any]], user_message: str | None
) -> list[dict[str, str]]:
    messages: list[dict[str, str]] = [{"role": "user", "content": f"Here's the piece to unpack:\n\n{text}"}]
    for turn in conversation[-UNPACK_MAX_CONVERSATION_TURNS:]:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content})
    if user_message and user_message.strip():
        if messages[-1]["role"] == "user":
            # Shouldn't normally happen (the dashboard only sends user_message once
            # the conversation already ends on an assistant turn), but the API
            # rejects two consecutive user turns - fold it into the last one
            # rather than error out.
            messages[-1]["content"] += f"\n\n{user_message.strip()}"
        else:
            messages.append({"role": "user", "content": user_message.strip()})
    return messages


@mcp.tool(
    description=(
        "Unpack one Thought, Writing essay, or pasted news article: summarize "
        "it, then offer several different viewpoints, critiques, or ways to go "
        "deeper - written in a 'future-Brian talking to present-Brian' voice, "
        "calibrated from a sample of his own writing - and continue as an open "
        "back-and-forth conversation across later calls (pass the growing "
        "`conversation` array back each time; this server itself is stateless). "
        "Runs a real Claude call every time - nothing is pre-written or cached."
    )
)
def unpack(
    source_type: str,
    title: str,
    text: str,
    date: str | None = None,
    url: str | None = None,
    voice_sample: str | None = None,
    conversation: list[dict[str, Any]] | None = None,
    user_message: str | None = None,
) -> dict[str, Any]:
    if source_type not in ("thought", "writing", "article"):
        return {"error": "source_type must be 'thought', 'writing', or 'article'"}
    if not text or not text.strip():
        return {"error": "no text was provided to unpack"}

    clipped_text = text[:UNPACK_TEXT_CHAR_CAP]
    clipped_voice = (voice_sample or "")[:UNPACK_VOICE_SAMPLE_CHAR_CAP]
    system_prompt = _build_unpack_system_prompt(
        source_type, title or "Untitled", date or "", url or "", clipped_voice
    )
    messages = _build_unpack_messages(clipped_text, conversation or [], user_message)

    try:
        client = _get_anthropic_client()
        resp = client.messages.create(
            model=MODEL,
            max_tokens=UNPACK_MAX_TOKENS,
            system=system_prompt,
            messages=messages,
        )
    except Exception as exc:  # noqa: BLE001 - surface it to the caller, not just the logs
        log.exception("Anthropic API call failed")
        return {
            "error": (
                "the call to Claude's API failed - check ANTHROPIC_API_KEY is set "
                "correctly in Render and that the account has credit"
            ),
            "detail": f"{type(exc).__name__}: {exc}",
        }

    reply = "".join(
        block.text for block in resp.content if getattr(block, "type", None) == "text"
    ).strip()

    if not reply:
        return {"error": "the model returned an empty response"}

    return {"reply": reply}


class BearerAuthMiddleware(BaseHTTPMiddleware):
    """Simple shared-secret gate. Not OAuth, not fancy - just enough that
    this isn't a wide-open public endpoint burning Brian's API credits."""

    async def dispatch(self, request: Request, call_next):
        if AUTH_TOKEN:
            header = request.headers.get("authorization", "")
            if header != f"Bearer {AUTH_TOKEN}":
                return PlainTextResponse("Unauthorized", status_code=401)
        return await call_next(request)


async def _debug_tools(request: Request) -> JSONResponse:
    """Temporary self-check (same Bearer auth as everything else): lists
    exactly what THIS running process thinks its own tools are, read
    straight from the mcp registry in memory. Lets us tell apart "the
    server itself never registered this tool" from "claude.ai's connector
    layer just hasn't refreshed yet" - remove once that's settled."""
    tools = await mcp.list_tools()
    return JSONResponse({"tools": sorted(t.name for t in tools)})


def build_app() -> Starlette:
    app = mcp.streamable_http_app(host="0.0.0.0")
    app.router.routes.insert(0, Route("/debug/tools", _debug_tools, methods=["GET"]))
    app.add_middleware(BearerAuthMiddleware)
    return app


app = build_app()

if __name__ == "__main__":
    import uvicorn

    if not AUTH_TOKEN:
        log.warning(
            "MCP_AUTH_TOKEN is not set - this server will accept unauthenticated "
            "requests from anyone who finds the URL. Set it before deploying."
        )

    port = int(os.environ.get("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)
