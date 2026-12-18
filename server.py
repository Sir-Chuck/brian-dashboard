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
  - whats_wrong_with_me: either given a random sample of Brian's Thoughts
    and Writing entries (and picks ONE that reflects a personal or
    external struggle), or given one specific entry the dashboard already
    picked (focus_entry) - either way, writes a short neutral summary of
    the chosen entry first, then a short answer to "What's wrong with me?"
    in a lighthearted-therapist/thoughtful-friend voice.
  - unpack: summarizes one Thought, Writing essay, or pasted article -
    grounded in short verbatim quotes from the actual text - then offers a
    few different viewpoints/critiques/ways to go deeper, written in a
    "future-Brian talking to present-Brian" voice calibrated from a sample
    of his own writing - then continues as an open, multi-turn conversation
    across later calls (the dashboard passes the growing conversation back
    in each time; this server stays stateless).
  - compile_unpack_post: given the original piece and the full Unpack
    conversation that followed, synthesizes the whole thread into a single
    standalone post written in Brian's own first-person voice - not a
    transcript, a new write-up - for the dashboard to save as a new Writing
    entry.
  - recommend_media: given Brian's full consumption history (the dashboard
    passes it in - every book/movie/TV series/podcast/album he's logged
    finishing, with type, year, and his own rating), recommends new books,
    movies and TV grounded in real patterns in his own ratings, with
    optional filters (media type, genre, minimum rating, fiction vs
    nonfiction, release year range).

Add more tools here over time (e.g. a live Thoughts Q&A tool) the same
way: write a function, decorate it with @mcp.tool(...), redeploy.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import random
import re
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
WWM_FOCUS_CHAR_CAP = 12000  # a single hand-picked entry (focus_entry) can afford a much bigger cap
WWM_MAX_TOKENS = 600


def _build_wwm_prompt(entries: list[dict[str, str]], forced: bool) -> str:
    blocks = []
    for e in entries:
        src = "Writing" if e["source"] == "writing" else "Thoughts"
        when = f" ({e['date']})" if e["date"] else ""
        blocks.append(f'[{src}] "{e["title"]}"{when}\n{e["text"]}')
    joined = "\n\n---\n\n".join(blocks)

    if forced:
        intro = (
            "Below is ONE entry from Brian's personal Thoughts/Writing archive, labeled with its "
            "source, title, and date. Brian picked this one specifically for you to respond to - "
            "don't pick a different one, just read it carefully."
        )
    else:
        intro = (
            f"Below is a random sample of {len(entries)} entries from Brian's personal Thoughts and "
            "Writing archive. Each is labeled with its source (Writing or Thoughts), title, and date.\n\n"
            "Pick exactly ONE entry that reflects a time Brian was genuinely grappling with something - "
            "a personal struggle, an external frustration, self-doubt, a hard decision, grief, anxiety, "
            "conflict."
        )

    return f"""{intro}

First, write a short, neutral 1-2 sentence summary of that entry's actual content - what it's about, in plain terms. This is shown to Brian before your answer, as a reminder of what he's looking at, so make it useful on its own rather than vague.

Then write a 150-220 word answer to the literal question "What's wrong with me?", in the voice of a warm, witty, lightly irreverent close friend who also happens to have real therapist-level insight: validating but never coddling, a little playful, concise. No clinical jargon or therapy-speak cliches ("it sounds like..."), no disclaimers, no bullet points. Address Brian directly as "you." Ground the answer specifically in the chosen entry's content (you may quote at most a short phrase) so it's clearly about something real he wrote, not generic advice.

Respond with ONLY a JSON object, no other text before or after it, in exactly this shape:
{{"title": "<the chosen entry's title>", "date": "<its date, or empty string if none>", "source": "<'writing' or 'thoughts'>", "summary": "<your 1-2 sentence summary>", "answer": "<your answer text>"}}

Entries:
{joined}"""


@mcp.tool(
    description=(
        "Either given a random sample of Brian's Thoughts and Writing entries "
        "(each with source, title, date, text - the dashboard passes these in "
        "as `entries`), in which case it picks ONE that reflects a time Brian "
        "was grappling with something personal or external; or given one "
        "specific entry the dashboard already picked (`focus_entry`, same "
        "shape, singular), in which case it responds to exactly that one. "
        "Either way, first writes a short neutral summary of the chosen "
        "entry, then a short, warm, lightly funny answer to the question "
        "'What's wrong with me?' in a thoughtful-friend/lighthearted-"
        "therapist voice, grounded in that entry's specific content. Runs a "
        "real Claude call every time - nothing is pre-written or cached."
    )
)
def whats_wrong_with_me(
    entries: list[dict[str, Any]] | None = None, focus_entry: dict[str, Any] | None = None
) -> dict[str, Any]:
    forced = False
    clean_entries: list[dict[str, str]] = []

    if isinstance(focus_entry, dict) and str(focus_entry.get("text") or "").strip():
        forced = True
        clean_entries = [
            {
                "source": "writing" if focus_entry.get("source") == "writing" else "thoughts",
                "title": str(focus_entry.get("title") or "Untitled"),
                "date": str(focus_entry.get("date") or ""),
                "text": str(focus_entry.get("text"))[:WWM_FOCUS_CHAR_CAP],
            }
        ]
    else:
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

    prompt = _build_wwm_prompt(clean_entries, forced)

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
        "summary": result.get("summary", ""),
        "answer": result.get("answer", ""),
    }


UNPACK_TEXT_CHAR_CAP = 20000
UNPACK_VOICE_SAMPLE_CHAR_CAP = 8000
UNPACK_MAX_TOKENS = 1000  # bumped from 700: the verbatim-quote requirement makes replies longer,
# and 700 was clipping them mid-sentence before they finished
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
        "Ground what you say in the actual text, not generalizations about it: whenever you describe "
        "what the piece says or argues, back it up with at least one short verbatim quote - copied "
        "exactly, word for word, in quotation marks - rather than paraphrasing alone. This applies on "
        "every reply, not just the first.\n\n"
        "On your FIRST reply: give a short, neutral summary of what the piece actually says - anchored "
        "in a direct quote or two - then 2-4 distinct additional angles - different viewpoints, sharp "
        "critiques, counterarguments, or ways to go deeper or add missing context - each grounded in at "
        "least one direct quote from the text where it's discussing something specific enough to quote. "
        "Be substantive and specific to this particular piece, never generic or a listicle. End by "
        "inviting Brian to push back or ask something.\n\n"
        "On every LATER reply: continue this same open conversation naturally, responding directly to "
        "what Brian just said, staying grounded in the original piece (quoting it again where relevant) "
        "and everything said so far.\n\n"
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


COMPILE_MAX_TOKENS = 1100


def _build_compile_prompt(
    source_type: str, title: str, date: str, url: str, voice_sample: str, text: str, conversation: list[dict[str, Any]]
) -> str:
    noun = {"thought": "a Thoughts entry", "writing": "a Writing essay", "article": "a news article"}.get(
        source_type, "a piece of writing"
    )
    when = f", written {date}" if date else ""
    source_line = f" (originally from {url})" if url else ""
    voice_block = (
        "\n\nHere is a sample of Brian's own writing, to calibrate how he actually thinks and talks:\n"
        f"{voice_sample}\n"
        if voice_sample
        else ""
    )

    convo_lines = []
    for turn in conversation or []:
        if not isinstance(turn, dict):
            continue
        role = turn.get("role")
        content = str(turn.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            speaker = "Brian" if role == "user" else "Future-Brian"
            convo_lines.append(f"{speaker}: {content}")
    convo_text = "\n\n".join(convo_lines)

    return (
        f'Below is {noun} titled "{title}"{when}{source_line}, followed by a conversation Brian had '
        'about it with "future-Brian" (a reflective version of himself unpacking the piece).'
        f"{voice_block}\n\n"
        f"--- The original piece ---\n{text}\n\n--- The conversation that followed ---\n{convo_text}\n\n"
        "Now synthesize all of it - the original piece and everything said in the conversation - into "
        "ONE standalone post, written entirely in Brian's own first-person voice, as if Brian himself "
        "sat down afterward and wrote up what he'd worked out. This is NOT a transcript and never "
        "addresses "
        '"you" the way the conversation did - it\'s a new piece of writing in its own right, the kind '
        "of thing that belongs alongside his other essays. Pull in the real substance that came up - "
        "the angles, the pushback, anything Brian himself added or pushed back on in his own replies - "
        "and resolve it into something coherent, not just a list of points. Plain prose, no markdown "
        "headers, no bullet points, no bold text. Aim for 300-600 words depending on how much ground the "
        "conversation actually covered.\n\n"
        "Also write a short, punchy title for this new post (3-8 words, not the same as the original "
        "piece's title, written the way Brian would title an essay).\n\n"
        "Respond with ONLY a JSON object, no other text before or after it, in exactly this shape:\n"
        '{"title": "<your title for the new post>", "body": "<the full post text>"}'
    )


@mcp.tool(
    description=(
        "Given the original piece and the full Unpack conversation that "
        "followed (the dashboard passes both in, same shapes as `unpack`'s "
        "own inputs, plus the full `conversation` array), synthesizes the "
        "whole thread into a single standalone post written in Brian's own "
        "first-person voice - not a transcript, a new write-up - with its "
        "own title, for the dashboard to save as a new Writing entry. Runs a "
        "real Claude call every time - nothing is pre-written or cached."
    )
)
def compile_unpack_post(
    source_type: str,
    title: str,
    text: str,
    conversation: list[dict[str, Any]],
    date: str | None = None,
    url: str | None = None,
    voice_sample: str | None = None,
) -> dict[str, Any]:
    if source_type not in ("thought", "writing", "article"):
        return {"error": "source_type must be 'thought', 'writing', or 'article'"}
    if not text or not text.strip():
        return {"error": "no text was provided to compile"}
    if not conversation:
        return {"error": "no conversation was provided to compile"}

    clipped_text = text[:UNPACK_TEXT_CHAR_CAP]
    clipped_voice = (voice_sample or "")[:UNPACK_VOICE_SAMPLE_CHAR_CAP]
    prompt = _build_compile_prompt(
        source_type, title or "Untitled", date or "", url or "", clipped_voice, clipped_text, conversation
    )

    try:
        client = _get_anthropic_client()
        resp = client.messages.create(
            model=MODEL,
            max_tokens=COMPILE_MAX_TOKENS,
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

    body = str(result.get("body") or "").strip() if isinstance(result, dict) else ""
    post_title = str(result.get("title") or "").strip() if isinstance(result, dict) else ""
    if not body or not post_title:
        return {"error": "the model's response wasn't shaped as expected"}

    return {"title": post_title, "body": body}


RECOMMEND_MAX_TOKENS = 1700  # bumped from 1400 to cover the extra candidates asked for below
RECOMMEND_HISTORY_ROW_CAP = 3000  # generous headroom over Brian's current ~1260-row history
RECOMMEND_ASK_COUNT = 9  # ask for more than we need (6) - the server-side filter below drops some
RECOMMEND_RETURN_COUNT = 6


def _normalize_title(title: str) -> str:
    """Loose title normalization for matching a recommendation against Brian's
    own history - lowercase, drop parentheticals (years, disambiguators),
    strip punctuation, collapse whitespace, drop a leading article. Good
    enough to catch "Palm Springs" == "Palm Springs (2020)" without being so
    aggressive it mismatches unrelated titles."""
    t = title.lower()
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"[^a-z0-9 ]", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    for article in ("the ", "a ", "an "):
        if t.startswith(article):
            t = t[len(article):]
            break
    return t


def _history_title_variants(title: str) -> set[str]:
    """Brian logs books as "Author - Title" - index both the full string and
    just the part after the last " - " so a recommendation that names only
    the title half (the normal way to refer to a book) still matches."""
    variants = {_normalize_title(title)}
    if " - " in title:
        variants.add(_normalize_title(title.rsplit(" - ", 1)[1]))
    return {v for v in variants if v}


def _already_in_history(rec_title: str, history_variants: set[str]) -> bool:
    norm = _normalize_title(rec_title)
    if not norm:
        return False
    if norm in history_variants:
        return True
    # Catch a recommendation that's a close paraphrase or subset of a logged
    # title (e.g. the model drops a subtitle) - only for reasonably long,
    # specific strings so this doesn't false-positive on short common words.
    return any(len(v) >= 6 and (v in norm or norm in v) for v in history_variants)


def _build_recommend_prompt(
    entries: list[dict[str, Any]],
    media_type: str | None,
    genre: str | None,
    min_rating: float | None,
    fiction: str | None,
    year_from: int | None,
    year_to: int | None,
) -> str:
    lines = []
    for e in entries:
        bits = [e["title"], e["type"]] if e["type"] else [e["title"]]
        if e.get("year"):
            bits.append(str(e["year"]))
        if e.get("rating") not in (None, ""):
            bits.append(f"rated {e['rating']}/10")
        lines.append("- " + " \u2014 ".join(bits))
    history_block = "\n".join(lines)

    asks = []
    if media_type:
        asks.append(f"only recommend {media_type}")
    if fiction:
        asks.append(f"for any books, stick to {fiction}")
    if genre:
        asks.append(f'lean toward this genre or vibe: "{genre}"')
    if min_rating is not None:
        asks.append(
            f"only suggest things you're genuinely confident he'd personally rate at least "
            f"{min_rating}/10, going by how he's rated similar things below"
        )
    if year_from or year_to:
        lo = year_from if year_from else "the earliest"
        hi = year_to if year_to else "the present"
        asks.append(f"only recommend things originally published or released between {lo} and {hi}")
    constraint_block = (
        "\n\nApply these constraints, on top of everything above: " + "; ".join(asks) + "."
        if asks
        else ""
    )

    return f"""Below is Brian's complete personal consumption history: every book, movie, TV series, podcast, special and album he has logged finishing, with its type, the year he finished it, and the rating he personally gave it out of 10.

{history_block}

Study this list closely for real patterns in his taste: which types, eras, tones, and subjects he rates highest; what he returns to often; what's conspicuously rare in the list even though it's popular elsewhere (a gap worth filling) versus what he's clearly already saturated on. Then recommend exactly {RECOMMEND_ASK_COUNT} specific titles he has NOT already logged above (check VERY carefully against every single line of the list - don't recommend something that's already there, even under a slightly different title, a subtitle left off, or a different season/format) that you're genuinely confident fit his taste, split across books, movies, and TV series unless a constraint below says otherwise.{constraint_block}

For each one, give: the exact title (plus author/director/creator where that's natural to include), its type (Book, Movie, or Series), and 1-2 sentences on why it specifically fits him - grounded in an actual pattern you found in his history above, never a generic blurb that could apply to anyone.

Respond with ONLY a JSON object, no other text before or after it, in exactly this shape:
{{"recommendations": [{{"title": "<title>", "type": "Book|Movie|Series", "why": "<1-2 sentences>"}}, ...]}}"""


@mcp.tool(
    description=(
        "Given Brian's full consumption history (the dashboard passes it in as "
        "`entries` - every book, movie, TV series, podcast and album he's logged "
        "finishing, each with its type, year, and his own rating out of 10), "
        "recommends 6 new titles - split across books, movies, and TV unless "
        "narrowed by the optional filters - grounded in real patterns found in "
        "his actual rating history, never anything already in the list. Optional "
        "filters: media_type (e.g. 'books', 'movies', 'TV shows'), genre (free "
        "text), min_rating (only suggest things he'd likely rate at least this "
        "high), fiction ('fiction' or 'nonfiction', books only), year_from / "
        "year_to (original release year range). Runs a real Claude call every "
        "time - nothing is pre-written or cached."
    )
)
def recommend_media(
    entries: list[dict[str, Any]],
    media_type: str | None = None,
    genre: str | None = None,
    min_rating: float | None = None,
    fiction: str | None = None,
    year_from: int | None = None,
    year_to: int | None = None,
) -> dict[str, Any]:
    if not entries:
        return {"error": "no consumption history was provided"}

    clean: list[dict[str, Any]] = []
    for e in entries[:RECOMMEND_HISTORY_ROW_CAP]:
        if not isinstance(e, dict):
            continue
        title = str(e.get("title") or "").strip()
        if not title:
            continue
        clean.append(
            {
                "title": title,
                "type": str(e.get("type") or "").strip(),
                "year": str(e.get("year") or "").strip(),
                "rating": e.get("rating"),
            }
        )
    if not clean:
        return {"error": "no usable entries were provided"}

    prompt = _build_recommend_prompt(clean, media_type, genre, min_rating, fiction, year_from, year_to)

    try:
        client = _get_anthropic_client()
        resp = client.messages.create(
            model=MODEL,
            max_tokens=RECOMMEND_MAX_TOKENS,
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

    raw_recs = result.get("recommendations") if isinstance(result, dict) else None
    if not isinstance(raw_recs, list) or not raw_recs:
        return {"error": "the model's response wasn't shaped as expected"}

    clean_recs: list[dict[str, str]] = []
    for item in raw_recs:
        if not isinstance(item, dict):
            continue
        t = str(item.get("title") or "").strip()
        ty = str(item.get("type") or "").strip()
        why = str(item.get("why") or "").strip()
        if t and why:
            clean_recs.append({"title": t, "type": ty, "why": why})

    if not clean_recs:
        return {"error": "couldn't parse any recommendations from the model's response"}

    # The prompt tells the model not to recommend anything Brian's already
    # logged, but asking nicely isn't a guarantee - cross-referencing a
    # ~1000+ row list by eye is exactly the kind of thing a model can get
    # wrong. Double-check every recommendation against the real history here
    # in code, and drop any that match (that's what RECOMMEND_ASK_COUNT's
    # buffer over RECOMMEND_RETURN_COUNT is for).
    history_variants: set[str] = set()
    for e in clean:
        history_variants |= _history_title_variants(e["title"])

    filtered_recs = [r for r in clean_recs if not _already_in_history(r["title"], history_variants)]
    dropped = len(clean_recs) - len(filtered_recs)
    if dropped:
        log.info("recommend_media: dropped %d recommendation(s) already in Brian's history", dropped)

    if not filtered_recs:
        return {"error": "every recommendation the model returned was something you've already logged - try again"}

    return {"recommendations": filtered_recs[:RECOMMEND_RETURN_COUNT]}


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
