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
