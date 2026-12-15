from __future__ import annotations

import argparse
import base64
import logging
import operator
import os
import re
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal, Optional, TypedDict, TypeVar

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send
from pydantic import BaseModel, Field, SecretStr

# ============================================================
# Blog Writer (Router -> (Research?) -> Orchestrator -> Workers -> ReducerWithImages)
#   merge_content -> decide_images -> generate_and_place_images
# ============================================================

logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "outputs"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"
FALLBACK_GROQ_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
_NON_CHAT_MODEL_TOKENS = ("whisper", "orpheus", "prompt-guard", "safeguard", "tts")

# Load .env safely if present (never executes graph or fails if missing)
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


def validate_api_keys(
    *,
    require_groq: bool = True,
    groq_api_key: Optional[str] = None,
    tavily_api_key: Optional[str] = None,
    google_api_key: Optional[str] = None,
) -> dict[str, Optional[str]]:
    """Load environment variables from .env and validate required API keys."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)
    resolved_groq = groq_api_key or os.getenv("GROQ_API_KEY")
    if require_groq and not resolved_groq:
        raise ValueError(
            "Missing required environment variable: GROQ_API_KEY. "
            "Please set it in your .env file, Streamlit secrets, or sidebar."
        )
    return {
        "GROQ_API_KEY": resolved_groq,
        "TAVILY_API_KEY": tavily_api_key or os.getenv("TAVILY_API_KEY"),
        "GOOGLE_API_KEY": google_api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"),
    }


T = TypeVar("T", bound=BaseModel)


def list_available_groq_models(api_key: Optional[str] = None) -> list[str]:
    """Return available Groq chat models for the configured API key."""
    resolved_key = api_key or os.getenv("GROQ_API_KEY")
    if not resolved_key:
        return list(FALLBACK_GROQ_MODELS)
    try:
        from groq import Groq

        client = Groq(api_key=resolved_key)
        models = [
            m.id
            for m in client.models.list().data
            if getattr(m, "id", None)
            and not any(tok in m.id.lower() for tok in _NON_CHAT_MODEL_TOKENS)
        ]
        if not models:
            return list(FALLBACK_GROQ_MODELS)
        # Keep preferred models first when available
        preferred = [m for m in FALLBACK_GROQ_MODELS if m in models]
        others = sorted(m for m in models if m not in preferred)
        return preferred + others
    except Exception as exc:
        logger.warning("Unable to fetch Groq model list; using defaults: %s", exc)
        return list(FALLBACK_GROQ_MODELS)


def get_llm(model: str = DEFAULT_LLM_MODEL, api_key: Optional[str] = None) -> ChatGroq:
    """Create a ChatGroq client after validating GROQ_API_KEY."""
    keys = validate_api_keys(require_groq=True, groq_api_key=api_key)
    groq_key = keys["GROQ_API_KEY"]
    if not groq_key:
        raise ValueError("Missing required environment variable: GROQ_API_KEY.")
    return ChatGroq(model=model, api_key=SecretStr(groq_key), max_retries=4)


def _extract_retry_delay_seconds(exc: Exception, attempt: int) -> float:
    """Parse Groq's retry-after hint from a 429 error or compute exponential backoff."""
    msg = str(exc)
    ms_match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*ms", msg, re.IGNORECASE)
    if ms_match:
        return min(max(float(ms_match.group(1)) / 1000.0 + 0.5, 1.0), 30.0)
    s_match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)\s*s", msg, re.IGNORECASE)
    if s_match:
        return min(max(float(s_match.group(1)) + 0.5, 1.0), 35.0)
    return min(2.0 ** (attempt + 1), 20.0)


def _call_with_rate_limit_retry(fn: Any, max_attempts: int = 5) -> Any:
    """Retry LLM calls when Groq returns a 429 TPM/RPM rate-limit error."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            msg = str(exc).lower()
            is_rate_limit = "429" in msg or "rate_limit" in msg or "rate limit" in msg
            if not is_rate_limit or attempt == max_attempts - 1:
                raise
            delay = _extract_retry_delay_seconds(exc, attempt)
            logger.warning("Groq rate limit hit (attempt %d/%d); sleeping %.2fs", attempt + 1, max_attempts, delay)
            time.sleep(delay)


def _invoke_structured(
    schema: type[T],
    messages: list[Any],
    *,
    model: str = DEFAULT_LLM_MODEL,
    api_key: Optional[str] = None,
) -> T:
    """Invoke ChatGroq with structured output, retry, and narrowed schema type."""
    runnable = get_llm(model=model, api_key=api_key).with_structured_output(schema).with_retry(stop_after_attempt=2)
    result = _call_with_rate_limit_retry(lambda: runnable.invoke(messages))
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)


def _coerce_text_content(content: Any) -> str:
    """Convert an LLM message content payload into a stripped string."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "\n".join(parts).strip()
    return str(content).strip()


def sanitize_filename(title: str) -> str:
    """Sanitize a title into a safe snake_case filename stem without invalid chars."""
    cleaned = re.sub(r"[^\w\s-]", "", title.lower())
    snake = re.sub(r"[-\s_]+", "_", cleaned).strip("_")
    return snake or "blog"


def _sanitize_image_filename(raw_name: str, fallback_index: int) -> str:
    """Sanitize an image filename, stripping any directory components or invalid chars."""
    p = Path(raw_name or f"image_{fallback_index}.png")
    suffix = p.suffix.lower()
    if suffix not in {".png", ".jpg", ".jpeg", ".webp"}:
        suffix = ".png"
    stem = sanitize_filename(p.stem) if p.stem else f"image_{fallback_index}"
    return f"{stem}{suffix}"


# -----------------------------
# 1) Schemas
# -----------------------------
class Task(BaseModel):
    id: int
    title: str
    goal: str = Field(..., description="One sentence describing what the reader should do/understand.")
    bullets: list[str] = Field(..., min_length=3, max_length=6)
    target_words: int = Field(..., description="Target words (120–550).")

    tags: list[str] = Field(default_factory=list)
    requires_research: bool = False
    requires_citations: bool = False
    requires_code: bool = False


class Plan(BaseModel):
    blog_title: str
    audience: str
    tone: str
    blog_kind: Literal["explainer", "tutorial", "news_roundup", "comparison", "system_design"] = "explainer"
    constraints: list[str] = Field(default_factory=list)
    tasks: list[Task]


class EvidenceItem(BaseModel):
    title: str
    url: str
    published_at: Optional[str] = None  # ISO "YYYY-MM-DD" preferred
    snippet: Optional[str] = None
    source: Optional[str] = None


class RouterDecision(BaseModel):
    needs_research: bool
    mode: Literal["closed_book", "hybrid", "open_book"]
    reason: str
    queries: list[str] = Field(default_factory=list)
    max_results_per_query: int = Field(5)


class EvidencePack(BaseModel):
    evidence: list[EvidenceItem] = Field(default_factory=list)


class ImageSpec(BaseModel):
    placeholder: str = Field(..., description="e.g. [[IMAGE_1]]")
    filename: str = Field(..., description="Save under images/, e.g. qkv_flow.png")
    alt: str
    caption: str
    prompt: str = Field(..., description="Prompt to send to the image model.")
    size: Literal["1024x1024", "1024x1536", "1536x1024"] = "1024x1024"
    quality: Literal["low", "medium", "high"] = "medium"


class GlobalImagePlan(BaseModel):
    md_with_placeholders: str
    images: list[ImageSpec] = Field(default_factory=list)


class WorkerPayload(TypedDict):
    task: dict[str, Any]
    topic: str
    mode: str
    as_of: str
    recency_days: int
    plan: dict[str, Any]
    evidence: list[dict[str, Any]]
    model: str
    groq_api_key: Optional[str]


class State(TypedDict):
    topic: str

    # routing / research
    mode: str
    needs_research: bool
    queries: list[str]
    evidence: list[EvidenceItem]
    plan: Optional[Plan]

    # recency
    as_of: str
    recency_days: int

    # parallel fan-out workers
    sections: Annotated[list[tuple[int, str]], operator.add]  # (task_id, section_md)

    # reducer/image
    merged_md: str
    md_with_placeholders: str
    image_specs: list[dict[str, Any]]
    generated_images: list[dict[str, Any]]

    # output/runtime options
    model: str
    enable_research: bool
    enable_images: bool
    groq_api_key: Optional[str]
    tavily_api_key: Optional[str]
    google_api_key: Optional[str]
    save_outputs: bool
    embed_images: bool
    output_dir: str
    output_path: Optional[str]

    final: str
    final_with_data_uris: str


# -----------------------------
# 2) Router
# -----------------------------
ROUTER_SYSTEM = """You are a routing module for a technical blog planner.

Decide whether web research is needed BEFORE planning.

Modes:
- closed_book (needs_research=false): evergreen concepts.
- hybrid (needs_research=true): evergreen + needs up-to-date examples/tools/models.
- open_book (needs_research=true): volatile weekly/news/"latest"/pricing/policy.

If needs_research=true:
- Output 3–10 high-signal, scoped queries.
- For open_book weekly roundup, include queries reflecting last 7 days.
"""


def router_node(state: State) -> dict[str, Any]:
    as_of = state.get("as_of") or date.today().isoformat()
    if not state.get("enable_research", True):
        return {
            "needs_research": False,
            "mode": "closed_book",
            "queries": [],
            "as_of": as_of,
            "recency_days": 3650,
        }

    decision = _invoke_structured(
        RouterDecision,
        [
            SystemMessage(content=ROUTER_SYSTEM),
            HumanMessage(content=f"Topic: {state['topic']}\nAs-of date: {as_of}"),
        ],
        model=state.get("model") or DEFAULT_LLM_MODEL,
        api_key=state.get("groq_api_key"),
    )

    if decision.mode == "open_book":
        recency_days = 7
    elif decision.mode == "hybrid":
        recency_days = 45
    else:
        recency_days = 3650

    return {
        "needs_research": decision.needs_research,
        "mode": decision.mode,
        "queries": decision.queries,
        "as_of": as_of,
        "recency_days": recency_days,
    }


def route_next(state: State) -> str:
    if not state.get("enable_research", True):
        return "orchestrator"
    return "research" if state.get("needs_research") else "orchestrator"


# -----------------------------
# 3) Research (Tavily)
# -----------------------------
def _tavily_search(query: str, max_results: int = 5, api_key: Optional[str] = None) -> list[dict[str, Any]]:
    resolved_key = api_key or os.getenv("TAVILY_API_KEY")
    if not resolved_key:
        logger.info("TAVILY_API_KEY not set; skipping web search.")
        return []

    try:
        from langchain_tavily import TavilySearch

        tool = TavilySearch(max_results=max_results, tavily_api_key=resolved_key)
        results = tool.invoke({"query": query})

        if isinstance(results, dict):
            if results.get("error"):
                logger.warning("Tavily search returned error for %r: %s", query, results["error"])
                return []
            items = results.get("results") or []
        elif isinstance(results, list):
            items = results
        else:
            items = []

        out: list[dict[str, Any]] = []
        for r in items:
            if not isinstance(r, dict):
                continue
            out.append(
                {
                    "title": r.get("title") or "",
                    "url": r.get("url") or "",
                    "snippet": r.get("content") or r.get("snippet") or "",
                    "published_at": r.get("published_date") or r.get("published_at"),
                    "source": r.get("source"),
                }
            )
        return out
    except Exception as exc:
        logger.warning("Tavily search failed for query %r: %s", query, exc)
        return []


def _iso_to_date(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s[:10])
    except Exception:
        return None


RESEARCH_SYSTEM = """You are a research synthesizer.

Given raw web search results, produce EvidenceItem objects.

Rules:
- Only include items with a non-empty url.
- Prefer relevant + authoritative sources.
- Normalize published_at to ISO YYYY-MM-DD if reliably inferable; else null (do NOT guess).
- Keep snippets short.
- Deduplicate by URL.
"""


def research_node(state: State) -> dict[str, Any]:
    queries = (state.get("queries") or [])[:10]
    tavily_key = state.get("tavily_api_key")
    raw: list[dict[str, Any]] = []
    for q in queries:
        raw.extend(_tavily_search(q, max_results=6, api_key=tavily_key))

    if not raw:
        return {"evidence": []}

    as_of_str = state.get("as_of") or date.today().isoformat()
    recency_days = int(state.get("recency_days", 3650))

    try:
        pack = _invoke_structured(
            EvidencePack,
            [
                SystemMessage(content=RESEARCH_SYSTEM),
                HumanMessage(
                    content=(
                        f"As-of date: {as_of_str}\n"
                        f"Recency days: {recency_days}\n\n"
                        f"Raw results:\n{raw}"
                    )
                ),
            ],
            model=state.get("model") or DEFAULT_LLM_MODEL,
            api_key=state.get("groq_api_key"),
        )
    except Exception as exc:
        logger.warning("Research synthesis failed; continuing without evidence: %s", exc)
        return {"evidence": []}

    dedup: dict[str, EvidenceItem] = {}
    for e in pack.evidence:
        if e.url:
            dedup[e.url] = e
    evidence = list(dedup.values())

    if state.get("mode") == "open_book":
        as_of_dt = _iso_to_date(as_of_str)
        if as_of_dt is not None:
            cutoff = as_of_dt - timedelta(days=recency_days)
            evidence = [e for e in evidence if (d := _iso_to_date(e.published_at)) and d >= cutoff]

    return {"evidence": evidence}


# -----------------------------
# 4) Orchestrator (Plan)
# -----------------------------
ORCH_SYSTEM = """You are a senior technical writer and developer advocate.
Produce a highly actionable outline for a technical blog post.

Requirements:
- 5–9 tasks, each with goal + 3–6 bullets + target_words.
- Tags are flexible; do not force a fixed taxonomy.

Grounding:
- closed_book: evergreen, no evidence dependence.
- hybrid: use evidence for up-to-date examples; mark those tasks requires_research=True and requires_citations=True.
- open_book: weekly/news roundup:
  - Set blog_kind="news_roundup"
  - No tutorial content unless requested
  - If evidence is weak, plan should explicitly reflect that (don’t invent events).

Output must match Plan schema.
"""


def orchestrator_node(state: State) -> dict[str, Any]:
    mode = state.get("mode") or "closed_book"
    evidence = state.get("evidence", [])
    as_of = state.get("as_of") or date.today().isoformat()
    recency_days = int(state.get("recency_days", 3650))

    forced_kind = "news_roundup" if mode == "open_book" else None

    plan = _invoke_structured(
        Plan,
        [
            SystemMessage(content=ORCH_SYSTEM),
            HumanMessage(
                content=(
                    f"Topic: {state['topic']}\n"
                    f"Mode: {mode}\n"
                    f"As-of: {as_of} (recency_days={recency_days})\n"
                    f"{'Force blog_kind=news_roundup' if forced_kind else ''}\n\n"
                    f"Evidence:\n{[e.model_dump() for e in evidence][:16]}"
                )
            ),
        ],
        model=state.get("model") or DEFAULT_LLM_MODEL,
        api_key=state.get("groq_api_key"),
    )
    if forced_kind:
        plan.blog_kind = "news_roundup"

    return {"plan": plan}


# -----------------------------
# 5) Fanout
# -----------------------------
def fanout(state: State) -> list[Send]:
    plan = state.get("plan")
    if plan is None:
        raise ValueError("fanout called without plan.")

    as_of = state.get("as_of") or date.today().isoformat()
    recency_days = int(state.get("recency_days", 3650))
    mode = state.get("mode") or "closed_book"

    return [
        Send(
            "worker",
            {
                "task": task.model_dump(),
                "topic": state["topic"],
                "mode": mode,
                "as_of": as_of,
                "recency_days": recency_days,
                "plan": plan.model_dump(),
                "evidence": [e.model_dump() for e in state.get("evidence", [])],
                "model": state.get("model") or DEFAULT_LLM_MODEL,
                "groq_api_key": state.get("groq_api_key"),
            },
        )
        for task in plan.tasks
    ]


# -----------------------------
# 6) Worker
# -----------------------------
WORKER_SYSTEM = """You are a senior technical writer and developer advocate.
Write ONE section of a technical blog post in Markdown.

Constraints:
- Cover ALL bullets in order.
- Target words ±15%.
- Output only section markdown starting with "## <Section Title>".

Scope guard:
- If blog_kind=="news_roundup", do NOT drift into tutorials (scraping/RSS/how to fetch).
  Focus on events + implications.

Grounding:
- If mode=="open_book": do not introduce any specific event/company/model/funding/policy claim unless supported by provided Evidence URLs.
  For each supported claim, attach a Markdown link ([Source](URL)).
  If unsupported, write "Not found in provided sources."
- If requires_citations==true (hybrid tasks): cite Evidence URLs for external claims.

Code:
- If requires_code==true, include at least one minimal snippet.
"""


def worker_node(state: WorkerPayload) -> dict[str, Any]:
    task = Task(**state["task"])
    plan = Plan(**state["plan"])
    evidence = [EvidenceItem(**e) for e in state.get("evidence", [])]

    bullets_text = "\n- " + "\n- ".join(task.bullets)
    evidence_text = "\n".join(
        f"- {e.title} | {e.url} | {e.published_at or 'date:unknown'}"
        for e in evidence[:20]
    )

    llm_client = get_llm(
        model=state.get("model") or DEFAULT_LLM_MODEL,
        api_key=state.get("groq_api_key"),
    )
    messages = [
        SystemMessage(content=WORKER_SYSTEM),
        HumanMessage(
            content=(
                f"Blog title: {plan.blog_title}\n"
                f"Audience: {plan.audience}\n"
                f"Tone: {plan.tone}\n"
                f"Blog kind: {plan.blog_kind}\n"
                f"Constraints: {plan.constraints}\n"
                f"Topic: {state['topic']}\n"
                f"Mode: {state.get('mode')}\n"
                f"As-of: {state.get('as_of')} (recency_days={state.get('recency_days')})\n\n"
                f"Section title: {task.title}\n"
                f"Goal: {task.goal}\n"
                f"Target words: {task.target_words}\n"
                f"Tags: {task.tags}\n"
                f"requires_research: {task.requires_research}\n"
                f"requires_citations: {task.requires_citations}\n"
                f"requires_code: {task.requires_code}\n"
                f"Bullets:{bullets_text}\n\n"
                f"Evidence (ONLY cite these URLs):\n{evidence_text}\n"
            )
        ),
    ]
    response = _call_with_rate_limit_retry(lambda: llm_client.invoke(messages))
    section_md = _coerce_text_content(response.content)

    return {"sections": [(task.id, section_md)]}


# ============================================================
# 7) ReducerWithImages (subgraph)
#    merge_content -> decide_images -> generate_and_place_images
# ============================================================
def _normalize_heading_text(line: str) -> str:
    return re.sub(r"\s+", " ", line.lstrip("#").strip()).lower()


def _normalize_section_markdown(
    section_md: str,
    expected_title: Optional[str] = None,
    blog_title: Optional[str] = None,
) -> str:
    """Normalize a section to avoid missing or duplicated ## section headings."""
    lines = section_md.strip().splitlines()
    if not lines:
        return f"## {expected_title}" if expected_title else ""

    if blog_title and re.match(r"^#\s+[^#]", lines[0]):
        if _normalize_heading_text(lines[0]) == _normalize_heading_text(blog_title):
            lines = lines[1:]
            while lines and not lines[0].strip():
                lines = lines[1:]

    if not lines:
        return f"## {expected_title}" if expected_title else ""

    if re.match(r"^#\s+[^#]", lines[0]):
        lines[0] = "#" + lines[0]

    if not re.match(r"^##\s+", lines[0]) and expected_title:
        lines.insert(0, "")
        lines.insert(0, f"## {expected_title}")

    deduped: list[str] = []
    prev_h2_norm: Optional[str] = None
    for line in lines:
        if re.match(r"^##\s+", line):
            cur_norm = _normalize_heading_text(line)
            if cur_norm == prev_h2_norm:
                continue
            prev_h2_norm = cur_norm
            deduped.append(line)
        elif line.strip() == "":
            deduped.append(line)
        else:
            prev_h2_norm = None
            deduped.append(line)

    return re.sub(r"\n{3,}", "\n\n", "\n".join(deduped)).strip()


def merge_content(state: State) -> dict[str, Any]:
    plan = state.get("plan")
    if plan is None:
        raise ValueError("merge_content called without plan.")

    task_titles = {task.id: task.title for task in plan.tasks}
    ordered_sections = [
        _normalize_section_markdown(
            md,
            expected_title=task_titles.get(task_id),
            blog_title=plan.blog_title,
        )
        for task_id, md in sorted(state.get("sections", []), key=lambda x: x[0])
    ]
    body = "\n\n".join(s for s in ordered_sections if s).strip()
    merged_md = f"# {plan.blog_title}\n\n{body}\n"
    return {"merged_md": merged_md}


DECIDE_IMAGES_SYSTEM = """You are an expert technical editor.
Decide if images/diagrams are needed for THIS blog.

Rules:
- Max 3 images total.
- Each image must materially improve understanding (diagram/flow/table-like visual).
- Insert placeholders exactly: [[IMAGE_1]], [[IMAGE_2]], [[IMAGE_3]].
- If no images needed: md_with_placeholders must equal input and images=[].
- Avoid decorative images; prefer technical diagrams with short labels.
Return strictly GlobalImagePlan.
"""


def decide_images(state: State) -> dict[str, Any]:
    merged_md = state["merged_md"]
    plan = state.get("plan")
    if plan is None:
        raise ValueError("decide_images called without plan.")

    if not state.get("enable_images", True):
        return {
            "md_with_placeholders": merged_md,
            "image_specs": [],
        }

    try:
        image_plan = _invoke_structured(
            GlobalImagePlan,
            [
                SystemMessage(content=DECIDE_IMAGES_SYSTEM),
                HumanMessage(
                    content=(
                        f"Blog kind: {plan.blog_kind}\n"
                        f"Topic: {state['topic']}\n\n"
                        "Insert placeholders + propose image prompts.\n\n"
                        f"{merged_md}"
                    )
                ),
            ],
            model=state.get("model") or DEFAULT_LLM_MODEL,
            api_key=state.get("groq_api_key"),
        )
        return {
            "md_with_placeholders": image_plan.md_with_placeholders,
            "image_specs": [img.model_dump() for img in image_plan.images],
        }
    except Exception as exc:
        logger.warning("Image planning failed; continuing with text-only blog: %s", exc)
        return {
            "md_with_placeholders": merged_md,
            "image_specs": [],
        }


def _gemini_generate_image_bytes(prompt: str, api_key: Optional[str] = None) -> tuple[bytes, str]:
    """Generate raw image bytes and MIME type via Gemini."""
    resolved_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not resolved_key:
        raise ValueError("GOOGLE_API_KEY / GEMINI_API_KEY is not set.")

    from google import genai
    from google.genai import types

    client = genai.Client(api_key=resolved_key)
    resp = client.models.generate_content(
        model="gemini-2.5-flash-image",
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            safety_settings=[
                types.SafetySetting(
                    category=types.HarmCategory.HARM_CATEGORY_DANGEROUS_CONTENT,
                    threshold=types.HarmBlockThreshold.BLOCK_ONLY_HIGH,
                )
            ],
        ),
    )

    parts = getattr(resp, "parts", None)
    candidates = getattr(resp, "candidates", None)
    if not parts and candidates:
        try:
            first_content = getattr(candidates[0], "content", None)
            parts = getattr(first_content, "parts", None) if first_content else None
        except Exception:
            parts = None

    if not parts:
        raise RuntimeError("No image content returned (safety/quota/SDK change).")

    for part in parts:
        inline = getattr(part, "inline_data", None)
        data = getattr(inline, "data", None) if inline else None
        if data:
            raw_bytes = base64.b64decode(data) if isinstance(data, str) else bytes(data)
            mime_type = getattr(inline, "mime_type", None) or "image/png"
            return raw_bytes, mime_type

    raise RuntimeError("No inline image bytes found in response.")


def _infer_mime_type(path: Path) -> str:
    ext = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".webp": "image/webp",
    }.get(ext, "image/png")


def generate_and_place_images(state: State) -> dict[str, Any]:
    plan = state.get("plan")
    if plan is None:
        raise ValueError("generate_and_place_images called without plan.")

    save_outputs = state.get("save_outputs", True)
    embed_images = state.get("embed_images", False)
    output_dir = Path(state.get("output_dir") or DEFAULT_OUTPUT_DIR).resolve()

    base_md = state.get("md_with_placeholders") or state["merged_md"]
    md_for_output = base_md
    md_with_data_uris = base_md
    image_specs = (state.get("image_specs") or []) if state.get("enable_images", True) else []
    generated_images: list[dict[str, Any]] = []

    images_dir = output_dir / "images"
    disk_writable = save_outputs
    if image_specs and disk_writable:
        try:
            images_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Unable to create images directory %s; keeping outputs in memory: %s", images_dir, exc)
            disk_writable = False

    for idx, spec in enumerate(image_specs, start=1):
        placeholder = spec.get("placeholder", f"[[IMAGE_{idx}]]")
        alt = spec.get("alt", "")
        caption = spec.get("caption", "")
        safe_filename = _sanitize_image_filename(spec.get("filename", ""), idx)
        out_path = images_dir / safe_filename

        img_bytes: Optional[bytes] = None
        mime_type = _infer_mime_type(out_path)
        saved_image_to_disk = False

        if disk_writable and out_path.exists():
            try:
                img_bytes = out_path.read_bytes()
                saved_image_to_disk = True
            except OSError as exc:
                logger.warning("Failed to read cached image %s: %s", out_path, exc)

        if img_bytes is None:
            try:
                img_bytes, mime_type = _gemini_generate_image_bytes(
                    spec["prompt"],
                    api_key=state.get("google_api_key"),
                )
            except Exception as exc:
                logger.warning("Image generation failed for %s: %s", safe_filename, exc)
                fallback_parts = [f"> **[IMAGE OMITTED]** {caption}".strip()] if caption else []
                if alt:
                    fallback_parts.append(f"> **Alt:** {alt}")
                fallback_block = "\n>\n".join(fallback_parts)
                md_for_output = md_for_output.replace(placeholder, fallback_block)
                md_with_data_uris = md_with_data_uris.replace(placeholder, fallback_block)
                continue

            if disk_writable:
                try:
                    out_path.write_bytes(img_bytes)
                    saved_image_to_disk = True
                except OSError as exc:
                    logger.warning("Unable to write image %s; keeping in memory: %s", out_path, exc)

        b64_data = base64.b64encode(img_bytes).decode("ascii")
        data_uri = f"data:{mime_type};base64,{b64_data}"

        generated_images.append(
            {
                "filename": safe_filename,
                "placeholder": placeholder,
                "alt": alt,
                "caption": caption,
                "mime_type": mime_type,
                "base64": b64_data,
                "data_uri": data_uri,
                "path": str(out_path) if saved_image_to_disk else None,
            }
        )

        caption_line = f"\n*{caption}*" if caption else ""
        data_uri_md = f"![{alt}]({data_uri}){caption_line}"
        md_with_data_uris = md_with_data_uris.replace(placeholder, data_uri_md)

        if embed_images or not saved_image_to_disk:
            output_img_md = data_uri_md
        else:
            output_img_md = f"![{alt}](images/{safe_filename}){caption_line}"
        md_for_output = md_for_output.replace(placeholder, output_img_md)

    saved_md_path: Optional[str] = None
    if save_outputs:
        md_filename = f"{sanitize_filename(plan.blog_title)}.md"
        md_path = output_dir / md_filename
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            md_path.write_text(md_for_output, encoding="utf-8")
            saved_md_path = str(md_path)
        except OSError as exc:
            logger.warning("Unable to write markdown file %s; returning in-memory result: %s", md_path, exc)

    return {
        "final": md_for_output,
        "final_with_data_uris": md_with_data_uris,
        "generated_images": generated_images,
        "output_path": saved_md_path,
    }


# Build reducer subgraph
reducer_graph = StateGraph(State)
reducer_graph.add_node("merge_content", merge_content)
reducer_graph.add_node("decide_images", decide_images)
reducer_graph.add_node("generate_and_place_images", generate_and_place_images)
reducer_graph.add_edge(START, "merge_content")
reducer_graph.add_edge("merge_content", "decide_images")
reducer_graph.add_edge("decide_images", "generate_and_place_images")
reducer_graph.add_edge("generate_and_place_images", END)
reducer_subgraph = reducer_graph.compile()

# -----------------------------
# 8) Build main graph
# -----------------------------
g = StateGraph(State)
g.add_node("router", router_node)
g.add_node("research", research_node)
g.add_node("orchestrator", orchestrator_node)
g.add_node("worker", worker_node)
g.add_node("reducer", reducer_subgraph)

g.add_edge(START, "router")
g.add_conditional_edges("router", route_next, {"research": "research", "orchestrator": "orchestrator"})
g.add_edge("research", "orchestrator")

g.add_conditional_edges("orchestrator", fanout, ["worker"])
g.add_edge("worker", "reducer")
g.add_edge("reducer", END)

app = g.compile()


def run_blog_agent(
    topic: str,
    *,
    as_of: Optional[str] = None,
    save_to_disk: bool = True,
    embed_images: bool = False,
    output_dir: Optional[str | Path] = None,
    model: str = DEFAULT_LLM_MODEL,
    enable_research: bool = True,
    enable_images: bool = True,
    groq_api_key: Optional[str] = None,
    tavily_api_key: Optional[str] = None,
    google_api_key: Optional[str] = None,
) -> dict[str, Any]:
    """Run the Scrypta blog generation pipeline and return Markdown plus image artifacts."""
    cleaned_topic = topic.strip()
    if not cleaned_topic:
        raise ValueError("topic must be a non-empty string.")

    resolved_keys = validate_api_keys(
        require_groq=True,
        groq_api_key=groq_api_key,
        tavily_api_key=tavily_api_key,
        google_api_key=google_api_key,
    )

    resolved_as_of = as_of or date.today().isoformat()
    resolved_output_dir = Path(output_dir).resolve() if output_dir else DEFAULT_OUTPUT_DIR

    initial_state: State = {
        "topic": cleaned_topic,
        "mode": "",
        "needs_research": False,
        "queries": [],
        "evidence": [],
        "plan": None,
        "as_of": resolved_as_of,
        "recency_days": 3650,
        "sections": [],
        "merged_md": "",
        "md_with_placeholders": "",
        "image_specs": [],
        "generated_images": [],
        "model": model,
        "enable_research": enable_research,
        "enable_images": enable_images,
        "groq_api_key": resolved_keys["GROQ_API_KEY"],
        "tavily_api_key": resolved_keys["TAVILY_API_KEY"],
        "google_api_key": resolved_keys["GOOGLE_API_KEY"],
        "save_outputs": save_to_disk,
        "embed_images": embed_images,
        "output_dir": str(resolved_output_dir),
        "output_path": None,
        "final": "",
        "final_with_data_uris": "",
    }

    result = app.invoke(initial_state, config={"max_concurrency": 1})
    plan = result.get("plan")
    title = plan.blog_title if isinstance(plan, Plan) else cleaned_topic

    return {
        "title": title,
        "filename": f"{sanitize_filename(title)}.md",
        "markdown": result["final"],
        "markdown_with_data_uris": result.get("final_with_data_uris") or result["final"],
        "images": result.get("generated_images", []),
        "output_path": result.get("output_path"),
        "mode": result.get("mode"),
        "as_of": resolved_as_of,
        "evidence": [
            e.model_dump() if isinstance(e, EvidenceItem) else e
            for e in result.get("evidence", [])
        ],
        "plan": plan.model_dump() if isinstance(plan, Plan) else plan,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    parser = argparse.ArgumentParser(description="Run the Scrypta blog writing agent.")
    parser.add_argument(
        "topic",
        nargs="?",
        default="Demystifying Self-Attention: From Theory to Production Code",
        help="Blog topic to generate.",
    )
    parser.add_argument("--no-save", action="store_true", help="Do not write output files to disk.")
    parser.add_argument("--embed-images", action="store_true", help="Embed generated images as base64 data URIs.")
    args = parser.parse_args()

    output = run_blog_agent(
        args.topic,
        save_to_disk=not args.no_save,
        embed_images=args.embed_images,
    )
    print(f"Generated: {output['title']}")
    if output["output_path"]:
        print(f"Saved to: {output['output_path']}")
    print(f"Images generated: {len(output['images'])}")
