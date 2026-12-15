from __future__ import annotations

import base64
import hashlib
import html
import os
import re
from pathlib import Path
from typing import Any, Optional

import streamlit as st
from dotenv import load_dotenv

from backend import DEFAULT_LLM_MODEL, list_available_groq_models, run_blog_agent

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

_IMAGE_TAG_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_DATA_URI_RE = re.compile(r"^data:([^;]+);base64,(.+)$", re.DOTALL)


def _read_streamlit_secret(name: str) -> Optional[str]:
    """Safely read a key from st.secrets without failing if secrets.toml is absent."""
    try:
        value = st.secrets.get(name)
        return str(value).strip() if value else None
    except Exception:
        return None


def resolve_api_key(sidebar_override: str, *names: str) -> Optional[str]:
    """Resolve an API key from sidebar override -> st.secrets -> environment."""
    if sidebar_override and sidebar_override.strip():
        return sidebar_override.strip()

    for name in names:
        secret_val = _read_streamlit_secret(name)
        if secret_val:
            return secret_val
        env_val = os.getenv(name)
        if env_val and env_val.strip():
            return env_val.strip()

    return None


def markdown_to_html(md_text: str, title: str) -> str:
    """Convert Markdown (including base64 data-URI images) into a styled standalone HTML document."""
    try:
        from markdown_it import MarkdownIt

        renderer = MarkdownIt("commonmark", {"html": False}).enable("table")
        body_html = renderer.render(md_text)
    except ImportError:
        escaped = html.escape(md_text)
        body_html = f"<pre style='white-space: pre-wrap;'>{escaped}</pre>"

    safe_title = html.escape(title or "Scrypta Blog Post")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{safe_title}</title>
  <style>
    :root {{
      color-scheme: light dark;
    }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.7;
      max-width: 860px;
      margin: 2.5rem auto;
      padding: 0 1.25rem;
      color: #1f2937;
      background: #ffffff;
    }}
    h1, h2, h3, h4 {{
      color: #111827;
      line-height: 1.3;
      margin-top: 1.8rem;
    }}
    h1 {{
      font-size: 2.1rem;
      border-bottom: 2px solid #e5e7eb;
      padding-bottom: 0.5rem;
    }}
    pre {{
      background: #0f172a;
      color: #e2e8f0;
      padding: 1rem;
      border-radius: 8px;
      overflow-x: auto;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 0.9em;
    }}
    :not(pre) > code {{
      background: #f3f4f6;
      padding: 0.15rem 0.35rem;
      border-radius: 4px;
    }}
    blockquote {{
      border-left: 4px solid #6366f1;
      margin: 1rem 0;
      padding: 0.25rem 1rem;
      color: #4b5563;
      background: #f9fafb;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 1.25rem 0;
    }}
    th, td {{
      border: 1px solid #d1d5db;
      padding: 0.6rem 0.75rem;
      text-align: left;
    }}
    th {{
      background: #f3f4f6;
    }}
    img {{
      max-width: 100%;
      height: auto;
      border-radius: 8px;
      margin: 1rem 0 0.35rem;
      display: block;
    }}
  </style>
</head>
<body>
{body_html}
</body>
</html>
"""


def _decode_image_from_src(
    src: str,
    images_by_name: dict[str, dict[str, Any]],
) -> Optional[tuple[bytes, Optional[str]]]:
    """Extract raw image bytes and optional caption from a Markdown image target."""
    data_match = _DATA_URI_RE.match(src.strip())
    if data_match:
        try:
            raw_bytes = base64.b64decode(data_match.group(2))
            return raw_bytes, None
        except Exception:
            return None

    name = Path(src).name
    meta = images_by_name.get(name)
    if meta and meta.get("base64"):
        try:
            return base64.b64decode(meta["base64"]), meta.get("caption")
        except Exception:
            return None
    return None


def render_article(md_text: str, images: list[dict[str, Any]]) -> None:
    """Render Markdown content and inline images reliably via st.markdown and st.image."""
    images_by_name = {
        img["filename"]: img
        for img in images
        if isinstance(img, dict) and img.get("filename")
    }
    rendered_names: set[str] = set()

    pos = 0
    for match in _IMAGE_TAG_RE.finditer(md_text):
        before = md_text[pos:match.start()].strip()
        if before:
            st.markdown(before)

        alt_text = match.group(1).strip()
        src = match.group(2).strip()
        decoded = _decode_image_from_src(src, images_by_name)

        if decoded is not None:
            img_bytes, meta_caption = decoded
            img_name = Path(src).name
            if img_name in images_by_name:
                rendered_names.add(img_name)
            st.image(img_bytes, caption=meta_caption or alt_text or None, width="stretch")
        else:
            st.markdown(match.group(0))

        pos = match.end()

    tail = md_text[pos:].strip()
    if tail:
        st.markdown(tail)

    remaining = [
        img for img in images
        if isinstance(img, dict) and img.get("base64") and img.get("filename") not in rendered_names
    ]
    if remaining and not _IMAGE_TAG_RE.search(md_text):
        st.subheader("Generated Diagrams")
        for img in remaining:
            try:
                st.image(
                    base64.b64decode(img["base64"]),
                    caption=img.get("caption") or img.get("alt") or img.get("filename"),
                    width="stretch",
                )
            except Exception:
                continue


def main() -> None:
    st.set_page_config(
        page_title="Scrypta — AI Technical Blog Writer",
        page_icon="✍️",
        layout="wide",
    )

    st.title("✍️ Scrypta — Multi-Agent Technical Blog Writer")
    st.caption(
        "Plan, research, draft in parallel, and illustrate technical articles with LangGraph, Groq, Tavily, and Gemini."
    )

    with st.sidebar:
        st.header("Configuration")
        st.caption(
            "Optionally override API keys below. Blank fields automatically fall back to environment variables or Streamlit secrets."
        )

        groq_input = st.text_input(
            "GROQ_API_KEY (Required)",
            type="password",
            placeholder="Uses env / secrets if blank",
        )
        tavily_input = st.text_input(
            "TAVILY_API_KEY (Optional)",
            type="password",
            placeholder="Uses env / secrets if blank",
        )
        gemini_input = st.text_input(
            "GEMINI_API_KEY (Optional)",
            type="password",
            placeholder="Uses env / secrets if blank",
        )

        groq_key = resolve_api_key(groq_input, "GROQ_API_KEY")
        tavily_key = resolve_api_key(tavily_input, "TAVILY_API_KEY")
        gemini_key = resolve_api_key(gemini_input, "GEMINI_API_KEY", "GOOGLE_API_KEY")

        model_cache_id = hashlib.sha256((groq_key or "").encode("utf-8")).hexdigest()[:12]
        if st.session_state.get("_models_cache_id") != model_cache_id:
            st.session_state["_models_cache_id"] = model_cache_id
            st.session_state["_available_models"] = list_available_groq_models(groq_key)
        available_models = st.session_state.get("_available_models") or [DEFAULT_LLM_MODEL]
        default_idx = available_models.index(DEFAULT_LLM_MODEL) if DEFAULT_LLM_MODEL in available_models else 0

        st.divider()
        model_name = st.selectbox(
            "Groq Model",
            options=available_models,
            index=default_idx,
            help="Loaded dynamically from your Groq account. Switch to a smaller model (e.g. openai/gpt-oss-20b) if you hit free-tier TPM limits.",
        )
        enable_research = st.toggle("Enable web research (Tavily)", value=True)
        enable_images = st.toggle("Enable diagram generation (Gemini)", value=True)

        st.divider()
        st.markdown("**Key Status**")
        st.markdown(f"- `GROQ_API_KEY`: {'✅ Configured' if groq_key else '⚠️ Missing'}")
        st.markdown(f"- `TAVILY_API_KEY`: {'✅ Configured' if tavily_key else '➖ Not set (closed-book fallback)'}")
        st.markdown(f"- `GEMINI_API_KEY`: {'✅ Configured' if gemini_key else '➖ Not set (text-only fallback)'}")

    with st.form("blog_generator_form"):
        topic = st.text_area(
            "Blog Topic",
            placeholder="e.g., Demystifying Self-Attention: From Theory to Production Code",
            height=100,
        )
        submitted = st.form_submit_button("Generate Blog", type="primary", width="stretch")

    if submitted:
        with st.spinner("Planning outline, researching sources, drafting sections, and generating visuals..."):
            try:
                result = run_blog_agent(
                    topic=topic,
                    save_to_disk=False,
                    embed_images=True,
                    model=model_name,
                    enable_research=enable_research,
                    enable_images=enable_images,
                    groq_api_key=groq_key,
                    tavily_api_key=tavily_key,
                    google_api_key=gemini_key,
                )
                st.session_state["blog_result"] = result
            except ValueError as exc:
                st.error(f"Configuration or input error: {exc}")
            except Exception as exc:
                msg = str(exc)
                if "429" in msg or "rate_limit_exceeded" in msg:
                    st.error(
                        "Groq rate limit (TPM) exceeded even after automatic retries. "
                        "Try selecting a smaller model in the sidebar (e.g. `openai/gpt-oss-20b`) "
                        "or wait 15–30 seconds and retry.\n\n"
                        f"Details: {msg}"
                    )
                else:
                    st.error(f"An error occurred while generating the blog post: {msg}")

    result = st.session_state.get("blog_result")
    if result:
        st.divider()
        col1, col2, col3 = st.columns(3)
        col1.metric("Research Mode", str(result.get("mode") or "closed_book"))
        col2.metric("Evidence Sources", len(result.get("evidence") or []))
        col3.metric("Generated Images", len(result.get("images") or []))

        standalone_md = result.get("markdown_with_data_uris") or result.get("markdown") or ""
        md_filename = result.get("filename") or "blog_post.md"
        html_filename = f"{Path(md_filename).stem}.html"
        html_export = markdown_to_html(standalone_md, title=result.get("title") or "Scrypta Blog Post")

        dl_col1, dl_col2 = st.columns(2)
        with dl_col1:
            st.download_button(
                label="Download Markdown (.md)",
                data=standalone_md.encode("utf-8"),
                file_name=md_filename,
                mime="text/markdown",
                width="stretch",
            )
        with dl_col2:
            st.download_button(
                label="Download Styled HTML (.html)",
                data=html_export.encode("utf-8"),
                file_name=html_filename,
                mime="text/html",
                width="stretch",
            )

        st.divider()
        render_article(standalone_md, result.get("images") or [])

        evidence = result.get("evidence") or []
        if evidence:
            with st.expander(f"Research Sources ({len(evidence)})"):
                for item in evidence:
                    item_title = item.get("title") or item.get("url")
                    item_url = item.get("url")
                    pub = item.get("published_at")
                    suffix = f" ({pub})" if pub else ""
                    if item_url:
                        st.markdown(f"- [{item_title}]({item_url}){suffix}")


if __name__ == "__main__":
    main()
