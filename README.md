# Scrypta — Multi-Agent Technical Blog Writing System

Scrypta is a LangGraph-powered technical blog writing pipeline that plans, researches, drafts sections in parallel, and optionally generates technical diagrams to produce publication-ready Markdown articles.

**Live App:** https://scrypta-blogwritingagent-haczruhkgac6gvruo9rjle.streamlit.app/

## Architecture Flow

```mermaid
flowchart LR
    START((START)) --> router["Router<br/>(closed_book / hybrid / open_book)"]
    router -->|needs_research=true| research["Research<br/>(Tavily Search + Evidence Synthesis)"]
    router -->|needs_research=false| orchestrator["Orchestrator<br/>(Structured Blog Plan)"]
    research --> orchestrator
    orchestrator -->|"Send() Fan-out"| worker["Parallel Workers<br/>(Section Writers)"]
    worker --> merge["Reducer: merge_content"]
    merge --> decide["Reducer: decide_images"]
    decide --> place["Reducer: generate_and_place_images<br/>(Gemini Image Gen + Disk/In-Memory Export)"]
    place --> END((END))
```

### Pipeline Stages

1. **Router (`router_node`)**: Classifies the topic into `closed_book` (evergreen), `hybrid` (evergreen + up-to-date examples), or `open_book` (recent news/roundup) and generates targeted search queries when research is needed.
2. **Research (`research_node`)**: Queries Tavily web search, synthesizes deduplicated `EvidenceItem` records, and applies recency filtering for `open_book` topics. Degrades gracefully to empty evidence if `TAVILY_API_KEY` is missing or search fails.
3. **Orchestrator (`orchestrator_node`)**: Produces a structured `Plan` (`blog_title`, `audience`, `tone`, `blog_kind`, and 5–9 section `Task` items).
4. **Parallel Workers (`fanout` → `worker_node`)**: Dispatches each planned section in parallel via LangGraph `Send`, accumulating `(task_id, section_md)` results using `Annotated[list[tuple[int, str]], operator.add]`.
5. **Reducer Subgraph (`reducer_subgraph`)**:
   - `merge_content`: Orders sections by task ID, normalizes headings, and prevents duplicate `##` section headers.
   - `decide_images`: Identifies up to 3 technical diagrams (`[[IMAGE_1]]`–`[[IMAGE_3]]`) when visuals materially improve clarity.
   - `generate_and_place_images`: Generates diagrams via Gemini (`gemini-2.5-flash-image`), degrades gracefully on errors/rate limits, writes sanitized files under `outputs/` when enabled, and returns both relative-path Markdown and self-contained base64 data-URI Markdown + image payloads in memory.

## Repository Structure

```text
Scrypta/
├── app.py                # Streamlit web UI with sidebar config, inline image rendering, and .md/.html exports
├── backend.py            # Production LangGraph pipeline & run_blog_agent() entrypoint
├── requirements.txt      # Pinned Python dependencies
├── README.md             # Project documentation
├── .gitignore            # Ignores .env, caches, virtualenvs, and generated outputs
├── examples/             # Sample generated blog posts (.md)
└── notebooks/            # Iterative development notebooks (1_bwa_basics .. 4_bwa_image)
```

## Environment Variables

Create a `.env` file in the project root (or export these variables in your deployment environment):

| Variable | Required | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | **Yes** | API key for `ChatGroq` (`openai/gpt-oss-120b`) used across routing, planning, writing, and editing nodes. |
| `TAVILY_API_KEY` | No | Enables live web search in `research_node`. If omitted or rate-limited, the pipeline falls back to closed-book drafting. |
| `GEMINI_API_KEY` / `GOOGLE_API_KEY` | No | Enables technical diagram generation via `google-genai` (`gemini-2.5-flash-image`). If omitted or rate-limited, the pipeline still returns the full text blog. |

Example `.env`:

```env
GROQ_API_KEY=gsk_...
TAVILY_API_KEY=tvly-...
GEMINI_API_KEY=AIza...
```

## Local Setup & Run Instructions

### 1. Create a virtual environment and install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the Streamlit web UI

```bash
streamlit run app.py
```

The UI lets you enter a blog topic, override API keys or toggle web research / diagram generation in the sidebar, view rendered articles with inline diagrams, and download standalone `.md` (base64-embedded images) or styled `.html` exports.

### 3. Run from the CLI

```bash
python backend.py "How Multi-Head Latent Attention Works"
```

Optional CLI flags:
- `--no-save`: Skip writing `.md` and image files to `outputs/` (useful for ephemeral filesystems).
- `--embed-images`: Embed generated images directly into Markdown as base64 data URIs.

### 4. Import and call programmatically

```python
from backend import run_blog_agent

result = run_blog_agent(
    "Building Reliable Multi-Agent Pipelines with LangGraph",
    save_to_disk=False,   # Safe for serverless / ephemeral cloud deployments
    embed_images=True,    # Self-contained Markdown with base64 data URIs
)

print(result["filename"])                 # e.g. building_reliable_multi_agent_pipelines_with_langgraph.md
print(result["markdown_with_data_uris"])  # In-memory Markdown ready for export
print(len(result["images"]))              # In-memory image payloads (base64, data_uri, metadata)
```

## Deploying to Streamlit Community Cloud

1. Push this repository to GitHub (ensure `.env` is not committed; it is excluded by `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch (`main`), and set **Main file path** to `app.py`.
4. Open **Advanced settings → Secrets** and add your API keys in TOML format:

```toml
GROQ_API_KEY = "gsk_..."
TAVILY_API_KEY = "tvly-..."
GEMINI_API_KEY = "AIza..."
```

5. Click **Deploy**. `app.py` runs completely in memory (`save_to_disk=False`, `embed_images=True`) so generated articles, inline diagrams, and `.md`/`.html` downloads work reliably on Streamlit's ephemeral filesystem.
