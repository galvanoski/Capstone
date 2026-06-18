# The Geek Cat — Marketing Agent

Full-stack multi-agent marketing pipeline that generates copy, images, mockups, SEO metadata, and social media posts for print-on-demand products using AI. Built with FastAPI + LangGraph (backend) and Nuxt 3 (frontend).

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | Python 3.11, FastAPI, LangGraph |
| Frontend | Nuxt 3, Vue 3, Nitro |
| LLMs | OpenRouter (GPT, Gemini, Claude) |
| Vector Store | ChromaDB |
| Search | SQLite FTS5 + BM25 |
| Checkpoints | SQLite (LangGraph AsyncSqliteSaver) |
| Streaming | Server-Sent Events (SSE) |

## Quick Start

### Backend

```bash
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env   # edit OPENROUTER_API_KEY
uvicorn main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
pnpm install
cp .env.example .env
pnpm dev
```

Open `http://localhost:3000` in your browser.

## Configuration

Key environment variables (see `.env.example` for the full list):

| Variable | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | — | LLM access (required) |
| `LLM_MODEL` | `openai/gpt-5-mini` | Text generation |
| `VISION_MODEL` | `google/gemini-2.5-flash-image` | Image description |
| `IMAGE_GEN_MODEL_1/2/3` | Gemini variants | Image generation |
| `DB_PATH` | `threads.db` | LangGraph checkpoint file |
| `NUXT_SESSION_PASSWORD` | — | Session encryption (frontend) |

## Features

- **Multi-agent pipeline** — research → copywriting → image prompt → SEO → publishing
- **SSE streaming** — real-time streaming of all LLM responses
- **Image-to-image mockups** — upload a design and generate t-shirt, mug, sticker, or hoodie mockups with AI
- **Long-term memory** — ChromaDB + FTS5 stores brand rules, user preferences, past evaluations
- **6-hook middleware** — before/after agent, model, and node hooks for context injection
- **Regeneration** — thumbs-up/down approval with feedback-driven copy regeneration
- **Web research** — trend research node with Brave Search
- **RAG product catalog** — vector search over print-on-demand product SKUs
- **Compile-free prompts** — all 15 LLM system prompts are **plain `.txt` files** in `backend/prompts/`; edit any time without recompiling. Uses 7 prompt engineering techniques (task decomposition, meta-prompting, structured JSON output, verification guardrails, etc.) — see [TECHNICAL_DOCS.md#prompt-engineering](TECHNICAL_DOCS.md#prompt-engineering) for details.

## Documentation

- [Technical Architecture](TECHNICAL_DOCS.md) — full architecture, project structure, API endpoints, key flows
- [Proposed Improvements](TECHNICAL_IMPROVEMENTS.md) — 10 improvements with impact/effort analysis
- **Swagger UI:** `http://localhost:8000/docs` — interactive API documentation

### Example Conversations

| File | Flow |
|---|---|
| [01-copywriting-flow.md](01-copywriting-flow.md) | Full agent pipeline — research → copy → image prompt → SEO |
| [02-image-to-mockup-flow.md](02-image-to-mockup-flow.md) | Upload a design → generate mockup → SEO → social post |
| [03-feedback-and-regeneration.md](03-feedback-and-regeneration.md) | Thumbs-down rejection → feedback → regenerate → approve |
| [04-research-trends-and-social-post.md](04-research-trends-and-social-post.md) | Trend research → generate social media post with context |

## Testing

```bash
cd backend
python -m pytest tests/ -q

cd frontend
pnpm test
```
