# AGENTS.md — The Geek Cat Marketing Agent

## Project Overview
Chat application with Python/FastAPI backend (LangGraph agent pipeline) and Nuxt 4 frontend (Vue 3). Generates marketing content: copy, SEO metadata, social media posts, images, and product listings for custom designs (t-shirts, hoodies, etc.).

## Prerequisites
- Python 3.11
- Node 22
- pnpm 11.5 (`corepack enable && corepack prepare pnpm@11.5.0 --activate`)
- OpenRouter API key (https://openrouter.ai/keys)
- A `.env` file at project root (copy from `.env.example`)

## Commands

### Backend (Python 3.11)
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
python -m pytest backend/tests/ --ignore=backend/tests/test_chat_api.py --ignore=backend/tests/test_copywriter_regression.py -x --tb=short
```

### Frontend (Node 22, pnpm 11.5)
```bash
cd frontend
pnpm install
pnpm dev              # development server on :3000
pnpm build            # production build → .output/
pnpm preview          # preview production build
pnpm lint             # ESLint check
pnpm typecheck        # vue-tsc type checking
pnpm test             # Vitest unit tests
pnpm test:e2e         # Playwright E2E tests (requires full app running)
```

### Docker Deployment
```bash
docker compose up --build
```

## Architecture

### Graph Pipeline
```
START → research → copywriter → [should_generate_image]
                                  ├── image_generator → publisher → END
                                  ├── seo_generator → publisher → END
                                  └── end (skip SEO, skip publisher)
```

### Entry Router (`_entry_router`)
Reads `_current_node` from AgentState. Known routes:
- `research` (default) — full pipeline from research
- `image_prompt_generator` — skip research, run image_prompt → copywriter → ...
- `copywriter` — skip research, run copywriter → END

### Routing Conditions
- `should_generate_image`: routes copywriter output → image_generator / seo_generator / end
- `should_run_copywriter`: routes seo_generator → copywriter for redo
- `has_published`: routes publisher → END or back to copywriter

### Intent Classifier
Central LLM call in `IntentClassifier.classify()` replaces hardcoded keyword checks. Returns `{intent, is_geekcat_related, language, needs_product_context, product_type, has_image_intent, is_mockup}`. Used in middleware and routing.

### Middleware Hooks
- `before_model`: enriches `product_context` from last 10 user messages
- `before_agent`: classifies intent via `IntentClassifier`
- All nodes consume the enriched `product_context` — never scan messages directly

### SSE Events (streaming)
All LLM responses stream Server-Sent Events:
| Event | Payload | When |
|---|---|---|
| `delta` | `{content: string}` | Copywriter token stream |
| `stage` | `{stage: string}` | Each graph node transition |
| `image_url` | `{url: string}` | Image generation complete |
| `done` | `{thread_id, message_id}` | Streaming complete |
| `error` | `{detail: string}` | Error occurred |

## Key Files

| File | Purpose |
|---|---|
| `backend/api/generator_service.py` | Main SSE streaming + graph orchestration |
| `backend/api/intent_classifier.py` | Intent classification |
| `backend/api/routes.py` | FastAPI route definitions |
| `backend/middleware/geekcat.py` | Middleware hooks (before_model, before_agent) |
| `backend/graph/builder.py` | Graph construction + `_entry_router` |
| `backend/graph/conditions.py` | Routing conditions |
| `backend/graph/state.py` | `AgentState` TypedDict |
| `backend/graph/nodes/copywriter.py` | Content generation node |
| `backend/graph/nodes/research.py` | Product research + context |
| `backend/graph/nodes/seo.py` | SEO metadata generation |
| `backend/graph/nodes/image_generator.py` | Image generation |
| `backend/graph/nodes/image_prompt.py` | Image prompt crafting |
| `backend/graph/nodes/publisher.py` | Publishing logic |
| `backend/rag/vectorstore.py` | ChromaDB vector store |
| `backend/prompts/` | All LLM prompt templates |
| `frontend/app/composables/useGeekCatChat.ts` | Chat composable (state, SSE, actions) |
| `frontend/app/pages/chat/[id].vue` | Main chat page |
| `frontend/server/api/` | Nitro server API routes (backend proxy) |

## Code Style

### Python
- snake_case for functions, variables, modules
- PascalCase for classes, TypedDicts
- Type hints on all function signatures
- No comments unless absolutely necessary (code should be self-documenting)
- Line length: ~100 chars
- Imports order: stdlib → third-party → local

### Vue / TypeScript
- Composition API with `<script setup lang="ts">`
- PascalCase for component filenames and imports
- camelCase for composables, functions, variables
- Shared types in `frontend/shared/types/` or `frontend/shared/schemas/`
- Props defined with `defineProps<{...}>()` or `withDefaults(defineProps<...>(), {...})`
- Template refs with `ref<T | null>(null)` typed explicitly

### General
- No emojis in code or comments
- Use `const` / `let`, never `var`
- Async/await over raw promises
- Don't commit generated files (`.output/`, `node_modules/`, `__pycache__/`)

## Testing

### Backend (pytest)
```bash
PYTHONPATH=. python -m pytest backend/tests/ -x --tb=short
# Exclude slow/API tests for quick iteration:
python -m pytest backend/tests/ --ignore=backend/tests/test_chat_api.py --ignore=backend/tests/test_copywriter_regression.py -x --tb=short
```

### Frontend (Vitest)
```bash
cd frontend && pnpm test
```

### E2E (Playwright)
```bash
cd frontend && pnpm test:e2e
# Requires: backend running on :8000 + frontend built/previewed
```

## Security Considerations
- **API keys**: `OPENROUTER_API_KEY`, `LANGSMITH_API_KEY`, `NUXT_SESSION_PASSWORD` — never log, commit, or expose
- `.env` files: listed in `.gitignore`, never committed
- **User input**: all user messages go through LLM — sanitize only at display layer
- **File uploads**: images stored under `backend/static/images/` — serve with `StaticFiles`, no directory traversal
- **Session**: frontend uses encrypted session cookies (`NUXT_SESSION_PASSWORD`, min 32 chars)
- **CORS**: restricted to `CORS_ORIGINS` env var (default: `http://localhost:3000`)

## Commit Messages
```
type(scope): concise description

- type: feat / fix / refactor / chore / docs / test / style
- scope: backend / frontend / graph / api / docker / etc.
- Present tense, imperative mood
- No period at end
```

## Pull Requests
- One logical change per PR
- Update tests for bug fixes and new features
- Verify lint + typecheck + tests pass
- Reference issue numbers when applicable

## Deployment (Docker)
```bash
# Build and start both services
docker compose up --build

# Rebuild a single service
docker compose build backend   # or frontend

# Start with data volumes (persists SQLite + ChromaDB + images)
docker compose up

# Environment: copy .env.example → .env, fill required vars
# NUXT_PUBLIC_API_BASE_URL defaults to http://backend:8000 in Docker
# NUXT_SESSION_PASSWORD is required for the frontend
```

## Environment Variables (Backend)
| Variable | Required | Default | Purpose |
|---|---|---|---|
| `OPENROUTER_API_KEY` | Yes | — | All LLM calls |
| `LLM_MODEL` | No | `openai/gpt-5-mini` | Main LLM |
| `VISION_MODEL` | No | `google/gemini-2.5-flash-image` | Image description |
| `CORS_ORIGINS` | No | `http://localhost:3000` | Allowed origins |
| `API_BASE_URL` | No | `http://localhost:8000` | Public backend URL |

## Environment Variables (Frontend)
| Variable | Required | Default | Purpose |
|---|---|---|---|
| `NUXT_PUBLIC_API_BASE_URL` | Yes | `http://localhost:8000` | Backend URL |
| `NUXT_SESSION_PASSWORD` | Yes | — | Session encryption (≥32 chars) |
| `NUXT_OAUTH_GITHUB_CLIENT_ID` | No | — | GitHub OAuth |
| `NUXT_OAUTH_GITHUB_CLIENT_SECRET` | No | — | GitHub OAuth secret |
