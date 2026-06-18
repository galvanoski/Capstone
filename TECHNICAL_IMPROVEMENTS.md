# Technical & Architectural Improvements

Potential enhancements for the Geek Cat marketing agent, ordered by estimated impact-to-effort ratio.

---

## 1. Cache Image Descriptions (High Impact, Low Effort)

**Problem:** Every time a user generates SEO or a Social Post after uploading an image, `_describe_image()` calls Gemini's vision model — even if the image was already described moments ago. Three actions (SEO + Post + Image Prompt) = 3 vision calls for the same image.

**Solution:** Store the vision description once in the thread when the image is uploaded or first generated.

```
thread.uploaded_image_url  ← already stored
thread.image_description   ← NEW: store _describe_image() result once
```

Then `_format_latest_image_context()` reads from `thread["image_description"]` instead of calling the vision model again.

**Impact:** Cuts Gemini vision API costs by ~66% for the image → SEO/Post flow. Near-zero implementation effort.

---

## 2. Eliminate Nitro Proxy Hop in Development (Medium Impact, Low Effort)

**Problem:** Every frontend API call goes `browser → Nuxt Nitro server → Python backend`. In development, this adds ~5-15ms latency per request and doubles the failure surface.

**Solution:** Make the frontend call the Python backend directly when `NODE_ENV=development`, bypassing the Nitro server route layer.

The proxy is only needed in production to inject the `user_id` from the session cookie. In dev, the user is always the same and `user_id` can be derived from a query parameter or local cookie.

**Impact:** Lower latency, simpler debugging, fewer moving parts in dev. Risk is low because the proxy routes are thin (validate UUID, inject user_id, forward stream).

---

## 3. Dedicated Image Compositing Service (High Impact, Medium Effort)

**Problem:** AI-generated mockups reinterpret the uploaded design instead of placing it exactly on the product template. Users want pixel-perfect placement.

**Solution:** A lightweight service (or lambda) that composites the uploaded design onto real product photos using Pillow.

| Product Type | Approach |
|---|---|
| T-Shirt / Hoodie | Perspective-transform the design onto a blank garment photo |
| Mug | Cylindrical warp onto a mug template |
| Sticker | Design + white border + shadow on a transparent background |

The AI model is only used for *creative* tasks (image prompts, design variations), not for mechanical mockup placement.

**Impact:** Solves the core user complaint ("the image doesn't look like my design"). Requires sourcing blank product photos.

---

## 4. Unified SSE Event Protocol & Client Library (Medium Impact, Medium Effort)

**Problem:** Each SSE generator function duplicates the same streaming/saving/suggestion logic. The frontend composable has 8 near-identical SSE consumer functions. Adding a new action requires changes in 4+ files.

**Solution:** Standardize the SSE event protocol and create shared helpers:

**Backend:**
```python
# routes.py
async def _sse_runner(thread_id, user_id, action: str, run_fn, save_fn):
    """Generic SSE runner: start → stream → image_url → done/error"""
    yield _encode_sse("start", ...)
    async for event, data in run_fn():
        yield _encode_sse(event, data)
    save_fn()
    yield _encode_sse("done", ...)
```

**Frontend:**
```typescript
// useGeekCatChat.ts
async function runAction(endpoint: string, body: object, options: {
  onDelta?: (text: string) => void,
  onImage?: (url: string) => void,
}): Promise<boolean>
```

**Impact:** Reduces boilerplate, makes adding a new action ~20 lines instead of ~150. Makes the protocol self-documenting.

---

## 5. Hybrid Relevance Check (Medium Impact, Low Effort)

**Problem:** `_is_geekcat_related()` uses ~50 lines of regex patterns + keyword lists to determine if a query is on-topic. This is fragile: "I need a cat-themed firewall poster" passes, but "cybersecurity cat logo" might not (too many irrelevant matches).

**Solution:** A two-stage approach:

1. **Fast path (regex)** — keep the current check for obvious off-topic queries (sports, cooking, politics)
2. **LLM fallback** — if the regex is uncertain (mixed signals), ask `gpt-5-mini` with a simple binary prompt: `"Is this query related to IT/cat merchandise? Answer only YES or NO."`

The LLM call is cheap (~5 tokens) and only fires on ambiguous queries.

**Impact:** More accurate topic gating with minimal cost increase. Reduces false negatives that confuse users.

---

## 6. Suggestion System with Context Awareness (Medium Impact, Medium Effort)

**Problem:** Suggestions are static per action type. After generating a mockup, the user always sees the same 3 suggestions: "Create Image Prompt", "SEO Metadata", "Create Social Media Post" — regardless of what they already have.

**Solution:** Make suggestions context-aware by checking thread state:

```
After mockup:
  if no image_prompt → show Create Image Prompt
  if no seo → show SEO Metadata
  if no social_post → show Create Social Media Post
  always → show another mockup type (if user did T-Shirt, suggest Mug)

After SEO:
  if no social_post → show Create Social Media Post
  if no image → show Create Image
```

**Impact:** Smarter UX, fewer "what do I do next?" moments. Reuses the existing `_compute_suggestions` pattern.

---

## 7. Thread-Level Image Description Cache (Low Impact, Low Effort)

**Problem:** `_format_latest_image_context()` scans all thread messages looking for the most recent `image_url`. Linear scan on every SEO/Post action.

**Solution:** Store `thread["last_image_url"]` and `thread["last_image_description"]` at the thread level, updated whenever an image is generated or uploaded.

**Impact:** O(1) lookup instead of O(n). Negligible performance gain but cleaner code.

---

## 8. Warm-Start LLM Connections (Low Impact, Low Effort)

**Problem:** Every SSE function creates a new `ChatOpenAI` instance via `_get_llm()` on every request. Each instance opens a new HTTPS connection to OpenRouter.

**Solution:** Use a module-level LRU pool of `ChatOpenAI` instances keyed by model name.

```python
_llm_pool: dict[str, ChatOpenAI] = {}

def _get_llm(model: str | None = None) -> ChatOpenAI:
    key = model or os.getenv("LLM_MODEL", "openai/gpt-5-mini")
    if key not in _llm_pool:
        _llm_pool[key] = ChatOpenAI(...)
    return _llm_pool[key]
```

**Impact:** Reuses TCP connections across requests. Marginal latency improvement (connection reuse), mainly relevant under load.

---

## 9. Structured Logging & APM Trace Propagation (Medium Impact, Medium Effort)

**Problem:** Current logging is `logger.info()` with string interpolation. There is no correlation ID across the request chain (browser → Nitro → FastAPI → LangGraph → OpenRouter). Debugging a single user request across the full stack is manual.

**Solution:** Propagate a `trace_id` (or `x-request-id`) across all layers:

- Nuxt generates a UUID per request → sends as `X-Trace-Id` header
- Nitro proxy forwards it to the backend
- FastAPI passes it to LangGraph via `config["configurable"]["trace_id"]`
- All log entries include `trace_id` via a structured logger

**Impact:** Drastically reduces debugging time. Essential for production but unnecessary in development.

---

## 10. Database: Single SQLite Writer with WAL Mode (Low Impact, Low Effort)

**Problem:** `threads.db` uses default journal mode, which can cause `database is locked` errors under concurrent writes (LangGraph checkpoint + API writes).

**Solution:** Enable WAL (Write-Ahead Logging) mode on `threads.db` at connection open.

```python
conn.execute("PRAGMA journal_mode=WAL")
conn.execute("PRAGMA synchronous=NORMAL")
```

**Impact:** Allows concurrent reads + writes with minimal overhead. WAL is production-standard for SQLite. Already used by many apps with similar write patterns.

---

## Summary Table

| # | Improvement | Impact | Effort | Risk |
|---|---|---|---|---|
| 1 | Cache image descriptions | High | Low | None |
| 2 | Bypass Nitro proxy in dev | Medium | Low | Low |
| 3 | Dedicated image compositing | High | Medium | Low |
| 4 | Unified SSE protocol | Medium | Medium | Medium |
| 5 | Hybrid relevance check | Medium | Low | Low |
| 6 | Context-aware suggestions | Medium | Medium | Low |
| 7 | Thread-level image cache | Low | Low | None |
| 8 | Warm-start LLM connections | Low | Low | None |
| 9 | Structured logging + trace IDs | Medium | Medium | Low |
| 10 | SQLite WAL mode | Low | Low | Low |
