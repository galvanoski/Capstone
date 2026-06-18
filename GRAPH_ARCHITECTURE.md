# Graph Architecture

The LangGraph pipeline defined in `backend/graph/builder.py` consists of 6 nodes connected by conditional edges. All nodes read from and write to a shared `AgentState` (`TypedDict` in `state.py`).

---

## Nodes

| Node | File | What it does |
|---|---|---|
| **research** | `nodes/research.py:23` | Queries the RAG product catalog, meme repository, and trend insights based on the latest user message. Writes `product_skus`, `product_context`, `trend_insights`, `meme_references`. |
| **copywriter** | `nodes/copywriter.py:214` | Generates German marketing copy (hook, body, CTA, hashtags). Uses an "edit plan" system (`_infer_edit_plan`) to detect whether the request is for a new post or a revision of an existing one. Writes `draft_copy_de`, `copy_metadata`, `pending_copy`. |
| **image_prompt_generator** | `nodes/image_prompt.py:25` | Generates a Midjourney/DALL-E style prompt from the conversation context. Writes `image_prompt_result`. |
| **image_generator** | `nodes/image_generator.py:242` | Calls OpenRouter image generation models using the prompt from `image_prompt_result`. Falls back through 3 configurable models. Writes `image_url`. |
| **seo_generator** | `nodes/seo.py:42` | Generates SEO metadata: title, description, keywords, URL slug, alt text. Writes all `seo_*` fields. |
| **publisher** | `nodes/publisher.py:9` | Terminal node. Intended to publish the approved copy to social media. Currently calls `simulate_post()` which returns a fake post ID — **no real platform integration** (see below). |

---

## How Nodes Communicate

Nodes do not call each other directly. They communicate exclusively through the shared `AgentState` dictionary:

```
research ──→ writes product_skus, product_context, trend_insights, meme_references
                │
copywriter ←──── reads from state ──→ writes draft_copy_de, copy_metadata, pending_copy
                │
     [conditional router: should_generate_image]
     ├── image_generation_requested → image_generator (reads image_prompt_result, writes image_url)
     └── skip → seo_generator
                │
     [conditional router: _image_generator_router]
     ├── entry == "image_prompt_generator" → seo_generator (Flow B)
     └── otherwise → END (Flow A)
                │
seo_generator ← reads draft_copy_de, image_url, product_context → writes seo_*
                │
     [conditional router: _seo_generator_router]
     ├── Flow A (entry == copywriter):
     │   ├── approval_status == "approved" → publisher
     │   └── otherwise → END (waits for human feedback)
     └── Flow B (entry == image_prompt_generator):
         ├── run_copywriter_requested → copywriter (loop back)
         └── otherwise → END
                │
publisher → writes publication_result → END
```

### State fields used for routing

| Field | Set by | Read by |
|---|---|---|
| `_entry_node` | middleware | `_image_generator_router`, `_seo_generator_router` |
| `image_generation_requested` | middleware | `should_generate_image` |
| `run_copywriter_requested` | middleware | `_seo_generator_router` |
| `approval_status` | approve/reject endpoint | `_seo_generator_router` |
| `_current_node` | middleware | `_entry_router` (START) |

---

## Two Execution Flows

**Flow A — Social media post:**
```
START → research → copywriter → [image?] → seo → [approved?] → publisher → END
```

**Flow B — Merchandise product** (e.g. t-shirt, mug):
```
START → image_prompt → [image?] → seo → [copywriter?] → copywriter → ... → END
```

The entry router (`_entry_router`) decides which flow to take based on `state["_current_node"]`:

```python
def _entry_router(state: AgentState) -> str:
    if state.get("_current_node") == "image_prompt_generator":
        return "image_prompt_generator"  # Flow B
    return "research"                     # Flow A
```

---

## HITL Interrupt

The graph compiles with `interrupt_before=["publisher"]` (`builder.py:139`). Execution pauses just before the publisher node, waiting for human approval. The frontend can then:

- **Approve** → graph resumes to publisher
- **Reject** → copy is regenerated with feedback
- **Edit** → user edits the copy inline and resubmits

---

## Publisher Node — No Real Platform Integration

The publisher node (`nodes/publisher.py:9`) calls `simulate_post()` from `backend/graph/tools/social.py`:

```python
def simulate_post(platform: str, content: str, user_id: str) -> dict:
    post_id = str(uuid.uuid4())       # fake ID
    return {
        "success": True,
        "post_id": post_id,           # not a real post
        "published_at": timestamp,
        "simulated": True,            # explicitly a simulation
    }
```

It never connects to any actual platform. The comment at `social.py:17` says *"In production, replace this with actual API calls"* but this was never implemented.

**What is missing:** Real connectors for at least one platform:

| Platform | API | Required setup |
|---|---|---|
| Instagram / Facebook | Graph API (`POST /{ig-user-id}/media`) | OAuth tokens, business account |
| Twitter / X | API v2 (`POST /2/tweets`) | OAuth 2.0, developer account |
| LinkedIn | UGC Posts API | OAuth, organization ID |
| Shopify | REST Admin API (`POST /admin/api/products.json`) | API key + store URL |

Each connector would need:
- Per-user OAuth token storage and refresh
- Platform-specific content validation (character limits, media requirements)
- Rate limiting with exponential backoff
- Error handling and retry logic

Until these connectors exist, the publisher node is effectively a no-op terminal that marks the pipeline as "complete" without publishing anywhere.
