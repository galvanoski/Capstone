"""FastAPI routes — only route handlers. All logic lives in service modules."""

import logging
import traceback
import uuid
from pathlib import Path

from fastapi import APIRouter, HTTPException, UploadFile, File
from fastapi.responses import StreamingResponse

from backend.api.schemas import (
    ApprovalRequest, BrandRuleResponse, BrandRuleSaveRequest, BrandRuleSaveResponse,
    DeleteThreadResponse, DeleteMemoryResponse, ImageGenerationRequest, ImagePromptRequest,
    MockupRequest, ResearchTrendsRequest, SEORequest, SocialPostRequest,
    MemoryItem, MemoryListResponse, MessageSendRequest,
    ProductCatalogBulkLoadRequest, ProductCatalogBulkLoadResponse,
    RegenerateRequest, ThreadCreateRequest, ThreadDetailResponse,
    ThreadListItemResponse, ThreadStateResponse, ThreadActionResponse,
)
from backend.api.content_utils import utc_now_iso, extract_urls
from backend.api.message_utils import build_thread_payload, derive_thread_title_from_messages
from backend.api.generator_service import GeneratorService
from backend.api.thread_store import ThreadStore
from backend.graph.tools.rag import load_products_to_catalog
from backend.memory.manager import MemoryManager

logger = logging.getLogger("geekcat.api")
router = APIRouter(prefix="/api")

_service: GeneratorService | None = None
_memory: MemoryManager | None = None


def init_routes(graph, middleware, memory):
    global _service, _memory
    thread_store = ThreadStore()
    _service = GeneratorService(graph, middleware, memory, thread_store)
    _memory = memory


# ── Chat Threads ──

@router.get("/chat/threads", response_model=list[ThreadListItemResponse],
            summary="List threads", description="List all chat threads for a user, with optional search query.")
async def list_threads(user_id: str, q: str = ""):
    ts = _service._thread_store
    records = ts.list(user_id, q)
    if not records and ts.migrate_single_owner_to_user(user_id):
        records = ts.list(user_id, q)
    for record in records:
        cached = ts.cache_get(record["id"])
        if cached:
            record["messages"] = cached.get("messages", [])
            record["status"] = cached.get("status", record["status"])
            record["title"] = cached.get("title") or record["title"]
            record["updated_at"] = cached.get("updated_at", record["updated_at"])
        if not record.get("title") and _service and _service._graph:
            try:
                from backend.api.message_utils import _extract_state_messages
                state = await _service._graph.aget_state({"configurable": {"thread_id": record["id"]}})
                if state and state.values:
                    derived = _extract_state_messages(state.values)
                    record["messages"] = derived
                    record["title"] = derive_thread_title_from_messages(derived)
                    record["updated_at"] = utc_now_iso()
                    ts.save(record)
            except Exception:
                pass
        if not record.get("title"):
            record["title"] = "Konversation"
        cached_record = ts.cache_get(record["id"])
        if cached_record:
            ts.cache_update(record["id"], {"title": record["title"]})
    records.sort(key=lambda t: t.get("updated_at") or "", reverse=True)
    return [{"id": t["id"], "title": t["title"], "created_at": t["created_at"],
             "updated_at": t["updated_at"], "status": t["status"],
             "message_count": len(t["messages"])} for t in records]


@router.post("/chat/threads", response_model=ThreadDetailResponse,
             summary="Create thread", description="Create a new empty chat thread.")
def create_thread(body: ThreadCreateRequest):
    thread_id = str(uuid.uuid4())
    now = utc_now_iso()
    thread = {"id": thread_id, "user_id": body.user_id, "title": None,
              "created_at": now, "updated_at": now, "status": "active", "messages": []}
    ts = _service._thread_store
    ts.cache_set(thread)
    ts.save(thread)
    logger.info("create_thread: user=%s thread=%s", body.user_id, thread_id)
    return thread


def _merge_thread_response(thread: dict, payload: dict, title: str = "") -> dict:
    return {
        "id": thread["id"],
        "user_id": thread.get("user_id", ""),
        "title": title or payload.get("title", thread.get("title")),
        "created_at": thread.get("created_at", ""),
        "updated_at": thread.get("updated_at", ""),
        "status": payload.get("status", thread.get("status", "active")),
        "messages": payload.get("messages", thread.get("messages", [])),
        "pending_copy": payload.get("pending_copy"),
    }


@router.get("/chat/threads/{thread_id}", response_model=ThreadDetailResponse,
            summary="Get thread", description="Get thread detail with messages from graph checkpoint.")
async def get_thread(thread_id: str, user_id: str = ""):
    ts = _service._thread_store
    thread = ts.cache_get(thread_id) or ts.load(thread_id, user_id or None)
    if not thread and user_id and ts.migrate_single_owner_to_user(user_id):
        thread = ts.cache_get(thread_id) or ts.load(thread_id, user_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    ts.cache_set(thread)
    if _service and _service._graph:
        try:
            config = {"configurable": {"thread_id": thread_id}}
            state = await _service._graph.aget_state(config)
            if state and state.values:
                payload = build_thread_payload(thread, state.values)
                title = derive_thread_title_from_messages(payload.get("messages", []))
                cached = ts.cache_update(thread_id, {"title": title, "status": payload["status"],
                    "messages": payload["messages"], "updated_at": utc_now_iso()})
                ts.save(cached)
                payload["title"] = title
                return payload
        except Exception as exc:
            logger.warning("get_thread graph state failed for %s: %s", thread_id, exc)
    payload = build_thread_payload(thread)
    title = derive_thread_title_from_messages(payload.get("messages", []))
    ts.cache_update(thread_id, {"title": title, "user_id": thread.get("user_id", "")})
    ts.save(ts.cache_get(thread_id) or thread)
    payload["title"] = title
    return payload


@router.delete("/chat/threads/{thread_id}", response_model=DeleteThreadResponse,
               summary="Delete thread", description="Delete a thread and its checkpoint data.")
def delete_thread(thread_id: str, user_id: str):
    ts = _service._thread_store
    deleted = ts.delete(thread_id, user_id)
    if not deleted and ts.migrate_single_owner_to_user(user_id):
        deleted = ts.delete(thread_id, user_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Thread not found")
    return {"status": "deleted", "thread_id": thread_id}


# ── Messaging ──

@router.post("/chat/threads/{thread_id}/messages", response_model=ThreadActionResponse,
             summary="Send message (sync)", description="Send a message and run the full marketing pipeline.")
async def send_message(thread_id: str, body: MessageSendRequest):
    if not _service or not _service._graph or not _service._middleware:
        raise HTTPException(status_code=503, detail="Graph not initialised")
    try:
        return await _service._send_message_impl(thread_id, body)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("send_message unhandled error: %s\n%s", exc, traceback.format_exc())
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}")


@router.post("/chat/threads/{thread_id}/messages/stream",
             summary="Send message (SSE)",
             description="Send a message and stream the agent response via SSE. Events: start, delta, image_url, done, error.")
def send_message_stream(thread_id: str, body: MessageSendRequest):
    if not _service or not _service._graph or not _service._middleware:
        raise HTTPException(status_code=503, detail="Graph not initialised")
    return StreamingResponse(
        _service.send_message_stream(thread_id, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# ── Standalone SSE Actions ──

@router.post("/chat/threads/{thread_id}/image-prompt/stream",
             summary="Generate image prompt",
             description="Generate a Midjourney/DALL-E style image prompt from conversation context.")
def generate_image_prompt_stream(thread_id: str, body: ImagePromptRequest):
    return StreamingResponse(
        _service.generate_image_prompt(thread_id, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/chat/threads/{thread_id}/seo/stream",
             summary="Generate SEO metadata",
             description="Generate SEO title, keywords, description, and URL slug.")
def generate_seo_stream(thread_id: str, body: SEORequest):
    return StreamingResponse(
        _service.generate_seo(thread_id, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/chat/threads/{thread_id}/image/stream",
             summary="Generate AI image",
             description="Generate a product image. Uploaded design image is passed as visual reference.")
def generate_image_stream(thread_id: str, body: ImageGenerationRequest):
    return StreamingResponse(
        _service.generate_image(thread_id, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/chat/threads/{thread_id}/mockup/stream",
             summary="Generate product mockup",
             description="Generate a product mockup (t-shirt, mug, sticker, hoodie) with the uploaded design as reference.")
def generate_mockup_stream(thread_id: str, body: MockupRequest):
    return StreamingResponse(
        _service.generate_mockup(thread_id, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/chat/threads/{thread_id}/social-post/stream",
             summary="Generate social post",
             description="Generate a marketing social media post for a product.")
def generate_social_post_stream(thread_id: str, body: SocialPostRequest):
    return StreamingResponse(
        _service.generate_social_post(thread_id, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


@router.post("/chat/threads/{thread_id}/research-trends/stream",
             summary="Research trends",
             description="Search the web for trending topics related to the instruction.")
def research_trends_stream(thread_id: str, body: ResearchTrendsRequest):
    return StreamingResponse(
        _service.research_trends(thread_id, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# ── File Upload ──

_ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".gif", ".webp"}


@router.post("/chat/threads/{thread_id}/upload-image",
             summary="Upload image",
             description="Upload a product image or logo (jpg, png, gif, webp). Stores URL on thread and returns suggestion chips.")
async def upload_thread_image(thread_id: str, user_id: str = "", file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided")
    ext = Path(file.filename).suffix.lower()
    if ext not in _ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400,
            detail=f"Unsupported image format '{ext}'. Allowed: {', '.join(sorted(_ALLOWED_IMAGE_EXTENSIONS))}")
    images_dir = Path(__file__).resolve().parent.parent / "static" / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    filename = f"{uuid.uuid4().hex}{ext}"
    filepath = images_dir / filename
    content = await file.read()
    filepath.write_bytes(content)
    import os
    api_base = os.environ.get("API_BASE_URL", "http://localhost:8000")
    image_url = f"{api_base}/static/images/{filename}"
    ts = _service._thread_store
    thread = ts.cache_get(thread_id) or ts.load(thread_id, user_id or None) or {
        "id": thread_id, "user_id": user_id, "title": None,
        "created_at": utc_now_iso(), "updated_at": utc_now_iso(),
        "status": "active", "messages": [],
    }
    thread = ts.cache_set(thread)
    thread["uploaded_image_url"] = image_url
    product_context = list(thread.get("product_context") or [])
    product_context.append(f"Uploaded design image: {image_url}")
    thread["product_context"] = product_context
    ts.cache_update(thread_id, {"uploaded_image_url": image_url, "product_context": product_context,
                                 "updated_at": utc_now_iso()})
    ts.save(ts.cache_get(thread_id))
    suggestions = [
        {"action": "generate_image_prompt", "label": "Create Image Prompt", "icon": "i-lucide-wand",
         "description": "Generate a product image prompt from this image"},
        {"action": "create_mockup_tshirt", "label": "T-Shirt Mockup", "icon": "i-lucide-shirt",
         "description": "Create a t-shirt mockup with this design"},
        {"action": "create_mockup_mug", "label": "Mug Mockup", "icon": "i-lucide-coffee",
         "description": "Create a mug mockup with this design"},
        {"action": "create_mockup_sticker", "label": "Sticker Mockup", "icon": "i-lucide-tag",
         "description": "Create a sticker mockup with this design"},
        {"action": "create_mockup_hoodie", "label": "Hoodie Mockup", "icon": "i-lucide-shirt",
         "description": "Create a hoodie mockup with this design"},
        {"action": "generate_seo", "label": "SEO Metadata", "icon": "i-lucide-search",
         "description": "Generate SEO title, keywords and description"},
        {"action": "create_post", "label": "Create Social Media Post", "icon": "i-lucide-megaphone",
         "description": "Create a marketing post for this image"},
    ]
    return {"image_url": image_url, "thread_id": thread_id, "status": "active", "suggestions": suggestions}


# ── Thread State ──

@router.get("/chat/threads/{thread_id}/state", response_model=ThreadStateResponse,
            summary="Get thread state", description="Poll the current graph checkpoint state, including HITL pending status.")
async def get_thread_state(thread_id: str, user_id: str = ""):
    if not _service or not _service._graph:
        raise HTTPException(status_code=503, detail="Graph not initialised")
    config = {"configurable": {"thread_id": thread_id}}
    try:
        state = await _service._graph.aget_state(config)
    except Exception:
        raise HTTPException(status_code=404, detail="Thread not found")
    ts = _service._thread_store
    thread = ts.cache_get(thread_id) or ts.load(thread_id, user_id or None) or {
        "id": thread_id, "user_id": user_id or "", "title": None,
        "created_at": utc_now_iso(), "updated_at": utc_now_iso(),
        "status": "active", "messages": [],
    }
    payload = build_thread_payload(thread, state.values or {})
    return {"status": payload["status"], "messages": payload["messages"],
            "pending_copy": payload.get("pending_copy")}


# ── Approval / Feedback ──

@router.post("/chat/threads/{thread_id}/approve", response_model=ThreadActionResponse,
             summary="Approve copy", description="Save thumbs-up evaluation as a retrievable LTM entry.")
async def approve_copy(thread_id: str, body: ApprovalRequest):
    ts = _service._thread_store
    thread = ts.cache_get(thread_id) or ts.load(thread_id, body.user_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    messages = list(thread.get("messages", []))
    if body.message_id:
        for msg in messages:
            if msg.get("id") == body.message_id:
                msg["rating"] = "up"
                break
    else:
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                msg["rating"] = "up"
                break
    copy_text = (body.edited_copy or "").strip()
    if not copy_text and messages:
        last = [m for m in messages if m.get("role") == "assistant"]
        if last:
            copy_text = last[-1].get("content", "").strip()
    if _memory:
        try:
            coll = _memory.ltm.vector_store.get_user_collection(body.user_id)
            existing = coll.get(where={"type": "user_evaluation", "thread_id": thread_id})
            if existing and existing.get("ids"):
                for doc_id in existing["ids"]:
                    _memory.ltm.delete(body.user_id, doc_id)
        except Exception:
            logger.warning("approve: failed to clear prior evaluations", exc_info=True)
        from backend.api.relevance import determine_evaluation_target_node
        target_node = determine_evaluation_target_node(messages)
        _memory.ltm.save(body.user_id, f"Positive Bewertung: {copy_text or 'thumbs_up'}", {
            "type": "user_evaluation", "thread_id": thread_id, "rating": "up",
            "target_node": target_node})
        _memory.save_analytics(body.user_id, "human_feedback", {
            "thread_id": thread_id, "rating": "up",
            "feedback": body.feedback or "thumbs_up", "edited": bool(body.edited_copy or body.edited_parts)})
    cached = ts.cache_update(thread_id, {"messages": messages, "status": "active", "updated_at": utc_now_iso()})
    ts.save(cached)
    return {"status": "active", "messages": cached.get("messages", []),
            "pending_copy": cached.get("pending_copy")}


@router.post("/chat/threads/{thread_id}/reject", response_model=ThreadActionResponse,
             summary="Reject copy", description="Save thumbs-down evaluation as a retrievable LTM entry.")
async def reject_copy(thread_id: str, body: ApprovalRequest):
    ts = _service._thread_store
    thread = ts.cache_get(thread_id) or ts.load(thread_id, body.user_id)
    if not thread:
        raise HTTPException(status_code=404, detail="Thread not found")
    messages = list(thread.get("messages", []))
    if body.message_id:
        for msg in messages:
            if msg.get("id") == body.message_id:
                msg["rating"] = "down"
                break
    else:
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                msg["rating"] = "down"
                break
    if _memory:
        try:
            coll = _memory.ltm.vector_store.get_user_collection(body.user_id)
            existing = coll.get(where={"type": "user_evaluation", "thread_id": thread_id})
            if existing and existing.get("ids"):
                for doc_id in existing["ids"]:
                    _memory.ltm.delete(body.user_id, doc_id)
        except Exception:
            logger.warning("reject: failed to clear prior evaluations", exc_info=True)
        copy_text = (body.feedback or "").strip()
        if not copy_text:
            last = [m for m in (thread.get("messages", [])) if m.get("role") == "assistant"]
            if last:
                copy_text = last[-1].get("content", "").strip()
        from backend.api.relevance import determine_evaluation_target_node
        target_node = determine_evaluation_target_node(messages)
        _memory.ltm.save(body.user_id, f"Negative Bewertung: {copy_text or 'thumbs_down'}", {
            "type": "user_evaluation", "thread_id": thread_id, "rating": "down",
            "target_node": target_node})
        _memory.save_analytics(body.user_id, "human_feedback", {
            "thread_id": thread_id, "rating": "down", "feedback": body.feedback or "thumbs_down"})
    cached = ts.cache_update(thread_id, {"messages": messages, "status": "active", "updated_at": utc_now_iso()})
    ts.save(cached)
    return {"status": "active", "messages": cached.get("messages", []),
            "pending_copy": cached.get("pending_copy")}


@router.post("/chat/threads/{thread_id}/regenerate", response_model=ThreadActionResponse,
             summary="Regenerate copy", description="Re-run copywriter from latest thread context with optional user instruction.")
async def regenerate_copy(thread_id: str, body: RegenerateRequest):
    if not _service or not _service._graph:
        raise HTTPException(status_code=503, detail="Graph not initialised")
    return await _service._regenerate_impl(thread_id, body)


@router.post("/chat/threads/{thread_id}/regenerate/stream",
             summary="Regenerate copy (SSE)",
             description="Re-run copywriter and stream the result. Events: start, delta, done, error.")
def regenerate_copy_stream(thread_id: str, body: RegenerateRequest):
    if not _service or not _service._graph or not _service._middleware:
        raise HTTPException(status_code=503, detail="Graph not initialised")
    return StreamingResponse(
        _service.regenerate_stream(thread_id, body),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive"},
    )


# ── Long-Term Memory ──

@router.get("/memory/{user_id}", response_model=MemoryListResponse,
            summary="List memories", description="List all long-term memories for a user.")
def list_memories(user_id: str):
    if not _memory:
        raise HTTPException(status_code=503, detail="Memory not initialised")
    items = _memory.list_memories(user_id)
    return MemoryListResponse(user_id=user_id, total=len(items),
                              items=[MemoryItem(id=m["id"], text=m["text"]) for m in items])


@router.delete("/memory/{user_id}/{doc_id}", response_model=DeleteMemoryResponse,
               summary="Delete memory", description="Delete a specific long-term memory by document ID.")
def delete_memory(user_id: str, doc_id: str):
    if not _memory:
        raise HTTPException(status_code=503, detail="Memory not initialised")
    _memory.delete_memory(user_id, doc_id)
    return {"status": "deleted", "doc_id": doc_id}


@router.get("/memory/{user_id}/brand-rules", response_model=BrandRuleResponse,
            summary="Get brand rules", description="Get all brand style rules for a user.")
def get_brand_rules(user_id: str):
    if not _memory:
        raise HTTPException(status_code=503, detail="Memory not initialised")
    rules = _memory.get_brand_rules(user_id)
    return {"rules": rules}


@router.post("/memory/{user_id}/brand-rules", response_model=BrandRuleSaveResponse,
             summary="Save brand rule", description="Save or update a brand style rule (e.g. tone, voice, color palette).")
def save_brand_rule(user_id: str, body: BrandRuleSaveRequest):
    if not _memory:
        raise HTTPException(status_code=503, detail="Memory not initialised")
    _memory.save_brand_rule(user_id, body.key, body.value)
    return {"status": "saved", "key": body.key}


# ── Product Catalog ──

@router.post("/catalog/products/bulk", response_model=ProductCatalogBulkLoadResponse,
             summary="Bulk load products", description="Bulk load product documents into the global product catalog vector store.")
def bulk_load_product_catalog(body: ProductCatalogBulkLoadRequest):
    if not body.items:
        return {"loaded": 0}
    items = [{"id": item.id, "text": item.text, "metadata": item.metadata} for item in body.items]
    loaded = load_products_to_catalog(items)
    return {"loaded": loaded}
