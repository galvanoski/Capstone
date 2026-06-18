"""Generator service — all SSE streaming generators for the API."""

import asyncio
import json
import logging
import os
import re
import traceback
import uuid
from pathlib import Path
from typing import Any

from fastapi import HTTPException
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from backend.prompts._loader import load_prompt, load_prompt_with_security

from backend.logging_setup import LangSmithTraceCaptureHandler
from backend.api.intent_classifier import IntentClassifier

_DESIGN_REQUEST_RE = re.compile(
    r"(create|make|generate|erstelle|mach|generiere|crea|haz)"
    r"(\s+\w+){0,4}\s*"
    r"(t.?shirt|shirt|hoodie|mug|cups?|sticker|poster|canvas|design|mockup|image|logo|bild|"
    r"logo|diseño|visual|produkt)",
    re.IGNORECASE,
)


def _is_design_request(text: str) -> bool:
    """Check if the user is asking to create a design/product from an uploaded image."""
    lower = (text or "").strip().lower()
    if not lower:
        return False
    # Exclude content-creation requests (post, SEO, etc.) — those should
    # go through the normal copywriter/seo flow with product_context.
    if re.search(r"(post|beitrag|publicaci.n|entry|eintrag|seo)", lower):
        return False
    return bool(_DESIGN_REQUEST_RE.search(lower))

from backend.api.content_utils import (
    encode_sse, stream_chunks, utc_now_iso,
    extract_urls, fetch_url_text, html_to_text,
    md_headings_to_html, detect_language,
)
from backend.api.message_utils import (
    compute_suggestions, merge_thread_messages,
    build_thread_payload, filter_internal_user_messages,
    format_recent_conversation, derive_thread_title_from_messages,
    latest_assistant_text, _coerce_plain_assistant_content,
    normalize_thread_messages,
)
from backend.api.relevance import (
    is_geekcat_related, is_creation_request,
    IRRELEVANT_RESPONSES, NO_PRODUCT_CONTEXT_RESPONSE,
    GEEKCAT_KEYWORDS, GEEKCAT_DOMAINS,
    has_product_context, determine_evaluation_target_node,
    is_mockup_request, extract_product_type, extract_mockup_instruction,
)
from backend.api.schemas import (
    ImageGenerationRequest,
    ImagePromptRequest,
    MessageSendRequest,
    MockupRequest,
    RegenerateRequest,
    ResearchTrendsRequest,
    SEORequest,
    SocialPostRequest,
)
from backend.api.thread_store import ThreadStore
from backend.graph.nodes.image_generator import _call_openrouter_image, _describe_image
from backend.graph.nodes.seo import SEO_SYSTEM_PROMPT
from backend.middleware.geekcat import _request_analytics
from backend.tracking.rag_trace import get_rag_trace
from backend.tracking.usage import UsageTracker, UsageInfo, extract_usage_from_llm_output, extract_usage_from_chunks

logger = logging.getLogger("geekcat.api.generator_service")

IMAGE_PROMPT_SYSTEM_PROMPT = load_prompt_with_security("image_prompt")

def _usage_or_fallback(usage_dict: dict | None, default_model: str = "openai/gpt-5-mini") -> dict | None:
    """Return usage_dict if truthy (with model filled), else None."""
    if not usage_dict:
        return None
    if not usage_dict.get("model"):
        usage_dict["model"] = default_model
    return usage_dict


SOCIAL_POST_SYSTEM_PROMPT = load_prompt_with_security("social_post")


# ── Image-prompt helpers ──

_IMAGE_PROMPT_PREFIX_RE = re.compile(
    r"^\s*(?:\U0001f3a8\s*\*\*Image Prompt:\*\*\s*)?(?:\*\*Image Prompt:\*\*\s*)?",
    re.IGNORECASE,
)


def _has_existing_image_prompt(thread_dict: dict) -> bool:
    for msg in thread_dict.get("messages", []):
        if msg.get("is_image_prompt"):
            return True
    return False


def _get_latest_image_prompt_text(thread_dict: dict) -> str | None:
    for msg in reversed(thread_dict.get("messages", [])):
        if msg.get("is_image_prompt"):
            text = str(msg.get("content") or "").strip()
            text = _IMAGE_PROMPT_PREFIX_RE.sub("", text).strip()
            return text if text else None
    return None


_IMAGE_GENERATION_REQUEST_RE = re.compile(
    r"(generate|create|make|render|produce|erstellen|generieren|machen|crear|generar|hacer)"
    r"(\s+\w+){0,3}\s+(the|this|that|my|das|diese|el|la|mi)"
    r"(\s+\w+){0,3}\s*(image|picture|logo|design|bild|logo|imagen|diseño)"
    r"|(generate|create|make|render)\s+it"
    r"|(bild|logo|image)\s+(erstellen|generieren|machen)",
    re.IGNORECASE,
)


def _is_image_generation_request(text: str) -> bool:
    return bool(_IMAGE_GENERATION_REQUEST_RE.search(text))




RESEARCH_TRENDS_SYSTEM_PROMPT = load_prompt_with_security("research_trends")


class GeneratorService:
    def __init__(self, graph, middleware, memory, thread_store: ThreadStore):
        self._graph = graph
        self._middleware = middleware
        self._memory = memory
        self._thread_store = thread_store
        self._classifier = IntentClassifier()

    def _get_llm(self, model: str | None = None) -> ChatOpenAI:
        return ChatOpenAI(
            model=model or os.getenv("LLM_MODEL", "openai/gpt-5-mini"),
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY", ""),
        )

    @staticmethod
    def _with_trace_callbacks(config: dict) -> dict:
        """Attach LangSmith trace capture handler to the config."""
        config["callbacks"] = [LangSmithTraceCaptureHandler()]
        return config

    @staticmethod
    def _inject_thread_context(initial_state: dict, thread: dict) -> None:
        """Copy uploaded image context from thread into graph initial state."""
        uploaded_url = thread.get("uploaded_image_url") or ""
        if uploaded_url:
            ctx = list(initial_state.get("product_context") or [])
            ctx.append(f"Uploaded design image: {uploaded_url}")
            initial_state["product_context"] = ctx

    def _format_latest_image_context(self, thread_dict: dict) -> str:
        """Find the most recent image message and describe it for LLM context.

        Returns a string like ``Latest generated image description: ...``
        or empty string if no image found.
        """
        msg_list = thread_dict.get("messages", [])
        # Check thread-level uploaded_image_url first
        image_url = thread_dict.get("uploaded_image_url") or ""
        if not image_url:
            for msg in reversed(msg_list):
                url = msg.get("image_url") or ""
                if url:
                    image_url = str(url)
                    break
        if not image_url:
            return ""
        desc = _describe_image(image_url)
        if desc:
            return f"Latest generated image description: {desc[:600]}"
        return f"Latest generated image URL: {image_url}"

    async def _send_message_impl(self, thread_id: str, body: MessageSendRequest):
        config = {
            "configurable": {
                "thread_id": thread_id,
                "user_id": body.user_id,
            }
        }

        # ── Hook 1: before_agent ──
        initial_state = self._middleware.before_agent(
            {
                "messages": [HumanMessage(content=body.content)],
                "user_id": body.user_id,
                "thread_id": thread_id,
            },
            config,
        )

        # Propagate uploaded image context from thread into graph state
        thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {}
        self._inject_thread_context(initial_state, thread)

        # ── Central LLM intent classification ──
        intent = await self._classifier.classify(
            body.content,
            has_image=bool(thread.get("uploaded_image_url")),
        )
        if intent:
            if intent.get("intent") in ("design", "image_prompt") and thread.get("uploaded_image_url"):
                initial_state["_current_node"] = "image_prompt_generator"
                initial_state["_entry_node"] = "image_prompt_generator"
                initial_state["image_prompt_instruction"] = body.content
                initial_state["image_generation_requested"] = True
        else:
            # Fallback: keyword-based routing
            if thread.get("uploaded_image_url") and _is_design_request(body.content):
                initial_state["_current_node"] = "image_prompt_generator"
                initial_state["_entry_node"] = "image_prompt_generator"
                initial_state["image_prompt_instruction"] = body.content
                initial_state["image_generation_requested"] = True

        # ── Graph invocation ──
        try:
            result = await self._graph.ainvoke(initial_state, config=self._with_trace_callbacks(config))
        except Exception as exc:
            logger.error("graph.invoke failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"Agent execution failed: {str(exc)}")

        # Extract token usage from the last assistant message in the result
        usage_dict = None
        for msg in reversed(result.get("messages", [])):
            usage_data = extract_usage_from_llm_output(msg)
            if usage_data:
                model = getattr(msg, "response_metadata", {}).get("model", "") or ""
                ut = UsageTracker()
                ut.add(model=model, input_tokens=usage_data["input_tokens"], output_tokens=usage_data["output_tokens"])
                usage_dict = ut.to_dict()
                break
        logger.debug("_send_message_impl usage_dict=%s", usage_dict)

        # ── Hook 6: after_agent ──
        result = self._middleware.after_agent(result, config)

        # Check if paused at HITL
        state_snapshot = await self._graph.aget_state(config)
        snap_values = state_snapshot.values if state_snapshot else result

        existing_thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
            "id": thread_id,
            "user_id": body.user_id,
            "title": None,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "status": "active",
            "messages": [],
        }
        existing_thread = self._thread_store.cache_set(existing_thread)

        payload = build_thread_payload(existing_thread, snap_values)

        # Attach token usage to the last assistant message
        if usage_dict:
            for msg in reversed(payload.get("messages", [])):
                if msg.get("role") == "assistant":
                    msg["usage"] = usage_dict
                    break

        # Update in-memory thread store
        now = utc_now_iso()
        cached_thread = self._thread_store.cache_update(thread_id, {
            "messages": payload["messages"],
            "status": payload["status"],
            "title": derive_thread_title_from_messages(payload["messages"]),
            "updated_at": now,
        })
        self._thread_store.save(cached_thread)

        return {
            "title": cached_thread["title"],
            "status": payload["status"],
            "messages": payload["messages"],
            "pending_copy": payload["pending_copy"],
        }

    async def send_message_stream(self, thread_id: str, body: MessageSendRequest):
        try:
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": body.user_id,
                }
            }

            initial_state = self._middleware.before_agent(
                {
                    "messages": [HumanMessage(content=body.content)],
                    "user_id": body.user_id,
                    "thread_id": thread_id,
                },
                config,
            )

            # Detect URLs in the user message and fetch content for graph context
            urls = extract_urls(body.content)
            url_texts: list[str] = list(initial_state.get("product_context") or [])
            for url in urls:
                url_text = fetch_url_text(url)
                if url_text:
                    url_texts.append(f"[URL] {url}\n{url_text}")
            if url_texts:
                initial_state["product_context"] = url_texts

            # Load thread early so we can validate context
            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id, "user_id": body.user_id, "title": None,
                "created_at": utc_now_iso(), "updated_at": utc_now_iso(), "status": "active", "messages": [],
            }
            thread = self._thread_store.cache_set(thread)
            self._inject_thread_context(initial_state, thread)

            # ── Central LLM intent classification ──
            # Replaces 5 sequential keyword-based checks with one LLM call.
            intent = await self._classifier.classify(
                body.content,
                has_image=bool(thread.get("uploaded_image_url")),
                has_image_prompt=_has_existing_image_prompt(thread),
            )
            lang = (intent or {}).get("language", "en") if intent else detect_language(body.content)

            if intent:
                # 1. Route to image_prompt_generator when user uploads an image for design
                if intent.get("intent") in ("design", "image_prompt") and thread.get("uploaded_image_url"):
                    initial_state["_current_node"] = "image_prompt_generator"
                    initial_state["_entry_node"] = "image_prompt_generator"
                    initial_state["image_prompt_instruction"] = body.content
                    initial_state["image_generation_requested"] = True

                # 2. Reject irrelevant topics
                elif not intent.get("is_geekcat_related", True):
                    yield encode_sse("start", {"status": "active", "title": None, "pending_copy": None})
                    yield encode_sse("delta", {"text": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"])})
                    now = utc_now_iso()
                    user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.content, "created_at": now}
                    assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"]), "created_at": now}
                    thread["messages"] = list(thread.get("messages", [])) + [user_msg, assistant_msg]
                    cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread["messages"], "updated_at": now})
                    self._thread_store.save(cached_thread)
                    yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                    return

                # 3. Block content creation without product context
                elif intent.get("intent") == "content_creation" and intent.get("needs_product_context") and not url_texts:
                    yield encode_sse("start", {"status": "active", "title": None, "pending_copy": None})
                    yield encode_sse("delta", {"text": NO_PRODUCT_CONTEXT_RESPONSE.get(lang, NO_PRODUCT_CONTEXT_RESPONSE["en"])})
                    now = utc_now_iso()
                    user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.content, "created_at": now}
                    assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": NO_PRODUCT_CONTEXT_RESPONSE.get(lang, NO_PRODUCT_CONTEXT_RESPONSE["en"]), "created_at": now}
                    thread["messages"] = list(thread.get("messages", [])) + [user_msg, assistant_msg]
                    cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread["messages"], "updated_at": now})
                    self._thread_store.save(cached_thread)
                    yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                    return

                # 4. Route mockup requests to dedicated generator
                elif intent.get("is_mockup") or intent.get("intent") == "mockup":
                    product_type = intent.get("product_type") or extract_product_type(body.content, thread)
                    instruction = extract_mockup_instruction(body.content)
                    mockup_body = MockupRequest(
                        user_id=body.user_id,
                        product_type=product_type,
                        instruction=instruction,
                    )
                    async for event in self.generate_mockup(thread_id, mockup_body):
                        yield event
                    return

                # 5. Route image generation when thread has prompt and user wants rendering
                elif intent.get("intent") == "image_generation" and _has_existing_image_prompt(thread):
                    existing_prompt = _get_latest_image_prompt_text(thread)
                    if existing_prompt:
                        gen_body = ImageGenerationRequest(
                            user_id=body.user_id,
                            prompt=existing_prompt,
                        )
                        async for event in self.generate_image(thread_id, gen_body):
                            yield event
                        return

            # ── Fallback: if classifier returned None, use keyword-based checks ──
            else:
                if thread.get("uploaded_image_url") and _is_design_request(body.content):
                    initial_state["_current_node"] = "image_prompt_generator"
                    initial_state["_entry_node"] = "image_prompt_generator"
                    initial_state["image_prompt_instruction"] = body.content
                    initial_state["image_generation_requested"] = True

                combined = body.content + "\n" + "\n".join(url_texts)
                if not is_geekcat_related(combined):
                    yield encode_sse("start", {"status": "active", "title": None, "pending_copy": None})
                    yield encode_sse("delta", {"text": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"])})
                    now = utc_now_iso()
                    user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.content, "created_at": now}
                    assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"]), "created_at": now}
                    thread["messages"] = list(thread.get("messages", [])) + [user_msg, assistant_msg]
                    cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread["messages"], "updated_at": now})
                    self._thread_store.save(cached_thread)
                    yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                    return

                if is_creation_request(body.content) and not has_product_context(thread, body.content) and not url_texts:
                    yield encode_sse("start", {"status": "active", "title": None, "pending_copy": None})
                    yield encode_sse("delta", {"text": NO_PRODUCT_CONTEXT_RESPONSE.get(lang, NO_PRODUCT_CONTEXT_RESPONSE["en"])})
                    now = utc_now_iso()
                    user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.content, "created_at": now}
                    assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": NO_PRODUCT_CONTEXT_RESPONSE.get(lang, NO_PRODUCT_CONTEXT_RESPONSE["en"]), "created_at": now}
                    thread["messages"] = list(thread.get("messages", [])) + [user_msg, assistant_msg]
                    cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread["messages"], "updated_at": now})
                    self._thread_store.save(cached_thread)
                    yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                    return

                if is_mockup_request(body.content):
                    product_type = extract_product_type(body.content, thread)
                    instruction = extract_mockup_instruction(body.content)
                    mockup_body = MockupRequest(
                        user_id=body.user_id,
                        product_type=product_type,
                        instruction=instruction,
                    )
                    async for event in self.generate_mockup(thread_id, mockup_body):
                        yield event
                    return

                if _has_existing_image_prompt(thread) and _is_image_generation_request(body.content):
                    existing_prompt = _get_latest_image_prompt_text(thread)
                    if existing_prompt:
                        gen_body = ImageGenerationRequest(
                            user_id=body.user_id,
                            prompt=existing_prompt,
                        )
                        async for event in self.generate_image(thread_id, gen_body):
                            yield event
                        return

            yield encode_sse("start", {"status": "active", "title": None, "pending_copy": None})

            usage_tracker = UsageTracker()
            stream_chunks: list[Any] = []

            async for event in self._graph.astream_events(initial_state, config=self._with_trace_callbacks(config), version="v2"):
                kind = event.get("event", "")
                name = event.get("name", "")
                metadata = event.get("metadata") or {}
                node_name = str(metadata.get("langgraph_node") or "")

                if kind == "on_chat_model_stream" and name == "ChatOpenAI":
                    # Stream only the copywriter model output when node metadata is available.
                    if node_name and node_name != "copywriter":
                        continue
                    chunk = event.get("data", {}).get("chunk")
                    if chunk and hasattr(chunk, "content"):
                        stream_chunks.append(chunk)
                        token = chunk.content
                        if isinstance(token, str) and token:
                            yield encode_sse("delta", {"text": token})

                if kind == "on_chat_model_end" and name == "ChatOpenAI":
                    output = event.get("data", {}).get("output")
                    if output:
                        usage = extract_usage_from_llm_output(output)
                        if usage:
                            model = getattr(output, "response_metadata", {}).get("model", "") or ""
                            usage_tracker.add(
                                model=model,
                                input_tokens=usage.get("input_tokens", 0),
                                output_tokens=usage.get("output_tokens", 0),
                            )

            # Fallback: if no usage was tracked via on_chat_model_end events, try accumulated chunks
            if not usage_tracker._calls and stream_chunks:
                chunk_usage = extract_usage_from_chunks(stream_chunks)
                if chunk_usage:
                    model_name = "openai/gpt-5-mini"
                    u = UsageInfo(model=model_name, input_tokens=chunk_usage.get("input_tokens", 0), output_tokens=chunk_usage.get("output_tokens", 0))
                    usage_tracker.add(model=model_name, input_tokens=u.input_tokens, output_tokens=u.output_tokens)

            state_snapshot = await self._graph.aget_state(config)
            snap_values = state_snapshot.values if state_snapshot else {}

            # Capture analytics from context var before after_agent clears it
            analytics_log: list[dict] = _request_analytics.get() or []

            self._middleware.after_agent(snap_values, config)

            existing_thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id,
                "user_id": body.user_id,
                "title": None,
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
                "status": "active",
                "messages": [],
            }
            existing_thread = self._thread_store.cache_set(existing_thread)

            payload = build_thread_payload(existing_thread, snap_values)

            image_url = snap_values.get("image_url") or ""

            # Attach aggregate token usage and RAG trace to the last assistant message
            usage_dict = usage_tracker.to_dict() if usage_tracker._calls else None
            if not usage_dict:
                # Fallback: extract usage from middleware-tracked analytics log
                for entry in analytics_log:
                    if entry.get("event") == "llm_call":
                        usage_entry = entry.get("usage") or {}
                        model_name = entry.get("model", "openai/gpt-5-mini")
                        input_tokens = int(usage_entry.get("input_tokens", 0) or usage_entry.get("prompt_tokens", 0) or 0)
                        output_tokens = int(usage_entry.get("output_tokens", 0) or usage_entry.get("completion_tokens", 0) or 0)
                        usage_tracker.add(model=model_name, input_tokens=input_tokens, output_tokens=output_tokens)
                if usage_tracker._calls:
                    usage_dict = usage_tracker.to_dict()
            if not usage_dict:
                # Final fallback: extract from state messages
                for msg in reversed(snap_values.get("messages", [])):
                    usage_data = extract_usage_from_llm_output(msg)
                    if usage_data:
                        model = getattr(msg, "response_metadata", {}).get("model", "") or ""
                        usage_tracker.add(model=model, input_tokens=usage_data["input_tokens"], output_tokens=usage_data["output_tokens"])
                        usage_dict = usage_tracker.to_dict()
                        break
            # Merge middleware events (context var, before/after graph) with state-based events (inside graph nodes)
            middleware_trace = get_rag_trace()
            state_trace = snap_values.get("_rag_trace", [])
            if state_trace and middleware_trace:
                # The last middleware event is always agent_complete; keep it after graph events
                if len(middleware_trace) >= 2:
                    rag_trace_data = middleware_trace[:-1] + state_trace + middleware_trace[-1:]
                else:
                    rag_trace_data = middleware_trace + state_trace
            elif state_trace:
                rag_trace_data = state_trace
            else:
                rag_trace_data = middleware_trace
            for msg in reversed(payload.get("messages", [])):
                if msg.get("role") == "assistant":
                    msg["usage"] = _usage_or_fallback(usage_dict)
                    if rag_trace_data:
                        msg["rag_trace"] = rag_trace_data
                    if image_url:
                        msg["image_url"] = image_url
                    seo = {
                        k: snap_values.get(k)
                        for k in ("seo_title", "seo_keywords", "seo_description", "meta_description", "url_slug", "alt_text")
                        if snap_values.get(k)
                    }
                    if seo:
                        msg["seo_metadata"] = seo
                    suggestions = compute_suggestions(snap_values)
                    if suggestions:
                        msg["suggestions"] = suggestions
                    break

            if image_url:
                yield encode_sse("image_url", {"url": image_url, "message_id": ""})

            now = utc_now_iso()
            cached_thread = self._thread_store.cache_update(thread_id, {
                "messages": payload["messages"],
                "status": payload["status"],
                "title": derive_thread_title_from_messages(payload["messages"]),
                "updated_at": now,
            })
            self._thread_store.save(cached_thread)

            yield encode_sse("done", {
                "title": cached_thread["title"],
                "status": payload["status"],
                "messages": payload["messages"],
                "pending_copy": payload["pending_copy"],
            })
        except HTTPException as exc:
            yield encode_sse("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception as exc:
            logger.exception("stream send_message failed")
            yield encode_sse("error", {"detail": str(exc), "status_code": 500})

    async def generate_image(self, thread_id: str, body: ImageGenerationRequest):
        try:
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": body.user_id,
                }
            }
            clean_state = self._middleware.before_agent(
                {
                    "messages": [HumanMessage(content=body.prompt or "Generate an image")],
                    "user_id": body.user_id,
                    "thread_id": thread_id,
                    "_current_node": "image_generator",
                    "image_generation_requested": True,
                },
                config,
            )

            yield encode_sse("start", {"status": "active", "image_generation": True})

            thread_dict = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {}
            msg_list = thread_dict.get("messages", [])

            # Check for uploaded design image in thread context
            uploaded_image_url = thread_dict.get("uploaded_image_url") or ""
            if not uploaded_image_url:
                # Fall back to the last assistant message with image_url
                for msg in reversed(msg_list):
                    if msg.get("image_url"):
                        uploaded_image_url = str(msg.get("image_url") or "")
                        break

            # Use the user prompt or fall back to the last assistant text
            source_text = body.prompt
            if not source_text:
                for msg in reversed(msg_list):
                    if msg.get("role") != "assistant":
                        continue
                    text = str(msg.get("content") or "").strip()
                    if text and not text.startswith("\U0001f5bc") and not text.startswith("\U0001f50e"):
                        source_text = text[:1000]
                        break
            if not source_text:
                source_text = "a cat programmer logo"

            # If an uploaded design image exists, describe it first and use the description
            if uploaded_image_url:
                logger.info("_sse_generate_image: describing uploaded image %s", uploaded_image_url[:80])
                image_description = _describe_image(uploaded_image_url)
                logger.info("_sse_generate_image: got description (%s chars)", len(image_description))
                product_type = "design"
                if "mug" in source_text.lower():
                    product_type = "mug"
                elif "t-shirt" in source_text.lower() or "tshirt" in source_text.lower() or "shirt" in source_text.lower():
                    product_type = "t-shirt"
                elif "sticker" in source_text.lower():
                    product_type = "sticker"
                elif "hoodie" in source_text.lower():
                    product_type = "hoodie"
                if image_description:
                    source_text = (
                        f"Create a realistic product mockup showing the following design on a {product_type}. "
                        f"The design should be centered and properly scaled on the {product_type}. "
                        f"Design description: {image_description[:500]}. "
                        f"Additional instructions: {source_text}"
                    )[:2000]
                else:
                    source_text = (
                        f"Create a realistic product mockup showing the following design on a {product_type}. "
                        f"The design should be centered and properly scaled on the {product_type}. "
                        f"Additional instructions: {source_text}"
                    )[:2000]

            logger.info("_sse_generate_image: calling Riverflow with '%s'", source_text[:80])
            image_url, image_usage = _call_openrouter_image(source_text)
            logger.info("_sse_generate_image: result image_url=%s usage=%s", image_url[:60] if image_url else "None", image_usage)

            # Save to thread
            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id, "user_id": body.user_id, "title": None,
                "created_at": utc_now_iso(), "updated_at": utc_now_iso(),
                "status": "active", "messages": [],
            }
            thread = self._thread_store.cache_set(thread)
            now = utc_now_iso()

            if body.prompt and not body.source_message_id:
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.prompt, "created_at": now}
                thread["messages"] = list(thread.get("messages", [])) + [user_msg]

            msg_id = str(uuid.uuid4())
            usage_info = None
            if image_usage:
                model_used = "google/gemini-2.5-flash-image"
                input_tokens = image_usage.get("prompt_tokens", 0) or image_usage.get("input_tokens", 0) or 0
                output_tokens = image_usage.get("completion_tokens", 0) or image_usage.get("output_tokens", 0) or 0
                if input_tokens or output_tokens:
                    u = UsageInfo(model=model_used, input_tokens=int(input_tokens), output_tokens=int(output_tokens))
                    usage_info = u.to_dict()
            assistant_msg: dict[str, Any] = {
                "id": msg_id, "role": "assistant",
                "content": "",
                "created_at": now,
            }
            if image_url:
                assistant_msg["image_url"] = image_url
            assistant_msg["usage"] = _usage_or_fallback(usage_info)
            assistant_msg["suggestions"] = [
                {"action": "generate_seo", "label": "SEO Metadata", "icon": "i-lucide-search", "description": "Generate SEO title, keywords and description"},
                {"action": "create_post", "label": "Create Social Media Post", "icon": "i-lucide-megaphone", "description": "Create a marketing post for this design"},
            ]

            thread["messages"] = list(thread.get("messages", [])) + [assistant_msg]
            cached_thread = self._thread_store.cache_update(thread_id, {
                "messages": thread["messages"],
                "updated_at": now,
            })
            self._thread_store.save(cached_thread)

            yield encode_sse("image_url", {"url": image_url or "", "message_id": msg_id})
            yield encode_sse("done", {
                "title": cached_thread.get("title"),
                "status": "active",
                "messages": cached_thread.get("messages", []),
            })

        except HTTPException as exc:
            yield encode_sse("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception as exc:
            logger.exception("generate image failed")
            yield encode_sse("error", {"detail": str(exc), "status_code": 500})

    async def generate_mockup(self, thread_id: str, body: MockupRequest):
        """Generate a product mockup by describing the uploaded design and passing it to the AI image model."""
        try:
            yield encode_sse("start", {"status": "active", "image_generation": True})

            thread_dict = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {}
            msg_list = thread_dict.get("messages", [])
            uploaded_image_url = thread_dict.get("uploaded_image_url") or ""
            if not uploaded_image_url:
                for msg in reversed(msg_list):
                    if msg.get("image_url"):
                        uploaded_image_url = str(msg.get("image_url") or "")
                        break

            if not uploaded_image_url:
                yield encode_sse("error", {"detail": "No uploaded image found in thread", "status_code": 400})
                return

            product_type = body.product_type or "design"
            instruction = (body.instruction or "").strip()
            source_text = (
                f"Create a realistic product mockup showing the following design on a {product_type}. "
                f"The design should be centered and properly scaled on the {product_type}. "
                f"Keep the design EXACTLY as shown in the reference image \u2014 do not modify or reinterpret it."
            )
            if instruction:
                source_text += f" Additional instruction: {instruction}"
            source_text = source_text[:2000]

            logger.info("_sse_generate_mockup: calling OpenRouter with reference image + '%s'", source_text[:80])
            mockup_url, image_usage = _call_openrouter_image(source_text, reference_image_url=uploaded_image_url)
            logger.info("_sse_generate_mockup: result url=%s", mockup_url[:60] if mockup_url else "None")

            if not mockup_url:
                yield encode_sse("error", {"detail": "AI image generation failed", "status_code": 500})
                return

            now = utc_now_iso()
            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id, "user_id": body.user_id, "title": None,
                "created_at": now, "updated_at": now, "status": "active", "messages": [],
            }
            user_msg_content = f"Create {product_type} mockup"
            if instruction:
                user_msg_content += f" ({instruction})"
            user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": user_msg_content, "created_at": now}
            usage_info = None
            if image_usage:
                model_used = "google/gemini-2.5-flash-image"
                input_tokens = image_usage.get("prompt_tokens", 0) or image_usage.get("input_tokens", 0) or 0
                output_tokens = image_usage.get("completion_tokens", 0) or image_usage.get("output_tokens", 0) or 0
                if input_tokens or output_tokens:
                    u_ = UsageInfo(model=model_used, input_tokens=int(input_tokens), output_tokens=int(output_tokens))
                    usage_info = u_.to_dict()
            assistant_msg = {
                "id": str(uuid.uuid4()), "role": "assistant", "content": f"Here is your {product_type} mockup.",
                "image_url": mockup_url, "created_at": now,
                "usage": _usage_or_fallback(usage_info),
            }
            product_type_norm = product_type.replace("-", "").replace(" ", "").lower()
            assistant_msg["suggestions"] = [
                {"action": "generate_image_prompt", "label": "Create Image Prompt", "icon": "i-lucide-wand", "description": "Generate a product image prompt from this mockup"},
                {"action": "generate_seo", "label": "SEO Metadata", "icon": "i-lucide-search", "description": "Generate SEO title, keywords and description"},
                {"action": f"create_post_{product_type_norm}", "label": "Create Social Media Post", "icon": "i-lucide-megaphone", "description": "Create a marketing post for this product"},
            ]
            thread["messages"] = list(thread.get("messages", [])) + [user_msg, assistant_msg]
            cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread["messages"], "updated_at": now})
            self._thread_store.save(cached_thread)

            yield encode_sse("image_url", {"url": mockup_url, "message_id": assistant_msg["id"]})
            yield encode_sse("done", {
                "title": cached_thread.get("title"),
                "status": "active",
                "messages": cached_thread.get("messages", []),
            })

        except HTTPException as exc:
            yield encode_sse("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception as exc:
            logger.exception("generate mockup failed")
            yield encode_sse("error", {"detail": str(exc), "status_code": 500})

    async def generate_image_prompt(self, thread_id: str, body: ImagePromptRequest):
        try:
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": body.user_id,
                }
            }

            # Build a clean state via middleware (brand rules + LTM context only,
            # no conversation state from graph checkpoint)
            clean_state = self._middleware.before_agent(
                {
                    "messages": [HumanMessage(content=body.instruction)],
                    "user_id": body.user_id,
                    "thread_id": thread_id,
                    "_current_node": "image_prompt_generator",
                    "image_prompt_instruction": body.instruction,
                },
                config,
            )

            yield encode_sse("start", {"status": "active"})

            llm = self._get_llm()

            # Load recent conversation context from the thread record so the LLM
            # can understand references like "the generated post".
            thread_dict = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id)
            if not thread_dict:
                # Fallback: load without user_id filter (thread_id is unique)
                thread_dict = self._thread_store.load(thread_id) or {}
            msg_list = thread_dict.get("messages", [])
            recent_context = format_recent_conversation(msg_list)

            # Find last REAL assistant post (skip image prompt responses from prior attempts)
            last_assistant_text = ""
            for msg in reversed(msg_list):
                if msg.get("role") != "assistant":
                    continue
                text = _coerce_plain_assistant_content(str(msg.get("content") or "")).strip()
                if not text or text.startswith("\U0001f3a8") or text.startswith("**Image Prompt**"):
                    continue
                last_assistant_text = text
                break

            instruction = body.instruction
            if last_assistant_text:
                # Case-insensitive replacement of "the generated post" with actual content
                instruction = re.sub(
                    r"\bthe generated post\b",
                    last_assistant_text[:400],
                    instruction,
                    flags=re.IGNORECASE,
                )

            # Fetch URL content if the instruction contains a URL
            urls = extract_urls(instruction)
            url_contexts: list[str] = []
            for url in urls:
                url_text = fetch_url_text(url)
                if url_text:
                    url_contexts.append(f"Content from {url}:\n{url_text}")
            if url_contexts:
                instruction += "\n\n" + "\n\n---\n\n".join(url_contexts)

            # Include uploaded image context if available (image prompt generator)
            uploaded_image_url = thread_dict.get("uploaded_image_url") or ""
            if not uploaded_image_url:
                for msg in reversed(msg_list):
                    if msg.get("image_url"):
                        uploaded_image_url = str(msg.get("image_url") or "")
                        break
            if uploaded_image_url:
                image_desc = _describe_image(uploaded_image_url)
                if image_desc:
                    instruction += (
                        f"\n\nThe user has uploaded a design image with this description:\n"
                        f"{image_desc[:500]}\n"
                        f"Generate an image prompt based on this design."
                    )
                else:
                    instruction += (
                        f"\n\nThe user has uploaded a design image (reference: {uploaded_image_url}). "
                        f"Generate an image prompt based on this design."
                    )

            # Validate relevance
            combined_text = instruction + "\n".join(url_contexts) if url_contexts else instruction
            if not is_geekcat_related(combined_text):
                lang = detect_language(combined_text)
                yield encode_sse("delta", {"text": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"])})
                now = utc_now_iso()
                if not thread_dict.get("id"):
                    thread_dict = {"id": thread_id, "user_id": body.user_id, "title": None, "created_at": now, "updated_at": now, "status": "active", "messages": list(msg_list)}
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
                assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"]), "created_at": now}
                thread_dict["messages"] = list(thread_dict.get("messages", [])) + [user_msg, assistant_msg]
                cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread_dict["messages"], "updated_at": now})
                self._thread_store.save(cached_thread)
                yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                return

            feedback = (clean_state.get("human_feedback_image_prompt_generator") or "").strip()
            system_content = IMAGE_PROMPT_SYSTEM_PROMPT
            if feedback:
                system_content += (
                    "\n\nIMPORTANT USER FEEDBACK (previous image prompt was rejected):\n"
                    f'"{feedback}"\n'
                    "Use this feedback to improve the new prompt.\n"
                )
            if recent_context:
                system_content += (
                    "\n\nRecent conversation context (use this to resolve references "
                    "like 'the generated post' or 'my design'):\n" + recent_context
                )

            messages: list = [
                SystemMessage(content=system_content),
                HumanMessage(content=instruction),
            ]

            # Apply before_model middleware (injects brand rules, LTM context)
            messages = self._middleware.before_model(messages, clean_state)

            # Stream tokens directly from the LLM (no graph state contamination)
            result_parts: list[str] = []
            stream_chunks: list[Any] = []
            async for chunk in llm.astream(messages):
                stream_chunks.append(chunk)
                content = chunk.content if hasattr(chunk, "content") else ""
                if isinstance(content, str) and content:
                    result_parts.append(content)
                    yield encode_sse("delta", {"text": content})

            raw_result = "".join(result_parts).strip()

            # Extract usage from stream chunks
            usage_dict = None
            chunk_usage = extract_usage_from_chunks(stream_chunks)
            if chunk_usage:
                model_name = "openai/gpt-5-mini"
                u = UsageInfo(model=model_name, input_tokens=chunk_usage.get("input_tokens", 0), output_tokens=chunk_usage.get("output_tokens", 0))
                usage_dict = u.to_dict()
            if not usage_dict and stream_chunks:
                # Fallback: try last chunk's response_metadata (OpenRouter sometimes omits usage_metadata)
                last = stream_chunks[-1]
                meta = getattr(last, "response_metadata", None) or {}
                token_usage = meta.get("token_usage") or meta.get("usage")
                if token_usage and isinstance(token_usage, dict):
                    input_tokens = int(token_usage.get("prompt_tokens", 0) or token_usage.get("input_tokens", 0) or 0)
                    output_tokens = int(token_usage.get("completion_tokens", 0) or token_usage.get("output_tokens", 0) or 0)
                    if input_tokens or output_tokens:
                        u = UsageInfo(model="openai/gpt-5-mini", input_tokens=input_tokens, output_tokens=output_tokens)
                        usage_dict = u.to_dict()

            # Apply after_model middleware
            response = type("Response", (), {"content": raw_result})()
            response = self._middleware.after_model(response, clean_state)

            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id,
                "user_id": body.user_id,
                "title": None,
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
                "status": "active",
                "messages": [],
            }
            thread = self._thread_store.cache_set(thread)

            now = utc_now_iso()
            user_msg = None
            if not body.silent:
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
            msg_id = str(uuid.uuid4())
            content = f"\U0001f3a8 **Image Prompt:**\n\n{raw_result}" if raw_result else "Could not generate image prompt."
            assistant_msg = {"id": msg_id, "role": "assistant", "content": content, "created_at": now, "is_image_prompt": True}
            assistant_msg["usage"] = _usage_or_fallback(usage_dict)
            rag_trace_data = get_rag_trace()
            if rag_trace_data:
                assistant_msg["rag_trace"] = rag_trace_data
            assistant_msg["suggestions"] = [
                {"action": "generate_image", "label": "Generate Image", "icon": "i-lucide-image", "description": "Create the actual product image from this prompt"},
                {"action": "generate_seo", "label": "SEO Metadata", "icon": "i-lucide-search", "description": "Generate SEO title, keywords and description"},
                {"action": "create_post", "label": "Create Social Media Post", "icon": "i-lucide-megaphone", "description": "Create a marketing post for this product"},
            ]
            new_messages = list(thread.get("messages", []))
            if user_msg:
                new_messages.append(user_msg)
            new_messages.append(assistant_msg)
            thread["messages"] = new_messages

            cached_thread = self._thread_store.cache_update(thread_id, {
                "messages": thread["messages"],
                "updated_at": now,
            })
            self._thread_store.save(cached_thread)

            yield encode_sse("done", {
                "title": cached_thread.get("title"),
                "status": "active",
                "messages": cached_thread.get("messages", []),
                "pending_copy": cached_thread.get("pending_copy"),
            })
        except HTTPException as exc:
            yield encode_sse("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception as exc:
            logger.exception("generate image prompt failed")
            yield encode_sse("error", {"detail": str(exc), "status_code": 500})

    async def generate_seo(self, thread_id: str, body: SEORequest):
        try:
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": body.user_id,
                }
            }

            clean_state = self._middleware.before_agent(
                {
                    "messages": [HumanMessage(content=body.instruction)],
                    "user_id": body.user_id,
                    "thread_id": thread_id,
                    "_current_node": "seo_generator",
                },
                config,
            )

            yield encode_sse("start", {"status": "active"})

            llm = self._get_llm()

            # Load recent conversation context
            thread_dict = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id)
            if not thread_dict:
                thread_dict = self._thread_store.load(thread_id) or {}
            msg_list = thread_dict.get("messages", [])

            # Validate product context exists (image prompt, logo, or product link)
            if not has_product_context(thread_dict, body.instruction):
                lang = detect_language(body.instruction)
                yield encode_sse("delta", {"text": NO_PRODUCT_CONTEXT_RESPONSE.get(lang, NO_PRODUCT_CONTEXT_RESPONSE["en"])})
                now = utc_now_iso()
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
                assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": NO_PRODUCT_CONTEXT_RESPONSE.get(lang, NO_PRODUCT_CONTEXT_RESPONSE["en"]), "created_at": now}
                thread_dict["messages"] = list(msg_list) + [user_msg, assistant_msg]
                cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread_dict["messages"], "updated_at": now})
                self._thread_store.save(cached_thread)
                yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                return

            # If no explicit product type, ask which product
            if not body.product_type:
                now = utc_now_iso()
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
                assistant_msg = {
                    "id": str(uuid.uuid4()),
                    "role": "assistant",
                    "content": "F\u00fcr welchen Produkttyp m\u00f6chtest du die SEO-Metadaten erstellen?",
                    "created_at": now,
                    "suggestions": [
                        {"action": "generate_seo_tshirt", "label": "T-Shirt", "icon": "i-lucide-shirt", "description": "SEO-Metadaten f\u00fcr ein T-Shirt"},
                        {"action": "generate_seo_mug", "label": "Tasse", "icon": "i-lucide-coffee", "description": "SEO-Metadaten f\u00fcr eine Tasse"},
                        {"action": "generate_seo_sticker", "label": "Sticker", "icon": "i-lucide-tag", "description": "SEO-Metadaten f\u00fcr einen Sticker"},
                        {"action": "generate_seo_hoodie", "label": "Hoodie", "icon": "i-lucide-shirt", "description": "SEO-Metadaten f\u00fcr einen Hoodie"},
                    ],
                }
                thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                    "id": thread_id, "user_id": body.user_id, "title": None,
                    "created_at": utc_now_iso(), "updated_at": utc_now_iso(),
                    "status": "active", "messages": [],
                }
                thread = self._thread_store.cache_set(thread)
                thread["messages"] = list(thread.get("messages", [])) + [user_msg, assistant_msg]
                cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread["messages"], "updated_at": now})
                self._thread_store.save(cached_thread)
                yield encode_sse("done", {
                    "title": cached_thread.get("title"),
                    "status": "active",
                    "messages": cached_thread.get("messages", []),
                })
                return

            recent_context = format_recent_conversation(msg_list)

            # Find last assistant post or image to use as reference for SEO
            last_assistant_text = ""
            latest_image_context = self._format_latest_image_context(thread_dict)
            for msg in reversed(msg_list):
                if msg.get("role") != "assistant":
                    continue
                text = _coerce_plain_assistant_content(str(msg.get("content") or "")).strip()
                if not text or text.startswith("\U0001f3a8") or text.startswith("\U0001f50e"):
                    continue
                last_assistant_text = text
                break

            instruction = body.instruction
            if not latest_image_context and last_assistant_text:
                instruction = re.sub(
                    r"\bthe generated post\b",
                    last_assistant_text[:400],
                    instruction,
                    flags=re.IGNORECASE,
                )

            product_context = thread_dict.get("product_context", [])
            product_skus = thread_dict.get("product_skus", [])
            brand_rules = thread_dict.get("brand_rules", {})

            context_parts = []
            if body.product_type:
                context_parts.append(f"Product type: {body.product_type}")
            if product_skus:
                context_parts.append("Product SKUs: " + ", ".join(product_skus))
            if product_context:
                context_parts.append("Product context:\n" + "\n\n".join(product_context[:3]))
            if latest_image_context:
                context_parts.append(latest_image_context)
            if brand_rules:
                rules_text = "\n".join(f"- {k}: {v}" for k, v in brand_rules.items())
                context_parts.append("Brand rules:\n" + rules_text)
            if last_assistant_text and not latest_image_context:
                context_parts.append("Earlier generated marketing copy:\n" + last_assistant_text[:500])

            user_prompt = instruction
            if context_parts:
                user_prompt = f"{instruction}\n\nReference context:\n" + "\n\n".join(context_parts)

            # Fetch URL content if the instruction contains a URL
            urls = extract_urls(instruction)
            url_contexts: list[str] = []
            for url in urls:
                url_text = fetch_url_text(url)
                if url_text:
                    url_contexts.append(f"Content from {url}:\n{url_text}")
            if url_contexts:
                user_prompt += "\n\n" + "\n\n---\n\n".join(url_contexts)

            # Validate relevance
            combined_text = user_prompt + "\n".join(url_contexts) if url_contexts else user_prompt
            if not is_geekcat_related(combined_text):
                lang = detect_language(combined_text)
                yield encode_sse("delta", {"text": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"])})
                now = utc_now_iso()
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
                assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"]), "created_at": now}
                thread_dict["messages"] = list(msg_list) + [user_msg, assistant_msg]
                cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread_dict["messages"], "updated_at": now})
                self._thread_store.save(cached_thread)
                yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                return

            feedback = (clean_state.get("human_feedback_seo_generator") or "").strip()
            system_content = SEO_SYSTEM_PROMPT
            if feedback:
                system_content += (
                    "\n\nIMPORTANT USER FEEDBACK (previous SEO metadata was rejected):\n"
                    f'"{feedback}"\n'
                    "Use this feedback to improve the new SEO metadata.\n"
                )
            if recent_context:
                system_content += (
                    "\n\nRecent conversation context:\n" + recent_context
                )

            messages: list = [
                SystemMessage(content=system_content),
                HumanMessage(content=user_prompt),
            ]

            messages = self._middleware.before_model(messages, clean_state)

            result_parts: list[str] = []
            stream_chunks: list[Any] = []
            async for chunk in llm.astream(messages):
                stream_chunks.append(chunk)
                content = chunk.content if hasattr(chunk, "content") else ""
                if isinstance(content, str) and content:
                    result_parts.append(content)
                    yield encode_sse("delta", {"text": content})

            raw_result = "".join(result_parts).strip()

            usage_dict = None
            chunk_usage = extract_usage_from_chunks(stream_chunks)
            if chunk_usage:
                model_name = "openai/gpt-5-mini"
                u = UsageInfo(model=model_name, input_tokens=chunk_usage.get("input_tokens", 0), output_tokens=chunk_usage.get("output_tokens", 0))
                usage_dict = u.to_dict()

            # Parse SEO metadata from LLM output
            seo_metadata = {}
            try:
                text = raw_result.strip()
                if text.startswith("```"):
                    text = re.sub(r"^```(?:json)?\s*", "", text)
                    text = re.sub(r"\s*```$", "", text)
                payload = json.loads(text)
                desc_raw = str(payload.get("seo_description") or "")
                desc_html = md_headings_to_html(desc_raw)
                seo_metadata = {
                    "seo_title": payload.get("seo_title", ""),
                    "focus_keyword": payload.get("focus_keyword", ""),
                    "secondary_keywords": payload.get("secondary_keywords", []),
                    "meta_description": payload.get("meta_description", ""),
                    "seo_description": desc_html,
                    "url_slug": payload.get("url_slug", ""),
                    "alt_text": payload.get("alt_text", ""),
                }
            except Exception:
                logger.warning("_sse_generate_seo: failed to parse JSON from LLM output, using raw")

            # Build formatted display text
            def _fmt(val: str) -> str:
                return val.strip() if val else ""

            seo_desc_raw = seo_metadata.get("seo_description", "")
            if seo_desc_raw and ("<" in seo_desc_raw and ">" in seo_desc_raw):
                seo_desc_clean = html_to_text(seo_desc_raw)
            else:
                seo_desc_clean = seo_desc_raw

            if seo_metadata.get("seo_title"):
                parts = []
                if _fmt(seo_metadata.get("seo_title")):
                    parts.append(f"SEO Title: {seo_metadata['seo_title']}")
                if _fmt(seo_metadata.get("focus_keyword")):
                    parts.append(f"Focus Keyword: {seo_metadata['focus_keyword']}")
                if seo_metadata.get("secondary_keywords"):
                    parts.append(f"Secondary Keywords: {', '.join(seo_metadata['secondary_keywords'])}")
                if _fmt(seo_metadata.get("meta_description")):
                    parts.append(f"Meta Description: {seo_metadata['meta_description']}")
                if _fmt(seo_metadata.get("url_slug")):
                    parts.append(f"URL Slug: {seo_metadata['url_slug']}")
                if _fmt(seo_metadata.get("alt_text")):
                    parts.append(f"Alt Text: {seo_metadata['alt_text']}")
                if seo_desc_clean:
                    parts.append(f"\nDescription:\n{seo_desc_clean}")
                display_text = "\n\n".join(parts) if parts else raw_result
            else:
                display_text = raw_result
            if display_text and ("<" in display_text and ">" in display_text):
                display_text = html_to_text(display_text)
            if not display_text:
                display_text = "Could not generate SEO metadata."

            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id, "user_id": body.user_id, "title": None,
                "created_at": utc_now_iso(), "updated_at": utc_now_iso(),
                "status": "active", "messages": [],
            }
            thread = self._thread_store.cache_set(thread)

            now = utc_now_iso()
            user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
            msg_id = str(uuid.uuid4())
            assistant_msg = {
                "id": msg_id, "role": "assistant",
                "content": f"\U0001f50e SEO Metadata\n\n{display_text}",
                "created_at": now,
            }
            assistant_msg["usage"] = _usage_or_fallback(usage_dict)
            if seo_metadata.get("seo_title"):
                assistant_msg["seo_metadata"] = seo_metadata
            rag_trace_data = get_rag_trace()
            if rag_trace_data:
                assistant_msg["rag_trace"] = rag_trace_data
            assistant_msg["suggestions"] = [
                {"action": "generate_image_prompt", "label": "Create Image Prompt", "icon": "i-lucide-wand", "description": "Generate a product image prompt"},
                {"action": "generate_seo", "label": "Regenerate SEO", "icon": "i-lucide-search", "description": "Generate new SEO metadata"},
                {"action": "create_post", "label": "Create Social Media Post", "icon": "i-lucide-megaphone", "description": "Create a marketing post for SEO-optimized product"},
            ]
            thread["messages"] = list(thread.get("messages", [])) + [user_msg, assistant_msg]

            cached_thread = self._thread_store.cache_update(thread_id, {
                "messages": thread["messages"],
                "updated_at": now,
            })
            self._thread_store.save(cached_thread)

            yield encode_sse("done", {
                "title": cached_thread.get("title"),
                "status": "active",
                "messages": cached_thread.get("messages", []),
                "pending_copy": cached_thread.get("pending_copy"),
            })
        except HTTPException as exc:
            yield encode_sse("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception as exc:
            logger.exception("generate seo failed")
            yield encode_sse("error", {"detail": str(exc), "status_code": 500})

    async def generate_social_post(self, thread_id: str, body: SocialPostRequest):
        try:
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": body.user_id,
                }
            }

            clean_state = self._middleware.before_agent(
                {
                    "messages": [HumanMessage(content=body.instruction)],
                    "user_id": body.user_id,
                    "thread_id": thread_id,
                    "_current_node": "social_post_generator",
                },
                config,
            )

            yield encode_sse("start", {"status": "active"})

            thread_dict = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id)
            if not thread_dict:
                thread_dict = self._thread_store.load(thread_id) or {}
            msg_list = thread_dict.get("messages", [])
            recent_context = format_recent_conversation(msg_list)

            # Validate product context exists (image prompt, logo, or product link)
            if not has_product_context(thread_dict, body.instruction):
                lang = detect_language(body.instruction)
                yield encode_sse("delta", {"text": NO_PRODUCT_CONTEXT_RESPONSE.get(lang, NO_PRODUCT_CONTEXT_RESPONSE["en"])})
                now = utc_now_iso()
                if not thread_dict.get("id"):
                    thread_dict = {"id": thread_id, "user_id": body.user_id, "title": None, "created_at": now, "updated_at": now, "status": "active", "messages": list(msg_list)}
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
                assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": NO_PRODUCT_CONTEXT_RESPONSE.get(lang, NO_PRODUCT_CONTEXT_RESPONSE["en"]), "created_at": now}
                thread_dict["messages"] = list(thread_dict.get("messages", [])) + [user_msg, assistant_msg]
                cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread_dict["messages"], "updated_at": now})
                self._thread_store.save(cached_thread)
                yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                return

            if not body.product_type:
                # No product type specified -- ask user with suggestion cards
                now = utc_now_iso()
                user_msg_ = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
                assistant_msg_ = {
                    "id": str(uuid.uuid4()),
                    "role": "assistant",
                    "content": "F\u00fcr welchen Produkttyp m\u00f6chtest du den Social-Media-Beitrag erstellen?",
                    "created_at": now,
                    "suggestions": [
                        {"action": "create_post_tshirt", "label": "T-Shirt", "icon": "i-lucide-shirt", "description": "Social-Media-Beitrag f\u00fcr ein T-Shirt"},
                        {"action": "create_post_mug", "label": "Tasse", "icon": "i-lucide-coffee", "description": "Social-Media-Beitrag f\u00fcr eine Tasse"},
                        {"action": "create_post_sticker", "label": "Sticker", "icon": "i-lucide-tag", "description": "Social-Media-Beitrag f\u00fcr einen Sticker"},
                        {"action": "create_post_hoodie", "label": "Hoodie", "icon": "i-lucide-shirt", "description": "Social-Media-Beitrag f\u00fcr einen Hoodie"},
                    ],
                }
                thread_ = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                    "id": thread_id, "user_id": body.user_id, "title": None,
                    "created_at": utc_now_iso(), "updated_at": utc_now_iso(),
                    "status": "active", "messages": [],
                }
                thread_ = self._thread_store.cache_set(thread_)
                thread_["messages"] = list(thread_.get("messages", [])) + [user_msg_, assistant_msg_]
                cached_thread_ = self._thread_store.cache_update(thread_id, {"messages": thread_["messages"], "updated_at": now})
                self._thread_store.save(cached_thread_)
                yield encode_sse("done", {
                    "title": cached_thread_.get("title"),
                    "status": "active",
                    "messages": cached_thread_.get("messages", []),
                })
                return

            product_type = body.product_type

            # Product type selected -- generate social post
            llm = self._get_llm()

            # Find last assistant text or image for context
            latest_image_context = self._format_latest_image_context(thread_dict)
            last_assistant_text = ""
            for msg in reversed(msg_list):
                if msg.get("role") != "assistant":
                    continue
                text = _coerce_plain_assistant_content(str(msg.get("content") or "")).strip()
                if not text or text.startswith("\U0001f3a8") or text.startswith("\U0001f50e"):
                    continue
                last_assistant_text = text
                break

            instruction = body.instruction
            if not latest_image_context and last_assistant_text:
                instruction = re.sub(
                    r"\bthe generated post\b",
                    last_assistant_text[:400],
                    instruction,
                    flags=re.IGNORECASE,
                )

            # Fetch URL content if the instruction contains a URL
            urls = extract_urls(instruction)
            url_contexts: list[str] = []
            for url in urls:
                url_text = fetch_url_text(url)
                if url_text:
                    url_contexts.append(f"Content from {url}:\n{url_text}")
            if url_contexts:
                instruction += "\n\n" + "\n\n---\n\n".join(url_contexts)

            # Validate relevance
            if url_contexts:
                combined_text = instruction + "\n".join(url_contexts)
            else:
                combined_text = instruction
            if not is_geekcat_related(combined_text):
                lang = detect_language(combined_text)
                yield encode_sse("delta", {"text": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"])})
                now = utc_now_iso()
                if not thread_dict.get("id"):
                    thread_dict = {"id": thread_id, "user_id": body.user_id, "title": None, "created_at": now, "updated_at": now, "status": "active", "messages": list(msg_list)}
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
                assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"]), "created_at": now}
                thread_dict["messages"] = list(thread_dict.get("messages", [])) + [user_msg, assistant_msg]
                cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread_dict["messages"], "updated_at": now})
                self._thread_store.save(cached_thread)
                yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                return

            feedback = (clean_state.get("human_feedback_copywriter") or "").strip()
            system_content = SOCIAL_POST_SYSTEM_PROMPT
            if feedback:
                system_content += (
                    "\n\nIMPORTANT USER FEEDBACK (previous social post was rejected):\n"
                    f'"{feedback}"\n'
                    "Use this feedback to improve the new post.\n"
                )
            system_content += f"\n\nProduct type: {product_type}"
            if recent_context:
                system_content += "\n\nRecent conversation context:\n" + recent_context
            if latest_image_context:
                system_content += "\n\n" + latest_image_context
            elif last_assistant_text:
                system_content += f"\n\nReference content:\n{last_assistant_text[:500]}"

            messages: list = [
                SystemMessage(content=system_content),
                HumanMessage(content=instruction),
            ]

            messages = self._middleware.before_model(messages, clean_state)

            result_parts: list[str] = []
            stream_chunks: list[Any] = []
            async for chunk in llm.astream(messages):
                stream_chunks.append(chunk)
                content = chunk.content if hasattr(chunk, "content") else ""
                if isinstance(content, str) and content:
                    result_parts.append(content)
                    yield encode_sse("delta", {"text": content})

            raw_result = "".join(result_parts).strip()

            # Extract usage from stream chunks
            usage_dict = None
            chunk_usage = extract_usage_from_chunks(stream_chunks)
            if chunk_usage:
                model_name = "openai/gpt-5-mini"
                u = UsageInfo(model=model_name, input_tokens=chunk_usage.get("input_tokens", 0), output_tokens=chunk_usage.get("output_tokens", 0))
                usage_dict = u.to_dict()
            if not usage_dict and stream_chunks:
                last = stream_chunks[-1]
                meta = getattr(last, "response_metadata", None) or {}
                token_usage = meta.get("token_usage") or meta.get("usage")
                if token_usage and isinstance(token_usage, dict):
                    input_tokens = int(token_usage.get("prompt_tokens", 0) or token_usage.get("input_tokens", 0) or 0)
                    output_tokens = int(token_usage.get("completion_tokens", 0) or token_usage.get("output_tokens", 0) or 0)
                    if input_tokens or output_tokens:
                        u = UsageInfo(model="openai/gpt-5-mini", input_tokens=input_tokens, output_tokens=output_tokens)
                        usage_dict = u.to_dict()

            # Apply after_model middleware
            response = type("Response", (), {"content": raw_result})()
            response = self._middleware.after_model(response, clean_state)

            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id, "user_id": body.user_id, "title": None,
                "created_at": utc_now_iso(), "updated_at": utc_now_iso(),
                "status": "active", "messages": [],
            }
            thread = self._thread_store.cache_set(thread)

            now = utc_now_iso()
            assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": raw_result or f"Could not generate social media post for {product_type}.", "created_at": now}
            assistant_msg["usage"] = _usage_or_fallback(usage_dict)
            rag_trace_data = get_rag_trace()
            if rag_trace_data:
                assistant_msg["rag_trace"] = rag_trace_data
            assistant_msg["suggestions"] = [
                {"action": "generate_image_prompt", "label": "Create Image Prompt", "icon": "i-lucide-wand", "description": "Generate a product image prompt"},
                {"action": "generate_seo", "label": "SEO Metadata", "icon": "i-lucide-search", "description": "Generate SEO title, keywords and description"},
                {"action": "copy_clipboard", "label": "Copy to Clipboard", "icon": "i-lucide-copy", "description": "Copy this post to clipboard"},
            ]

            thread["messages"] = list(thread.get("messages", [])) + [assistant_msg]
            cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread["messages"], "updated_at": now})
            self._thread_store.save(cached_thread)

            yield encode_sse("done", {
                "title": cached_thread.get("title"),
                "status": "active",
                "messages": cached_thread.get("messages", []),
            })

        except HTTPException as exc:
            yield encode_sse("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception as exc:
            logger.exception("generate social post failed")
            yield encode_sse("error", {"detail": str(exc), "status_code": 500})

    async def research_trends(self, thread_id: str, body: ResearchTrendsRequest):
        try:
            config = {
                "configurable": {
                    "thread_id": thread_id,
                    "user_id": body.user_id,
                }
            }

            clean_state = self._middleware.before_agent(
                {
                    "messages": [HumanMessage(content=body.instruction)],
                    "user_id": body.user_id,
                    "thread_id": thread_id,
                    "_current_node": "research",
                },
                config,
            )

            yield encode_sse("start", {"status": "active"})

            llm = self._get_llm()

            thread_dict = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id)
            if not thread_dict:
                thread_dict = self._thread_store.load(thread_id) or {}
            msg_list = thread_dict.get("messages", [])
            recent_context = format_recent_conversation(msg_list)

            # Find last assistant text for context
            last_assistant_text = ""
            for msg in reversed(msg_list):
                if msg.get("role") != "assistant":
                    continue
                text = _coerce_plain_assistant_content(str(msg.get("content") or "")).strip()
                if text:
                    last_assistant_text = text
                    break

            instruction = body.instruction
            if last_assistant_text:
                instruction = re.sub(
                    r"\bthe generated post\b",
                    last_assistant_text[:400],
                    instruction,
                    flags=re.IGNORECASE,
                )

            # Fetch URL content if the instruction contains a URL
            urls = extract_urls(instruction)
            url_contexts: list[str] = []
            for url in urls:
                url_text = fetch_url_text(url)
                if url_text:
                    url_contexts.append(f"Content from {url}:\n{url_text}")
            if url_contexts:
                instruction += "\n\n" + "\n\n---\n\n".join(url_contexts)

            # Validate relevance
            combined_text = instruction + "\n".join(url_contexts) if url_contexts else instruction
            if not is_geekcat_related(combined_text):
                lang = detect_language(combined_text)
                yield encode_sse("delta", {"text": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"])})
                now = utc_now_iso()
                if not thread_dict.get("id"):
                    thread_dict = {"id": thread_id, "user_id": body.user_id, "title": None, "created_at": now, "updated_at": now, "status": "active", "messages": list(msg_list)}
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
                assistant_msg = {"id": str(uuid.uuid4()), "role": "assistant", "content": IRRELEVANT_RESPONSES.get(lang, IRRELEVANT_RESPONSES["en"]), "created_at": now}
                thread_dict["messages"] = list(thread_dict.get("messages", [])) + [user_msg, assistant_msg]
                cached_thread = self._thread_store.cache_update(thread_id, {"messages": thread_dict["messages"], "updated_at": now})
                self._thread_store.save(cached_thread)
                yield encode_sse("done", {"title": cached_thread.get("title"), "status": "active", "messages": cached_thread.get("messages", [])})
                return

            system_content = RESEARCH_TRENDS_SYSTEM_PROMPT
            if recent_context:
                system_content += (
                    "\n\nRecent conversation context:\n" + recent_context
                )

            messages: list = [
                SystemMessage(content=system_content),
                HumanMessage(content=instruction),
            ]
            messages = self._middleware.before_model(messages, clean_state)

            result_parts: list[str] = []
            stream_chunks: list[Any] = []
            async for chunk in llm.astream(messages):
                stream_chunks.append(chunk)
                content = chunk.content if hasattr(chunk, "content") else ""
                if isinstance(content, str) and content:
                    result_parts.append(content)
                    yield encode_sse("delta", {"text": content})

            raw_result = "".join(result_parts).strip()

            # Extract usage from stream chunks
            usage_dict = None
            chunk_usage = extract_usage_from_chunks(stream_chunks)
            if chunk_usage:
                model_name = "openai/gpt-5-mini"
                u = UsageInfo(model=model_name, input_tokens=chunk_usage.get("input_tokens", 0), output_tokens=chunk_usage.get("output_tokens", 0))
                usage_dict = u.to_dict()
            if not usage_dict and stream_chunks:
                last = stream_chunks[-1]
                meta = getattr(last, "response_metadata", None) or {}
                token_usage = meta.get("token_usage") or meta.get("usage")
                if token_usage and isinstance(token_usage, dict):
                    input_tokens = int(token_usage.get("prompt_tokens", 0) or token_usage.get("input_tokens", 0) or 0)
                    output_tokens = int(token_usage.get("completion_tokens", 0) or token_usage.get("output_tokens", 0) or 0)
                    if input_tokens or output_tokens:
                        u = UsageInfo(model="openai/gpt-5-mini", input_tokens=input_tokens, output_tokens=output_tokens)
                        usage_dict = u.to_dict()

            response = type("Response", (), {"content": raw_result})()
            response = self._middleware.after_model(response, clean_state)

            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id, "user_id": body.user_id, "title": None,
                "created_at": utc_now_iso(), "updated_at": utc_now_iso(),
                "status": "active", "messages": [],
            }
            thread = self._thread_store.cache_set(thread)

            now = utc_now_iso()
            user_msg = None
            if not body.silent:
                user_msg = {"id": str(uuid.uuid4()), "role": "user", "content": body.instruction, "created_at": now}
            msg_id = str(uuid.uuid4())
            content = raw_result or "Could not retrieve trend insights."
            assistant_msg = {"id": msg_id, "role": "assistant", "content": content, "created_at": now, "is_research_trends": True}
            assistant_msg["usage"] = _usage_or_fallback(usage_dict)
            rag_trace_data = get_rag_trace()
            if rag_trace_data:
                assistant_msg["rag_trace"] = rag_trace_data
            assistant_msg["suggestions"] = [
                {"action": "generate_image_prompt", "label": "Create Image Prompt", "icon": "i-lucide-wand", "description": "Generate a product image prompt from these insights"},
                {"action": "generate_seo", "label": "SEO Metadata", "icon": "i-lucide-search", "description": "Generate SEO title, keywords and description"},
                {"action": "create_post", "label": "Create Social Media Post", "icon": "i-lucide-megaphone", "description": "Create a marketing post using these trends"},
            ]
            new_messages = list(thread.get("messages", []))
            if user_msg:
                new_messages.append(user_msg)
            new_messages.append(assistant_msg)
            thread["messages"] = new_messages

            cached_thread = self._thread_store.cache_update(thread_id, {
                "messages": thread["messages"],
                "updated_at": now,
            })
            self._thread_store.save(cached_thread)

            yield encode_sse("done", {
                "title": cached_thread.get("title"),
                "status": "active",
                "messages": cached_thread.get("messages", []),
            })
        except HTTPException as exc:
            yield encode_sse("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception as exc:
            logger.exception("research trends failed")
            yield encode_sse("error", {"detail": str(exc), "status_code": 500})

    async def _regenerate_impl(self, thread_id: str, body: RegenerateRequest) -> dict:
        """Core regenerate logic, shared by sync and streaming endpoints."""
        config = {"configurable": {"thread_id": thread_id, "user_id": body.user_id}}
        instruction = (body.instruction or "Bitte erstelle eine neue Variante mit anderem Hook und CTA.").strip()

        initial_state = {
            "messages": [],
            "user_id": body.user_id,
            "thread_id": thread_id,
            "approval_status": None,
            "human_feedback": instruction,
            "product_skus": [],
            "trend_insights": "",
            "meme_references": [],
            "draft_copy_de": "",
            "copy_metadata": {},
            "publication_result": None,
            "seo_title": "",
            "seo_keywords": [],
            "seo_description": "",
            "meta_description": "",
            "url_slug": "",
            "alt_text": "",
            "brand_rules": {},
            "ltm_context": [],
            "_analytics_log": [],
            "_current_node": "",
        }

        if self._middleware:
            initial_state = self._middleware.before_agent(initial_state, config)

        # Classify the regenerate instruction to detect image/logo intent
        thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {}
        intent = await self._classifier.classify(
            instruction,
            has_image=bool(thread.get("uploaded_image_url")) or bool(thread.get("image_url")),
            has_image_prompt=_has_existing_image_prompt(thread),
        )
        if intent:
            is_image_intent = intent.get("intent") in ("design", "image_prompt", "image_generation")
            is_mockup_intent = intent.get("is_mockup") or intent.get("intent") == "mockup"
            if is_mockup_intent or (is_image_intent and (thread.get("uploaded_image_url") or _has_existing_image_prompt(thread))):
                initial_state["_current_node"] = "image_prompt_generator"
                initial_state["_entry_node"] = "image_prompt_generator"
                initial_state["image_prompt_instruction"] = instruction
                initial_state["image_generation_requested"] = True

        try:
            result = await self._graph.ainvoke(initial_state, config=self._with_trace_callbacks(config))
        except Exception as exc:
            logger.error("regenerate failed: %s", exc)
            raise HTTPException(status_code=500, detail=f"Regenerate failed: {str(exc)}")

        if self._middleware:
            result = self._middleware.after_agent(result, config)

        state_snapshot = await self._graph.aget_state(config)
        snap_values = state_snapshot.values if state_snapshot else result

        thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
            "id": thread_id,
            "user_id": body.user_id,
            "title": None,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
            "status": "active",
            "messages": [],
        }
        thread = self._thread_store.cache_set(thread)
        payload = build_thread_payload(thread, snap_values)

        now = utc_now_iso()
        cached_thread = self._thread_store.cache_update(thread_id, {
            "status": payload["status"],
            "messages": payload["messages"],
            "title": derive_thread_title_from_messages(payload["messages"]),
            "updated_at": now,
        })
        self._thread_store.save(cached_thread)

        return {
            "status": cached_thread["status"],
            "messages": cached_thread["messages"],
            "pending_copy": payload["pending_copy"],
            "title": cached_thread["title"],
        }

    async def regenerate_stream(self, thread_id: str, body: RegenerateRequest):
        try:
            config = {"configurable": {"thread_id": thread_id, "user_id": body.user_id}}
            instruction = (body.instruction or "Bitte erstelle eine neue Variante mit anderem Hook und CTA.").strip()

            initial_state = {
                "messages": [],
                "user_id": body.user_id,
                "thread_id": thread_id,
                "approval_status": None,
                "human_feedback": instruction,
                "product_skus": [],
                "trend_insights": "",
                "meme_references": [],
                "draft_copy_de": "",
                "copy_metadata": {},
                "publication_result": None,
                "seo_title": "",
                "seo_keywords": [],
                "seo_description": "",
                "meta_description": "",
                "url_slug": "",
                "alt_text": "",
                "brand_rules": {},
                "ltm_context": [],
                "_analytics_log": [],
                "_current_node": "",
            }

            if self._middleware:
                initial_state = self._middleware.before_agent(initial_state, config)

            # Fetch URL content from the instruction and add to graph context
            urls = extract_urls(instruction)
            url_texts: list[str] = list(initial_state.get("product_context") or [])
            for url in urls:
                url_text = fetch_url_text(url)
                if url_text:
                    url_texts.append(f"[URL] {url}\n{url_text}")
            if url_texts:
                initial_state["product_context"] = url_texts

            # Detect if the regenerate instruction is about an image/logo
            # Using the central IntentClassifier to route correctly.
            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {}
            self._inject_thread_context(initial_state, thread)
            intent = await self._classifier.classify(
                instruction,
                has_image=bool(thread.get("uploaded_image_url")) or bool(thread.get("image_url")),
                has_image_prompt=_has_existing_image_prompt(thread),
            )
            if intent:
                is_image_intent = intent.get("intent") in ("design", "image_prompt", "image_generation")
                is_mockup_intent = intent.get("is_mockup") or intent.get("intent") == "mockup"
                if is_mockup_intent:
                    logger.info("regenerate_stream: detected mockup intent, routing to image_prompt_generator")
                    initial_state["_current_node"] = "image_prompt_generator"
                    initial_state["_entry_node"] = "image_prompt_generator"
                    initial_state["image_prompt_instruction"] = instruction
                    initial_state["image_generation_requested"] = True
                elif is_image_intent and (thread.get("uploaded_image_url") or _has_existing_image_prompt(thread)):
                    logger.info("regenerate_stream: detected image intent, routing to image_prompt_generator")
                    initial_state["_current_node"] = "image_prompt_generator"
                    initial_state["_entry_node"] = "image_prompt_generator"
                    initial_state["image_prompt_instruction"] = instruction
                    initial_state["image_generation_requested"] = True

            yield encode_sse("start", {"status": "active", "title": None, "pending_copy": None})

            usage_tracker = UsageTracker()
            stream_chunks: list[Any] = []

            async for event in self._graph.astream_events(initial_state, config=self._with_trace_callbacks(config), version="v2"):
                kind = event.get("event", "")
                name = event.get("name", "")

                if kind == "on_chat_model_stream" and name == "ChatOpenAI":
                    chunk = event.get("data", {}).get("chunk")
                    if chunk and hasattr(chunk, "content"):
                        stream_chunks.append(chunk)
                        token = chunk.content
                        if isinstance(token, str) and token:
                            yield encode_sse("delta", {"text": token})

                if kind == "on_chat_model_end" and name == "ChatOpenAI":
                    output = event.get("data", {}).get("output")
                    if output:
                        usage = extract_usage_from_llm_output(output)
                        if usage:
                            model = getattr(output, "response_metadata", {}).get("model", "") or ""
                            usage_tracker.add(
                                model=model,
                                input_tokens=usage.get("input_tokens", 0),
                                output_tokens=usage.get("output_tokens", 0),
                            )

            # Fallback: if no usage was tracked via on_chat_model_end events, try accumulated chunks
            if not usage_tracker._calls and stream_chunks:
                chunk_usage = extract_usage_from_chunks(stream_chunks)
                if chunk_usage:
                    model_name = "openai/gpt-5-mini"
                    u = UsageInfo(model=model_name, input_tokens=chunk_usage.get("input_tokens", 0), output_tokens=chunk_usage.get("output_tokens", 0))
                    usage_tracker.add(model=model_name, input_tokens=u.input_tokens, output_tokens=u.output_tokens)

            state_snapshot = await self._graph.aget_state(config)
            snap_values = state_snapshot.values if state_snapshot else {}

            if self._middleware:
                snap_values = self._middleware.after_agent(snap_values, config)

            thread = self._thread_store.cache_get(thread_id) or self._thread_store.load(thread_id, body.user_id) or {
                "id": thread_id,
                "user_id": body.user_id,
                "title": None,
                "created_at": utc_now_iso(),
                "updated_at": utc_now_iso(),
                "status": "active",
                "messages": [],
            }
            thread = self._thread_store.cache_set(thread)
            payload = build_thread_payload(thread, snap_values)

            # Attach aggregate token usage and RAG trace to the last assistant message
            usage_dict = usage_tracker.to_dict() if usage_tracker._calls else None
            if not usage_dict:
                for msg in reversed(snap_values.get("messages", [])):
                    usage_data = extract_usage_from_llm_output(msg)
                    if usage_data:
                        model = getattr(msg, "response_metadata", {}).get("model", "") or ""
                        usage_tracker.add(model=model, input_tokens=usage_data["input_tokens"], output_tokens=usage_data["output_tokens"])
                        usage_dict = usage_tracker.to_dict()
                        break
            middleware_trace = get_rag_trace()
            state_trace = snap_values.get("_rag_trace", [])
            if state_trace and middleware_trace:
                if len(middleware_trace) >= 2:
                    rag_trace_data = middleware_trace[:-1] + state_trace + middleware_trace[-1:]
                else:
                    rag_trace_data = middleware_trace + state_trace
            elif state_trace:
                rag_trace_data = state_trace
            else:
                rag_trace_data = middleware_trace
            for msg in reversed(payload.get("messages", [])):
                if msg.get("role") == "assistant":
                    msg["usage"] = _usage_or_fallback(usage_dict)
                    if rag_trace_data:
                        msg["rag_trace"] = rag_trace_data
                    seo = {
                        k: snap_values.get(k)
                        for k in ("seo_title", "seo_keywords", "seo_description", "meta_description", "url_slug", "alt_text")
                        if snap_values.get(k)
                    }
                    if seo:
                        msg["seo_metadata"] = seo
                    suggestions = compute_suggestions(snap_values)
                    if suggestions:
                        msg["suggestions"] = suggestions
                    break

            now = utc_now_iso()
            cached_thread = self._thread_store.cache_update(thread_id, {
                "status": payload["status"],
                "messages": payload["messages"],
                "title": derive_thread_title_from_messages(payload["messages"]),
                "updated_at": now,
            })
            self._thread_store.save(cached_thread)

            yield encode_sse("done", {
                "title": cached_thread.get("title"),
                "status": payload["status"],
                "messages": payload["messages"],
                "pending_copy": payload["pending_copy"],
            })
        except HTTPException as exc:
            yield encode_sse("error", {"detail": exc.detail, "status_code": exc.status_code})
        except Exception as exc:
            logger.exception("stream regenerate failed")
            yield encode_sse("error", {"detail": str(exc), "status_code": 500})
