"""Message formatting, transformation, merging, and thread payload building."""

import json
import re

from backend.api.content_utils import utc_now_iso

_SEO_TEMPLATE_TOP = "🔍 **SEO Metadata**\n\n**SEO Titel / Title:**\n"
_SEO_TEMPLATE_BOTTOM = "\n\n**Meta Description:**\n"
_SEO_KEYWORDS_LABEL = "\n\n**Keywords:**\n"
_SEO_SLUG_LABEL = "\n\n**URL Slug:**\n"
_SEO_ALT_LABEL = "\n\n**Alt-Text:**\n"


_INTERNAL_PREFIXES = (
    "bitte regeneriere den copy",
    "bitte ueberarbeite den copy",
    "regenerate new copy",
    "rewrite your answer",
    "create a different answer",
    "i did not like your answer",
)

_TITLE_PREFIXES = (
    "necesito ", "quiero ", "genera ", "genera un ", "genera una ", "crea ",
    "haz ", "escribe ", "promote ", "erstelle ", "schreib ", "write ", "create ",
)


def _message_signature(message: dict) -> tuple[str, str]:
    return (str(message.get("role") or ""), str(message.get("content") or "").strip())


def _is_internal_user_message(text: str) -> bool:
    normalized = (text or "").strip().lower()
    return bool(normalized and any(normalized.startswith(p) for p in _INTERNAL_PREFIXES))


def filter_internal_user_messages(messages: list[dict]) -> list[dict]:
    filtered: list[dict] = []
    for message in messages or []:
        if (message.get("role") or "") != "user":
            filtered.append(message)
            continue
        content = str(message.get("content") or "").strip().lower()
        if any(content.startswith(p) for p in _INTERNAL_PREFIXES):
            continue
        filtered.append(message)
    return filtered


def _coerce_plain_assistant_content(text: str) -> str:
    raw = (text or "").strip()
    if not raw:
        return raw
    candidate = raw
    if candidate.startswith("```"):
        candidate = re.sub(r"^```(?:json)?\s*", "", candidate)
        candidate = re.sub(r"\s*```$", "", candidate)
    payload = None
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            payload = parsed
    except Exception:
        match = re.search(r"\{[\s\S]*\}", candidate)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, dict):
                    payload = parsed
            except Exception:
                payload = None
    if not payload:
        return raw
    hook = str(payload.get("hook") or "").strip()
    body = str(payload.get("body") or "").strip()
    cta = str(payload.get("cta") or "").strip()
    hashtags_raw = payload.get("hashtags") or []
    hashtags = " ".join([h if str(h).startswith("#") else f"#{h}" for h in hashtags_raw if str(h).strip()]).strip()
    blocks = [s for s in [hook, body, cta, hashtags] if s]
    return "\n\n".join(blocks) if blocks else raw


def _strip_leading_user_echo(text: str, messages: list[dict]) -> str:
    content = (text or "").strip()
    if not content:
        return content
    user_prompts: list[str] = []
    for message in messages or []:
        if (message.get("role") or "") != "user":
            continue
        candidate = str(message.get("content") or "").strip()
        if candidate:
            user_prompts.append(candidate)
    if not user_prompts:
        return content
    lines = [line.rstrip() for line in content.splitlines()]
    if not lines:
        return content
    first = lines[0].strip().lstrip("-•* ").strip()
    first_lower = first.lower()
    for prompt in user_prompts:
        prompt_lower = prompt.lower()
        if first_lower == prompt_lower or first_lower.startswith(prompt_lower + ":"):
            cleaned = "\n".join(lines[1:]).strip()
            return cleaned or content
    return content


def normalize_thread_messages(messages: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for message in messages or []:
        item = dict(message)
        role = str(item.get("role") or "")
        if role == "assistant":
            item["content"] = _coerce_plain_assistant_content(str(item.get("content") or ""))
            item["content"] = _strip_leading_user_echo(str(item.get("content") or ""), normalized)
        if normalized and _message_signature(normalized[-1]) == _message_signature(item):
            continue
        normalized.append(item)
    for idx, message in enumerate(normalized):
        message["id"] = str(idx)
    return normalized


def compose_copy_from_parts(parts: dict[str, str], hashtags: list[str] | None = None) -> str:
    hook = (parts.get("hook") or "").strip()
    body = (parts.get("body") or "").strip()
    cta = (parts.get("cta") or "").strip()
    blocks = [s for s in [hook, body, cta] if s]
    hashtags_line = " ".join([h if str(h).startswith("#") else f"#{h}" for h in (hashtags or [])]).strip()
    if hashtags_line:
        blocks.append(hashtags_line)
    return "\n\n".join(blocks)


def sanitize_title_seed(text: str) -> str:
    cleaned = " ".join((text or "").strip().split())
    if not cleaned:
        return ""
    lower = cleaned.lower()
    for prefix in _TITLE_PREFIXES:
        if lower.startswith(prefix):
            cleaned = cleaned[len(prefix):].strip()
            break
    cleaned = cleaned.strip(" .,:;-")
    return cleaned[:1].upper() + cleaned[1:] if cleaned else ""


def derive_thread_title_from_messages(messages: list[dict], max_len: int = 72) -> str:
    user_texts: list[str] = []
    for msg in messages or []:
        if msg.get("role") != "user":
            continue
        content = sanitize_title_seed(str(msg.get("content") or ""))
        if content:
            user_texts.append(content)
    if not user_texts:
        return "Konversation"
    first = user_texts[0]
    last = user_texts[-1]
    base = first if first.lower() == last.lower() else f"{first} | {last}"
    if len(base) <= max_len:
        return base
    return base[:max_len - 1].rstrip() + "..."


def _format_seo_text(state: dict) -> str:
    parts = []
    seo_title = (state.get("seo_title") or "").strip()
    if seo_title:
        parts.append(f"{_SEO_TEMPLATE_TOP}{seo_title}")
    keywords = state.get("seo_keywords", [])
    if isinstance(keywords, list) and keywords:
        parts.append(f"{_SEO_KEYWORDS_LABEL}{', '.join(keywords)}")
    desc = (state.get("seo_description") or "").strip()
    if desc:
        parts.append(f"{_SEO_TEMPLATE_BOTTOM}{desc}")
    slug = (state.get("url_slug") or "").strip()
    if slug:
        parts.append(f"{_SEO_SLUG_LABEL}{slug}")
    alt = (state.get("alt_text") or "").strip()
    if alt:
        parts.append(f"{_SEO_ALT_LABEL}{alt}")
    return "\n".join(parts)


def extract_sources(state_values: dict) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    seen: set[str] = set()
    metadata_sources = (state_values.get("copy_metadata") or {}).get("sources") or []
    for source in metadata_sources:
        if not isinstance(source, dict):
            continue
        label = str(source.get("label") or "Quelle").strip()
        url = str(source.get("url") or "").strip()
        key = f"{label}|{url}"
        if key in seen:
            continue
        seen.add(key)
        sources.append({"label": label, "url": url, "type": str(source.get("type") or "reference")})
    for context_line in state_values.get("product_context", []) or []:
        if not isinstance(context_line, str):
            continue
        name = ""
        sku = ""
        for segment in context_line.split("|"):
            seg = segment.strip()
            if seg.startswith("NAME="):
                name = seg.split("=", 1)[1].strip()
            elif seg.startswith("SKU="):
                sku = seg.split("=", 1)[1].strip()
        if not name and not sku:
            continue
        label = name or sku
        source = {"label": label, "url": "", "type": "product"}
        key = f"{source['label']}|{source['url']}"
        if key in seen:
            continue
        seen.add(key)
        sources.append(source)
    for source in sources:
        if not source.get("url") and source.get("type") == "product":
            source["url"] = "https://thegeekcat.de"
    return sources[:6]


def _extract_state_messages(state_values: dict) -> list[dict]:
    msgs: list[dict] = []
    for i, m in enumerate(state_values.get("messages", [])):
        msg_type = getattr(m, "type", "")
        if msg_type == "tool":
            continue
        role = "user" if msg_type in ("human", "user") else "assistant"
        content = m.content if isinstance(m.content, str) else str(m.content)
        if role == "user" and _is_internal_user_message(content):
            continue
        msgs.append({"id": str(i), "role": role, "content": content, "created_at": utc_now_iso()})
    image_prompt = (state_values.get("image_prompt_result") or "").strip()
    if image_prompt and not any(m.get("role") == "assistant" for m in msgs):
        msgs.append({"id": str(len(msgs)), "role": "assistant", "content": image_prompt,
                      "created_at": utc_now_iso(), "is_image_prompt": True})
    image_url = state_values.get("image_url") or ""
    if image_url:
        for msg in reversed(msgs):
            if msg.get("role") == "assistant":
                msg["image_url"] = image_url
                break
    return msgs


def merge_thread_messages(existing: list[dict], extracted: list[dict]) -> list[dict]:
    if not existing:
        return list(extracted)
    if not extracted:
        return list(existing)
    max_overlap = min(len(existing), len(extracted))
    overlap = 0
    for size in range(max_overlap, 0, -1):
        existing_tail = [_message_signature(m) for m in existing[-size:]]
        extracted_head = [_message_signature(m) for m in extracted[:size]]
        if existing_tail == extracted_head:
            overlap = size
            break
    if overlap > 0:
        return [*existing, *extracted[overlap:]]
    existing_sigs = [_message_signature(m) for m in existing]
    extracted_sigs = [_message_signature(m) for m in extracted]
    max_window = min(len(existing_sigs), len(extracted_sigs))
    for size in range(max_window, 0, -1):
        target = extracted_sigs[:size]
        for start in range(0, len(existing_sigs) - size + 1):
            if existing_sigs[start:start + size] == target:
                if size == len(extracted_sigs):
                    return list(existing)
                return [*existing, *extracted[size:]]
    merged = list(existing)
    seen_sigs = set(existing_sigs)
    last_sig = existing_sigs[-1] if existing_sigs else None
    for message in extracted:
        sig = _message_signature(message)
        if sig == last_sig:
            continue
        if sig in seen_sigs:
            continue
        merged.append(message)
        seen_sigs.add(sig)
        last_sig = sig
    return merged


def format_recent_conversation(messages: list[dict], max_pairs: int = 3) -> str:
    pairs: list[str] = []
    for msg in reversed(messages):
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "assistant":
            label = "Assistant"
            content = _coerce_plain_assistant_content(content)
        elif role == "user":
            label = "User"
        else:
            continue
        pairs.append(f"{label}: {content}")
        if len(pairs) >= max_pairs * 2:
            break
    return "\n\n".join(reversed(pairs))


def _build_seo_display_text(state: dict) -> str:
    """Build display text for SEO from graph state fields."""
    parts = []
    title = (state.get("seo_title") or "").strip()
    if title:
        parts.append(f"🔍 **SEO Metadata**\n\n**SEO Titel / Title:**\n{title}")
    keywords = state.get("seo_keywords", [])
    if keywords and isinstance(keywords, list):
        parts.append(f"\n\n**Keywords:**\n{', '.join(keywords)}")
    desc = (state.get("seo_description") or "").strip()
    if desc:
        parts.append(f"\n\n**Meta Description:**\n{desc}")
    slug = (state.get("url_slug") or "").strip()
    if slug:
        parts.append(f"\n\n**URL Slug:**\n{slug}")
    alt = (state.get("alt_text") or "").strip()
    if alt:
        parts.append(f"\n\n**Alt-Text:**\n{alt}")
    return "\n".join(parts)


def compute_suggestions(state: dict) -> list[dict]:
    suggestions: list[dict] = []
    draft = (state.get("draft_copy_de") or "").strip()
    image_prompt = (state.get("image_prompt_result") or "").strip()
    image_url = (state.get("image_url") or "").strip()
    seo_title = (state.get("seo_title") or "").strip()
    product_skus = state.get("product_skus", [])
    has_draft = bool(draft)
    has_image_prompt = bool(image_prompt)
    has_image = bool(image_url)
    has_seo = bool(seo_title)
    has_product = bool(product_skus)

    if has_draft:
        if not has_image_prompt:
            suggestions.append({"action": "generate_image_prompt", "label": "Create Image Prompt",
                                "icon": "i-lucide-wand", "description": "Generate a product image prompt from this copy"})
        if not has_seo:
            suggestions.append({"action": "generate_seo", "label": "SEO Metadata",
                                "icon": "i-lucide-search", "description": "Generate SEO title, keywords and description"})
        suggestions.append({"action": "research_trends", "label": "Research Trends",
                            "icon": "i-lucide-trending-up", "description": "Find trending topics for this product"})

    if has_image_prompt and not has_image:
        suggestions.append({"action": "generate_image", "label": "Generate Image",
                            "icon": "i-lucide-image", "description": "Create the actual product image"})
        if not has_seo:
            suggestions.append({"action": "generate_seo", "label": "SEO Metadata",
                                "icon": "i-lucide-search", "description": "Generate SEO title, keywords and description"})
        if not has_draft:
            suggestions.append({"action": "create_post", "label": "Create Social Media Post",
                                "icon": "i-lucide-megaphone", "description": "Create a marketing post for this design"})

    if has_image:
        if not has_seo:
            suggestions.append({"action": "generate_seo", "label": "SEO Metadata",
                                "icon": "i-lucide-search", "description": "Optimize for search engines"})
        if not has_draft:
            suggestions.append({"action": "create_post", "label": "Create Social Media Post",
                                "icon": "i-lucide-megaphone", "description": "Create a marketing post about this design"})

    if has_seo and not has_draft and not has_image_prompt:
        suggestions.append({"action": "generate_image_prompt", "label": "Create Image Prompt",
                            "icon": "i-lucide-wand", "description": "Create a product image prompt"})
        suggestions.append({"action": "create_post", "label": "Create Social Media Post",
                            "icon": "i-lucide-megaphone", "description": "Create a marketing post for SEO-optimized product"})

    if has_product and not has_draft:
        suggestions.append({"action": "create_post", "label": "Create Social Media Post",
                            "icon": "i-lucide-megaphone", "description": "Create a marketing post for these products"})
    return suggestions


def build_thread_payload(thread: dict, state_values: dict | None = None) -> dict:
    values = state_values or {}
    draft_copy = values.get("draft_copy_de") or ""
    approval_status = values.get("approval_status")
    metadata = values.get("copy_metadata") or {}
    status = thread.get("status", "active")
    if approval_status == "approved":
        status = "published"
    elif draft_copy and approval_status != "approved":
        status = "awaiting_approval"
    elif values:
        status = "active"

    messages = filter_internal_user_messages(thread.get("messages", []))
    if values:
        extracted = filter_internal_user_messages(_extract_state_messages(values))
        messages = merge_thread_messages(messages, extracted)
        if draft_copy:
            draft_copy = _coerce_plain_assistant_content(draft_copy)
            draft_copy = _strip_leading_user_echo(draft_copy, messages)
        has_assistant = bool(messages and messages[-1].get("role") == "assistant")
        if draft_copy and not has_assistant and not any(
            m.get("role") == "assistant" and str(m.get("content") or "").strip() == draft_copy
            for m in messages
        ):
            messages.append({
                "id": str(len(messages)), "role": "assistant", "content": draft_copy,
                "created_at": utc_now_iso(),
            })
    messages = normalize_thread_messages(messages)

    pending_copy = None
    if status == "awaiting_approval" and draft_copy:
        sources = extract_sources(values)
        pending_copy = {
            "content": draft_copy,
            "hashtags": metadata.get("hashtags", []),
            "product_name": metadata.get("product_name"),
            "product_url": metadata.get("product_url"),
            "parts": metadata.get("parts", {}),
            "sources": sources,
        }

    title = derive_thread_title_from_messages(messages)
    seo_text = _build_seo_display_text(values) if values else ""
    suggestions = compute_suggestions(values) if values else []

    if messages and values:
        for msg in reversed(messages):
            if msg.get("role") == "assistant":
                rag_trace = values.get("_rag_trace", [])
                if rag_trace:
                    msg["rag_trace"] = rag_trace
                if seo_text:
                    msg["seo_display"] = seo_text
                if suggestions:
                    msg["suggestions"] = suggestions
                break

    return {**thread, "title": title, "status": status, "messages": messages,
            "pending_copy": pending_copy}


def latest_assistant_text(messages: list[dict]) -> str:
    for message in reversed(messages or []):
        if str(message.get("role") or "") != "assistant":
            continue
        content = str(message.get("content") or "").strip()
        if content:
            return content
    return ""
