import logging
import os
import time

from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI

from backend.graph.state import AgentState
from backend.prompts._loader import load_prompt, load_prompt_with_security

logger = logging.getLogger("geekcat.nodes.seo")

SEO_SYSTEM_PROMPT = load_prompt_with_security("seo")


def seo_node(state: AgentState) -> dict:
    """SEO node: generates Rank Math-optimized SEO metadata for the product."""
    product_skus = state.get("product_skus", [])
    product_context = state.get("product_context", [])
    brand_rules = state.get("brand_rules", {})
    draft_copy = state.get("draft_copy_de", "")

    if not product_skus and not product_context:
        logger.warning("seo_node: no product data available, skipping")
        return {"_current_node": "seo_generator", "_rag_trace": []}

    logger.info("seo_node: generating SEO for SKUs=%s", product_skus)

    _rag_trace: list[dict] = []

    context_parts = []
    if product_skus:
        context_parts.append("Product SKUs: " + ", ".join(product_skus))
    if product_context:
        context_parts.append("Product context:\n" + "\n\n".join(product_context[:3]))
    if brand_rules:
        rules_text = "\n".join(f"- {k}: {v}" for k, v in brand_rules.items())
        context_parts.append("Brand rules:\n" + rules_text)
    if draft_copy:
        context_parts.append("Generated marketing copy (use as reference for tone):\n" + draft_copy[:500])

    user_prompt = "Generate Rank Math-optimized SEO metadata for the following product:\n\n" + "\n\n".join(context_parts)

    feedback = (state.get("human_feedback_seo_generator") or "").strip()
    system_content = SEO_SYSTEM_PROMPT
    if feedback:
        system_content += (
            "\n\nIMPORTANT USER FEEDBACK (previous SEO metadata was rejected):\n"
            f'"{feedback}"\n'
            "Use this feedback to improve the new SEO metadata.\n"
        )

    llm = ChatOpenAI(
        model=os.getenv("LLM_MODEL", "openai/gpt-5-mini"),
        base_url="https://openrouter.ai/api/v1",
        api_key=os.getenv("OPENROUTER_API_KEY", ""),
    )

    llm_start = time.time()
    response = llm.invoke([
        SystemMessage(content=system_content),
        HumanMessage(content=user_prompt),
    ])
    llm_latency = (time.time() - llm_start) * 1000

    import json
    import re

    content = response.content if hasattr(response, "content") else str(response)
    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)

    try:
        payload = json.loads(text)
    except Exception:
        match = re.search(r"\{[\s\S]*\}", text)
        payload = json.loads(match.group(0)) if match else {}

    seo_title = str(payload.get("seo_title") or "").strip()
    focus_keyword = str(payload.get("focus_keyword") or "").strip()
    secondary_keywords = list(payload.get("secondary_keywords") or [])
    meta_description = str(payload.get("meta_description") or "").strip()
    seo_description = str(payload.get("seo_description") or "").strip()
    url_slug = str(payload.get("url_slug") or "").strip()
    alt_text = str(payload.get("alt_text") or "").strip()

    usage = {}
    if hasattr(response, "usage_metadata"):
        usage = response.usage_metadata or {}

    _rag_trace.append({
        "stage": "seo_generate",
        "latency_ms": round(llm_latency, 1),
        "node": "seo_generator",
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "seo_title": seo_title[:60],
        "focus_keyword": focus_keyword,
        "secondary_keywords": secondary_keywords,
        "meta_description": meta_description[:200],
        "url_slug": url_slug,
        "alt_text": alt_text[:200],
    })

    return {
        "seo_title": seo_title,
        "seo_keywords": [focus_keyword] + secondary_keywords,
        "seo_description": seo_description,
        "meta_description": meta_description,
        "url_slug": url_slug,
        "alt_text": alt_text,
        "_current_node": "seo_generator",
        "_rag_trace": _rag_trace,
    }
