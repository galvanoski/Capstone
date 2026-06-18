"""Central LLM-based intent classifier replacing hardcoded keyword routing."""

import json
import logging
from typing import Any

from langchain_openai import ChatOpenAI

from backend.prompts._loader import load_prompt

logger = logging.getLogger("geekcat.intent_classifier")

_INTENT_CLASSIFIER_PROMPT = load_prompt("intent_classifier")


class IntentClassifier:
    """Single LLM call that classifies all routing decisions at once.

    Replaces: _is_design_request, is_geekcat_related, is_creation_request,
    is_mockup_request, _is_image_generation_request, detect_language,
    middleware _is_image_request.
    """

    def __init__(self, llm: ChatOpenAI | None = None):
        self._llm = llm or ChatOpenAI(
            model="openai/gpt-4o-mini",
            base_url="https://openrouter.ai/api/v1",
            api_key=__import__("os").getenv("OPENROUTER_API_KEY", ""),
            temperature=0,
        )

    async def classify(
        self,
        user_text: str,
        has_image: bool = False,
        has_image_prompt: bool = False,
    ) -> dict[str, Any]:
        """Returns structured intent dict, or None if LLM fails."""
        try:
            prompt = _INTENT_CLASSIFIER_PROMPT.format(
                user_text=(user_text or "")[:1000],
                has_image=str(has_image),
                has_image_prompt=str(has_image_prompt),
            )
            result = await self._llm.ainvoke(prompt)
            raw = result.content.strip()
            if raw.startswith("```"):
                raw = raw.removeprefix("```json").removeprefix("```").strip()
                if raw.endswith("```"):
                    raw = raw.removesuffix("```").strip()
            parsed = json.loads(raw)
            logger.debug(
                "classify: intent=%s lang=%s product=%s geekcat=%s reason=%s",
                parsed.get("intent"),
                parsed.get("language"),
                parsed.get("product_type"),
                parsed.get("is_geekcat_related"),
                parsed.get("reasoning", "")[:80],
            )
            return parsed
        except Exception as exc:
            logger.warning("classify failed, using fallback: %s", exc)
            return None

    def classify_sync(
        self,
        user_text: str,
        has_image: bool = False,
        has_image_prompt: bool = False,
    ) -> dict[str, Any] | None:
        """Synchronous version for middleware that doesn't support async."""
        try:
            prompt = _INTENT_CLASSIFIER_PROMPT.format(
                user_text=(user_text or "")[:1000],
                has_image=str(has_image),
                has_image_prompt=str(has_image_prompt),
            )
            result = self._llm.invoke(prompt)
            raw = result.content.strip()
            if raw.startswith("```"):
                raw = raw.removeprefix("```json").removeprefix("```").strip()
                if raw.endswith("```"):
                    raw = raw.removesuffix("```").strip()
            return json.loads(raw)
        except Exception as exc:
            logger.warning("classify_sync failed: %s", exc)
            return None
