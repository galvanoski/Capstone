import logging
import os
from typing import Any

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_openai import ChatOpenAI

from backend.prompts._loader import load_prompt

logger = logging.getLogger("geekcat.compaction")

DEFAULT_MEMORY_FLUSH_PROMPT = load_prompt("memory_flush")


class CompactionEngine:
    """Adaptive message compaction with multi-stage summarisation and
    graceful fallback.

    Stages (each attempted in order):
      1. Extractive pruning (remove tool messages, trim to last N)
      2. Abstractive LLM summarisation with primary model (gpt-5-mini)
      3. Abstractive LLM summarisation with fallback model (gpt-4o-mini)
      4. Hard truncation (keep first system + last 6 messages)

    Also manages pre-compaction memory flush via should_run_memory_flush()
    and flush_important_facts().
    """

    def __init__(
        self,
        primary_llm: ChatOpenAI | None = None,
        fallback_llm: ChatOpenAI | None = None,
        flush_llm: ChatOpenAI | None = None,
        context_window: int = 128_000,
        reserve_tokens: int = 4_000,
        soft_threshold_ratio: float = 0.55,
    ):
        self.primary_llm = primary_llm or ChatOpenAI(
            model=os.getenv("LLM_MODEL", "openai/gpt-5-mini"),
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY", ""),
        )
        self.fallback_llm = fallback_llm or ChatOpenAI(
            model=os.getenv("VISION_MODEL", "openai/gpt-4o-mini"),
            base_url="https://openrouter.ai/api/v1",
            api_key=os.getenv("OPENROUTER_API_KEY", ""),
        )
        self.flush_llm = flush_llm or self.primary_llm
        self.context_window = context_window
        self.reserve_tokens = reserve_tokens
        self.soft_threshold = int(context_window * soft_threshold_ratio)
        self._last_flush_compaction_count: int = -1

    # ── Pre-Compaction Memory Flush ──

    def should_run_memory_flush(self, messages: list) -> bool:
        """Check whether token pressure warrants a pre-compaction memory flush."""
        total_tokens = self._count_tokens(messages)
        threshold = self.context_window - self.reserve_tokens - self.soft_threshold
        if total_tokens < threshold:
            return False
        return True

    def flush_important_facts(
        self,
        messages: list,
        max_candidates: int = 10,
    ) -> list[str]:
        """Extract important facts via LLM prompt before compaction.

        Uses the flush_llm with DEFAULT_MEMORY_FLUSH_PROMPT to let the model
        decide what information is worth persisting across sessions.
        Falls back to simple extraction if the LLM call fails.
        """
        conversation_text = "\n".join(
            f"{type(m).__name__}: {m.content}"
            for m in messages
            if hasattr(m, "content") and m.content
        )[:6000]

        try:
            response = self.flush_llm.invoke([
                SystemMessage(content=DEFAULT_MEMORY_FLUSH_PROMPT),
                HumanMessage(content=f"Conversation:\n\n{conversation_text}"),
            ])
            content = (response.content if hasattr(response, "content") else str(response)).strip()
            if not content or content == "[silent]":
                return []
            facts = [
                line.lstrip("- *").strip()
                for line in content.split("\n")
                if line.strip() and ("[MEM]" in line or line.startswith("-") or line.startswith("*"))
            ]
            if not facts:
                facts = [content]
            return facts[:5]
        except Exception as exc:
            logger.warning("flush_important_facts LLM failed: %s — falling back to extraction", exc)
            return self._extract_keywords_fallback(messages, max_candidates)

    def _extract_keywords_fallback(self, messages: list, max_candidates: int = 10) -> list[str]:
        """Fallback: extract facts via keyword matching when LLM is unavailable."""
        candidates = []
        for msg in reversed(messages):
            if isinstance(msg, HumanMessage) and msg.content:
                candidates.append(("human", msg.content))
            elif isinstance(msg, AIMessage) and msg.content and not msg.tool_calls:
                candidates.append(("ai", msg.content))
            if len(candidates) >= max_candidates:
                break

        facts = []
        for role, content in candidates:
            if role == "human":
                for sentence in content.split("."):
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    keywords = [
                        "ich bin", "ich mag", "ich habe", "ich arbeite",
                        "ich wohne", "mein name", "meine", "mein",
                        "ich möchte", "ich will", "ich brauche",
                    ]
                    if any(kw in sentence.lower() for kw in keywords):
                        facts.append(sentence + ".")
            elif role == "ai":
                for sentence in content.split("."):
                    sentence = sentence.strip()
                    if not sentence:
                        continue
                    if any(kw in sentence.lower() for kw in [
                        "gespeichert", "merke", "erinnere", "notiert",
                        "verstanden", "confirmed", "saved",
                    ]):
                        facts.append(sentence + ".")
        return facts[:5]

    # ── Adaptive Compaction ──

    # ── Public entry point ──

    def compact(
        self,
        messages: list,
        context_window: int = 128_000,
        trigger_ratio: float = 0.70,
    ) -> list:
        """Check token pressure, and if above threshold, compact messages.

        Returns compacted (or original) message list.
        """
        total_tokens = self._count_tokens(messages)
        threshold = int(context_window * trigger_ratio)

        if total_tokens <= threshold:
            return messages

        overshoot = (total_tokens - threshold) / threshold
        target_ratio = min(0.2 + overshoot * 0.6, 0.85)
        target_tokens = int(total_tokens * (1 - target_ratio))

        logger.info(
            "compaction: tokens=%d threshold=%d target_ratio=%.2f target_tokens=%d",
            total_tokens, threshold, target_ratio, target_tokens,
        )

        # Stage 1: Extractive pruning
        stage1 = self._stage1_extractive(messages)
        if self._count_tokens(stage1) <= target_tokens:
            logger.debug("compaction: stage1 extractive sufficient")
            return stage1

        # Stage 2: Abstractive summarisation (primary model)
        try:
            stage2 = self._stage2_abstractive(stage1, self.primary_llm)
            if self._count_tokens(stage2) <= target_tokens:
                logger.debug("compaction: stage2 primary sufficient")
                return stage2
        except Exception as exc:
            logger.warning("compaction: stage2 primary failed: %s", exc)

        # Stage 3: Abstractive summarisation (fallback model)
        try:
            stage3 = self._stage2_abstractive(stage1, self.fallback_llm)
            if self._count_tokens(stage3) <= target_tokens:
                logger.debug("compaction: stage3 fallback sufficient")
                return stage3
        except Exception as exc:
            logger.warning("compaction: stage3 fallback failed: %s", exc)

        # Stage 4: Hard truncation — always succeeds
        stage4 = self._stage4_truncate(messages)
        logger.warning("compaction: stage4 hard truncation to %d messages", len(stage4))
        return stage4

    # ── Stage 1: Extractive Pruning ──

    def _stage1_extractive(self, messages: list) -> list:
        """Remove tool messages, consolidate, trim to minimum viable set."""
        pruned = []
        for msg in messages:
            if isinstance(msg, ToolMessage):
                continue
            if isinstance(msg, AIMessage) and not msg.content and not msg.tool_calls:
                continue
            pruned.append(msg)

        # Keep system messages + last 15 conversation messages
        system_msgs = [m for m in pruned if isinstance(m, SystemMessage)]
        conversation = [m for m in pruned if not isinstance(m, SystemMessage)]
        return system_msgs + conversation[-15:]

    # ── Stage 2 & 3: Abstractive Summarisation ──

    def _stage2_abstractive(self, messages: list, llm: ChatOpenAI) -> list:
        """Use LLM to generate a compact summary that replaces the bulk of
        conversation history, preserving facts, decisions, and context."""
        conversation_text = "\n".join(
            f"{type(m).__name__}: {m.content}"
            for m in messages
            if not isinstance(m, SystemMessage) and m.content
        )[:4000]

        response = llm.invoke([
            SystemMessage(content=load_prompt("compaction_summary")),
            HumanMessage(content=f"Conversation:\n\n{conversation_text}"),
        ])

        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        last_msg = messages[-1] if messages else None

        result = list(system_msgs)
        result.append(AIMessage(content=f"[Compacted summary]\n{response.content}"))
        if last_msg and not isinstance(last_msg, SystemMessage):
            result.append(last_msg)
        return result

    # ── Stage 4: Hard Truncation ──

    def _stage4_truncate(self, messages: list) -> list:
        """Last resort: keep system messages + last 6 conversation messages."""
        system_msgs = [m for m in messages if isinstance(m, SystemMessage)]
        conversation = [m for m in messages if not isinstance(m, SystemMessage)]
        return system_msgs + conversation[-6:]

    # ── Utilities ──

    def _count_tokens(self, messages: list) -> int:
        total = 0
        for msg in messages:
            content = getattr(msg, "content", "") or ""
            total += len(content) // 4 + 10
        return total


