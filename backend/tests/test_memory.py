"""Tests for memory components: CompactionEngine, HybridSearchEngine, LongTermMemory, SQLiteFTS5."""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock

from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage

from backend.memory.compaction import CompactionEngine
from backend.memory.search.hybrid import HybridSearchEngine
from backend.memory.search.sqlite_fts5 import SQLiteFTS5
from backend.memory.long_term import LongTermMemory


# ═══════════════════════════════════════════════════════
#  CompactionEngine
# ═══════════════════════════════════════════════════════

class _FakeLLM:
    def __init__(self, responses=None, fail_when_empty=False):
        self.responses = responses or []
        self._cursor = 0
        self._fail_when_empty = fail_when_empty

    def invoke(self, messages):
        if self._cursor < len(self.responses):
            content = self.responses[self._cursor]
            self._cursor += 1
            return type("Resp", (), {"content": content})()
        if self._fail_when_empty:
            raise RuntimeError("No more fake responses")
        return type("Resp", (), {"content": "Summary: conversation about cats and tech."})()


class TestCompactionEngine:
    def test_no_compaction_below_threshold(self):
        engine = CompactionEngine()
        msgs = [HumanMessage(content="Hi")] * 10
        result = engine.compact(msgs, context_window=1_000_000, trigger_ratio=0.70)
        assert result == msgs  # unchanged

    def test_stage1_removes_tool_messages(self):
        engine = CompactionEngine()
        msgs = [
            SystemMessage(content="You are an assistant."),
            HumanMessage(content="Hello"),
            ToolMessage(content="tool result", tool_call_id="t1"),
            AIMessage(content="Response"),
        ]
        result = engine._stage1_extractive(msgs)
        assert all(not isinstance(m, ToolMessage) for m in result)

    def test_stage1_keeps_system_and_last_15(self):
        engine = CompactionEngine()
        msgs = [SystemMessage(content="Sys")] + [HumanMessage(content=f"msg {i}") for i in range(20)]
        result = engine._stage1_extractive(msgs)
        assert isinstance(result[0], SystemMessage)
        assert len(result) <= 16  # sys + 15

    def test_stage2_generates_summary(self):
        engine = CompactionEngine(primary_llm=_FakeLLM(["Summary: test"]))
        msgs = [HumanMessage(content="I like cats"), AIMessage(content="Me too")]
        result = engine._stage2_abstractive(msgs, engine.primary_llm)
        assert any("[Compacted summary]" in m.content for m in result if hasattr(m, "content"))

    def test_stage4_truncates_to_6_conversation_messages(self):
        engine = CompactionEngine()
        msgs = [SystemMessage(content="Sys")] + [HumanMessage(content=f"msg {i}") for i in range(20)]
        result = engine._stage4_truncate(msgs)
        assert isinstance(result[0], SystemMessage)
        assert len(result) == 7  # sys + 6

    def test_count_tokens_estimate(self):
        engine = CompactionEngine()
        msgs = [HumanMessage(content="Hello world")]
        count = engine._count_tokens(msgs)
        assert count > 0

    def test_flush_important_facts_calls_llm(self):
        engine = CompactionEngine(
            flush_llm=_FakeLLM(["[MEM] User is developer from Berlin\n[MEM] User likes cats"]),
        )
        msgs = [
            HumanMessage(content="Ich bin ein Entwickler aus Berlin und mag Katzen."),
            AIMessage(content="Das ist ein Test."),
        ]
        facts = engine.flush_important_facts(msgs)
        assert len(facts) >= 1
        assert any("Berlin" in f for f in facts)

    def test_flush_important_facts_silent(self):
        engine = CompactionEngine(
            flush_llm=_FakeLLM(["[silent]"]),
        )
        msgs = [HumanMessage(content="Hello")]
        facts = engine.flush_important_facts(msgs)
        assert facts == []

    def test_flush_important_facts_fallback_on_llm_error(self):
        engine = CompactionEngine(
            flush_llm=_FakeLLM([], fail_when_empty=True),
        )
        msgs = [
            HumanMessage(content="Ich bin ein Entwickler aus Berlin und mag Katzen."),
        ]
        facts = engine.flush_important_facts(msgs)
        # Should fall back to keyword extraction
        assert len(facts) >= 1
        assert any("Berlin" in f for f in facts)

    def test_compact_falls_through_to_stage4(self):
        engine = CompactionEngine(primary_llm=_FakeLLM([]), fallback_llm=_FakeLLM([]))
        msgs = [HumanMessage(content=f"long message {i} " * 200) for i in range(50)]
        result = engine.compact(msgs, context_window=500, trigger_ratio=0.1)
        # Should have been compacted via stage4 at minimum
        assert len(result) < len(msgs)


# ═══════════════════════════════════════════════════════
#  SQLiteFTS5
# ═══════════════════════════════════════════════════════

class TestSQLiteFTS5:
    def setup_method(self):
        self.tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp.close()
        self.engine = SQLiteFTS5(db_path=self.tmp.name)

    def teardown_method(self):
        Path(self.tmp.name).unlink(missing_ok=True)

    def test_index_and_search(self):
        self.engine.index("user1", "doc1", "cat t-shirt design")
        results = self.engine.search("user1", "cat t-shirt", k=5)
        assert len(results) == 1
        doc_id, score, text = results[0]
        assert doc_id == "doc1"
        assert score > 0
        assert "cat" in text

    def test_search_returns_empty_for_empty_namespace(self):
        results = self.engine.search("nonexistent", "cat", k=5)
        assert results == []

    def test_index_bulk(self):
        items = [("d1", "Bitcoin cat mug"), ("d2", "HODL t-shirt")]
        count = self.engine.index_bulk("user1", items)
        assert count == 2
        results = self.engine.search("user1", "Bitcoin", k=5)
        assert len(results) == 1

    def test_delete(self):
        self.engine.index("user1", "doc1", "cat shirt")
        self.engine.delete("user1", "doc1")
        results = self.engine.search("user1", "cat", k=5)
        assert len(results) == 0

    def test_rebuild(self):
        self.engine.index("user1", "doc1", "text")
        self.engine.rebuild("user1")
        results = self.engine.search("user1", "text", k=5)
        assert len(results) == 1  # rebuild doesn't remove data

    def test_table_name_sanitization(self):
        safe = self.engine._table_name("user_abc123")
        assert "fts_user_abc123" in safe

    def test_table_name_removes_special_chars(self):
        safe = self.engine._table_name("user@#$%")
        assert "@" not in safe


# ═══════════════════════════════════════════════════════
#  HybridSearchEngine
# ═══════════════════════════════════════════════════════

class TestHybridSearchEngine:
    def setup_method(self):
        self.vector_store = MagicMock()
        self.bm25 = MagicMock()
        self.engine = HybridSearchEngine(
            vector_store=self.vector_store,
            bm25=self.bm25,
            rrf_constant=60,
        )

    def test_hybrid_search_combines_results(self):
        self.vector_store.search_user_memories.return_value = [
            {"id": "v1", "text": "Vector result", "score": 0.5, "metadata": {}},
        ]
        self.bm25.search.return_value = [
            ("k1", 0.8, "Keyword result"),
        ]

        results = self.engine.hybrid_search("user1", "query", k=5)
        assert len(results) == 2
        sources = {r["source"] for r in results}
        assert sources == {"vector", "keyword"}

    def test_hybrid_search_deduplicates(self):
        self.vector_store.search_user_memories.return_value = [
            {"id": "same", "text": "Vector result", "score": 0.5, "metadata": {}},
        ]
        self.bm25.search.return_value = [
            ("same", 0.9, "Keyword result"),
        ]

        results = self.engine.hybrid_search("user1", "query", k=5)
        assert len(results) == 1

    def test_rrf_fusion_empty_inputs(self):
        results = self.engine._reciprocal_rank_fusion([], [], k=5)
        assert results == []

    def test_rrf_fusion_prioritizes_high_rank(self):
        vector_results = [
            {"id": "a", "text": "A", "score": 0.1, "metadata": {}},
            {"id": "b", "text": "B", "score": 0.2, "metadata": {}},
        ]
        keyword_results = [
            ("b", 0.9, "B keyword"),
            ("c", 0.8, "C keyword"),
        ]
        results = self.engine._reciprocal_rank_fusion(vector_results, keyword_results, k=5)
        ids = [r["id"] for r in results]
        assert "a" in ids
        assert "b" in ids
        assert "c" in ids
        assert "rrf_score" in results[0]

    def test_hybrid_search_global(self):
        self.vector_store.search_global.return_value = [{"id": "g1", "text": "Global result", "score": 0.5, "metadata": {}}]
        results = self.engine.hybrid_search_global("pod_catalog", "query", k=5)
        assert len(results) == 1
        self.vector_store.search_global.assert_called_with("pod_catalog", "query", k=5)


# ═══════════════════════════════════════════════════════
#  LongTermMemory
# ═══════════════════════════════════════════════════════

class TestLongTermMemory:
    def setup_method(self):
        self.vector_store = MagicMock()
        self.bm25 = MagicMock()
        self.ltm = LongTermMemory(vector_store=self.vector_store, bm25=self.bm25)

    def test_save_stores_in_vector_store_and_bm25(self):
        self.vector_store.add_memory.return_value = "doc-123"
        doc_id = self.ltm.save("user1", "User likes cats", {"source": "chat"})
        assert doc_id == "doc-123"
        self.vector_store.add_memory.assert_called_with("user1", "User likes cats", {"source": "chat"})
        self.bm25.index.assert_called_with("user1", "doc-123", "User likes cats")

    def test_search_calls_vector_store(self):
        self.vector_store.search_user_memories.return_value = [{"id": "m1", "text": "result"}]
        results = self.ltm.search("user1", "cats", k=5)
        assert len(results) == 1
        self.vector_store.search_user_memories.assert_called_with("user1", "cats", k=5, where=None)

    def test_search_keyword_calls_bm25(self):
        self.bm25.search.return_value = [("m1", 0.9, "keyword result")]
        results = self.ltm.search_keyword("user1", "cats", k=5)
        assert len(results) == 1

    def test_get_brand_rules(self):
        self.vector_store.search_user_memories.return_value = [
            {"id": "r1", "text": "sarcastic tone", "metadata": {"key": "tone"}},
            {"id": "r2", "text": "de", "metadata": {"key": "language"}},
        ]
        rules = self.ltm.get_brand_rules("user1")
        assert rules["tone"] == "sarcastic tone"
        assert rules["language"] == "de"

    def test_delete_removes_from_both(self):
        self.ltm.delete("user1", "doc-123")
        self.vector_store.delete_memory.assert_called_with("user1", "doc-123")
        self.bm25.delete.assert_called_with("user1", "doc-123")

    def test_list_all(self):
        self.vector_store.list_memories.return_value = [{"id": "m1", "text": "memory"}]
        results = self.ltm.list_all("user1", limit=10)
        assert len(results) == 1

    def test_count(self):
        self.vector_store.count_memories.return_value = 42
        assert self.ltm.count("user1") == 42

    def test_save_brand_rule(self):
        self.vector_store.add_memory.return_value = "rule-id"
        doc_id = self.ltm.save_brand_rule("user1", "tone", "sarcastic")
        assert doc_id == "rule-id"

    def test_save_analytics_event(self):
        self.vector_store.add_memory.return_value = "evt-id"
        doc_id = self.ltm.save_analytics_event("user1", "click", {"page": "home"})
        assert doc_id == "evt-id"

    def test_rebuild_bm25_reindexes_all(self):
        self.vector_store.list_memories.return_value = [
            {"id": "m1", "text": "memory one"},
            {"id": "m2", "text": "memory two"},
        ]
        self.ltm.rebuild_bm25("user1")
        self.bm25.rebuild.assert_called_with("user1")
        self.bm25.index_bulk.assert_called_with("user1", [("m1", "memory one"), ("m2", "memory two")])

    def test_format_memories_for_prompt(self):
        self.vector_store.search_user_memories.return_value = [
            {"id": "m1", "text": "User likes cats"},
        ]
        result = self.ltm.format_memories_for_prompt("user1", "cats", k=5)
        assert "User likes cats" in result

    def test_format_memories_for_prompt_empty(self):
        self.vector_store.search_user_memories.return_value = []
        assert self.ltm.format_memories_for_prompt("user1", "nothing", k=5) == ""
