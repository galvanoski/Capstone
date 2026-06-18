"""Tests for tracking: UsageTracker, UsageInfo, extract_usage_from_*."""

from types import SimpleNamespace

from backend.tracking.usage import (
    UsageInfo,
    UsageTracker,
    extract_usage_from_llm_output,
    extract_usage_from_chunks,
)
from backend.tracking.rag_trace import reset_rag_trace, add_rag_trace, get_rag_trace


# ═══════════════════════════════════════════════════════
#  UsageInfo
# ═══════════════════════════════════════════════════════

class TestUsageInfo:
    def test_defaults(self):
        info = UsageInfo()
        assert info.input_tokens == 0
        assert info.output_tokens == 0
        assert info.model == ""

    def test_cost_calculation(self):
        info = UsageInfo(model="openai/gpt-5-mini", input_tokens=1000, output_tokens=500)
        expected = (1000 / 1000) * 0.00015 + (500 / 1000) * 0.00060
        assert info.cost == expected

    def test_to_dict(self):
        info = UsageInfo(model="openai/gpt-4o-mini", input_tokens=2000, output_tokens=1000)
        d = info.to_dict()
        assert d["input_tokens"] == 2000
        assert d["output_tokens"] == 1000
        assert d["model"] == "openai/gpt-4o-mini"
        assert "cost" in d

    def test_cost_with_unknown_model(self):
        info = UsageInfo(model="unknown-model", input_tokens=1000, output_tokens=500)
        assert info.cost > 0  # falls back to gpt-5-mini pricing


# ═══════════════════════════════════════════════════════
#  UsageTracker
# ═══════════════════════════════════════════════════════

class TestUsageTracker:
    def test_empty_tracker(self):
        tracker = UsageTracker()
        assert tracker._calls == []
        total = tracker.total()
        assert total.input_tokens == 0
        assert total.output_tokens == 0

    def test_add_single_call(self):
        tracker = UsageTracker()
        tracker.add(model="m1", input_tokens=100, output_tokens=50)
        assert len(tracker._calls) == 1
        assert tracker._calls[0].input_tokens == 100
        assert tracker._calls[0].output_tokens == 50

    def test_add_multiple_calls(self):
        tracker = UsageTracker()
        tracker.add(model="m1", input_tokens=100, output_tokens=50)
        tracker.add(model="m1", input_tokens=200, output_tokens=100)
        total = tracker.total()
        assert total.input_tokens == 300
        assert total.output_tokens == 150

    def test_to_dict_empty(self):
        tracker = UsageTracker()
        d = tracker.to_dict()
        assert d["input_tokens"] == 0
        assert d["output_tokens"] == 0

    def test_to_dict_accumulates(self):
        tracker = UsageTracker()
        tracker.add(model="m1", input_tokens=500, output_tokens=300)
        d = tracker.to_dict()
        assert d["input_tokens"] == 500
        assert d["output_tokens"] == 300


# ═══════════════════════════════════════════════════════
#  extract_usage_from_llm_output
# ═══════════════════════════════════════════════════════

class TestExtractUsageFromLlmOutput:
    def test_extracts_from_usage_metadata(self):
        output = SimpleNamespace(
            usage_metadata={"input_tokens": 100, "output_tokens": 50},
            response_metadata={},
        )
        result = extract_usage_from_llm_output(output)
        assert result == {"input_tokens": 100, "output_tokens": 50}

    def test_extracts_from_response_metadata(self):
        output = SimpleNamespace(
            usage_metadata=None,
            response_metadata={"token_usage": {"prompt_tokens": 200, "completion_tokens": 100}},
        )
        result = extract_usage_from_llm_output(output)
        assert result == {"input_tokens": 200, "output_tokens": 100}

    def test_extracts_from_usage_in_response_meta(self):
        output = SimpleNamespace(
            usage_metadata=None,
            response_metadata={"usage": {"input_tokens": 300, "output_tokens": 150}},
        )
        result = extract_usage_from_llm_output(output)
        assert result == {"input_tokens": 300, "output_tokens": 150}

    def test_returns_none_when_nothing_found(self):
        output = SimpleNamespace(usage_metadata=None, response_metadata={})
        assert extract_usage_from_llm_output(output) is None


# ═══════════════════════════════════════════════════════
#  extract_usage_from_chunks
# ═══════════════════════════════════════════════════════

class TestExtractUsageFromChunks:
    def test_extracts_from_last_chunk_usage_metadata(self):
        chunks = [
            SimpleNamespace(usage_metadata=None, response_metadata={}),
            SimpleNamespace(usage_metadata={"input_tokens": 500}, response_metadata={}),
        ]
        result = extract_usage_from_chunks(chunks)
        assert result == {"input_tokens": 500, "output_tokens": 0}

    def test_extracts_from_response_metadata(self):
        chunks = [
            SimpleNamespace(usage_metadata=None, response_metadata={"usage": {"input_tokens": 100}}),
        ]
        result = extract_usage_from_chunks(chunks)
        assert result == {"input_tokens": 100, "output_tokens": 0}

    def test_returns_none_for_empty_chunks(self):
        assert extract_usage_from_chunks([]) is None

    def test_returns_none_when_no_metadata(self):
        chunks = [SimpleNamespace(usage_metadata=None, response_metadata={})]
        assert extract_usage_from_chunks(chunks) is None


# ═══════════════════════════════════════════════════════
#  RAG trace context var helpers
# ═══════════════════════════════════════════════════════

class TestRagTrace:
    def test_reset_clears_trace(self):
        add_rag_trace("test_stage", key="value")
        trace = get_rag_trace()
        assert len(trace) >= 1
        reset_rag_trace()
        assert get_rag_trace() == []

    def test_add_appends_event(self):
        reset_rag_trace()
        add_rag_trace("stage1", latency_ms=100)
        add_rag_trace("stage2", docs=5)
        trace = get_rag_trace()
        assert len(trace) == 2
        assert trace[0]["stage"] == "stage1"
        assert trace[0]["latency_ms"] == 100
        assert trace[1]["stage"] == "stage2"
        assert trace[1]["docs"] == 5

    def test_add_preserves_timestamp(self):
        reset_rag_trace()
        add_rag_trace("s1")
        assert "timestamp" in get_rag_trace()[0]

    def test_trace_is_independent_across_resets(self):
        reset_rag_trace()
        add_rag_trace("first")
        t1 = get_rag_trace()
        reset_rag_trace()
        add_rag_trace("second")
        t2 = get_rag_trace()
        assert len(t1) == 1
        assert len(t2) == 1
        assert t1[0]["stage"] == "first"
        assert t2[0]["stage"] == "second"
