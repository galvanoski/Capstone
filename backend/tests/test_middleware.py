"""Tests for GeekCatMiddleware."""

import json
from unittest.mock import MagicMock, patch

from langchain_core.messages import SystemMessage, HumanMessage, AIMessage

from backend.middleware.geekcat import GeekCatMiddleware, _request_current_node


def _make_mock_memory():
    mem = MagicMock()
    mem.get_brand_rules.return_value = {"tone": "sarcastic", "language": "de"}
    mem.retrieve.return_value = [
        {"id": "m1", "text": "User likes cats and tech humor", "score": 0.9}
    ]
    mem.compact_if_needed.side_effect = lambda msgs: msgs
    mem.ltm.vector_store.get_user_collection.return_value.get.return_value = {
        "ids": [], "metadatas": [], "documents": [],
    }
    mem.should_flush.return_value = False
    mem.flush_before_compaction.return_value = 0
    mem.save_analytics.return_value = None
    mem.rebuild_bm25_index.return_value = None
    return mem


def _make_config(user_id="u_test", thread_id="t-1"):
    return {"configurable": {"user_id": user_id, "thread_id": thread_id}}


def _make_state(**overrides) -> dict:
    base = {
        "messages": [HumanMessage(content="Hola, quiero un post")],
        "user_id": "u_test",
        "thread_id": "t-1",
        "brand_rules": {},
        "ltm_context": [],
        "product_skus": [],
        "product_context": [],
        "_rag_trace": [],
        "_analytics_log": [],
        "_current_node": "",
        "_entry_node": "",
        "draft_copy_de": "",
        "copy_metadata": {},
        "approval_status": None,
        "human_feedback": "",
        "human_feedback_copywriter": "",
        "human_feedback_image_prompt_generator": "",
        "human_feedback_image_generator": "",
        "human_feedback_seo_generator": "",
        "image_prompt_instruction": None,
        "image_generation_requested": None,
        "image_url": None,
        "image_prompt_result": None,
        "publication_result": None,
    }
    base.update(overrides)
    return base


# ═══════════════════════════════════════════════════════
#  _is_image_request
# ═══════════════════════════════════════════════════════

class TestIsImageRequest:
    def setup_method(self):
        self.mw = GeekCatMiddleware(_make_mock_memory())

    def test_detects_german_image_request(self):
        assert self.mw._is_image_request("Generiere ein Logo für meinen Shop")

    def test_detects_english_image_request(self):
        assert self.mw._is_image_request("Generate a logo for my brand")

    def test_detects_spanish_image_request(self):
        assert self.mw._is_image_request("Crea un logo para mi tienda")

    def test_detects_logo_prefix(self):
        assert self.mw._is_image_request("Logo: cat wearing sunglasses")
        assert self.mw._is_image_request("logo cat programmer")

    def test_rejects_normal_post_request(self):
        assert not self.mw._is_image_request("Crea un post para Instagram sobre Bitcoin")

    def test_rejects_empty_text(self):
        assert not self.mw._is_image_request("")

    def test_rejects_generic_text(self):
        assert not self.mw._is_image_request("What is the weather today?")


# ═══════════════════════════════════════════════════════
#  before_agent
# ═══════════════════════════════════════════════════════

class TestBeforeAgent:
    def test_loads_brand_rules_and_ltm(self):
        mem = _make_mock_memory()
        mw = GeekCatMiddleware(mem)
        state = _make_state()
        config = _make_config()

        result = mw.before_agent(state, config)

        assert result["brand_rules"]["tone"] == "sarcastic"
        assert len(result["ltm_context"]) == 1
        assert result["_rag_trace"] == []
        assert "_entry_node" in result

    def test_detects_image_intent(self):
        mem = _make_mock_memory()
        mw = GeekCatMiddleware(mem)
        state = _make_state(messages=[HumanMessage(content="Generiere ein Logo für meinen Shop")])
        config = _make_config()

        result = mw.before_agent(state, config)

        assert result["_current_node"] == "image_prompt_generator"
        assert result["image_generation_requested"] is False
        assert "image_prompt_instruction" in result

    def test_sets_entry_node_once(self):
        mem = _make_mock_memory()
        mw = GeekCatMiddleware(mem)
        state = _make_state(_entry_node="already_set")
        config = _make_config()

        result = mw.before_agent(state, config)
        assert result["_entry_node"] == "already_set"

    def test_injects_human_feedback_from_evaluations(self):
        mem = _make_mock_memory()
        mem.ltm.vector_store.get_user_collection.return_value.get.return_value = {
            "ids": ["e1"],
            "metadatas": [{"rating": "down", "target_node": "copywriter"}],
            "documents": ["too generic, make it funnier"],
        }
        mw = GeekCatMiddleware(mem)
        state = _make_state()
        config = _make_config()

        result = mw.before_agent(state, config)
        assert "human_feedback_copywriter" in result
        assert "too generic" in result["human_feedback_copywriter"]

    def test_injects_feedback_into_legacy_field(self):
        mem = _make_mock_memory()
        mem.ltm.vector_store.get_user_collection.return_value.get.return_value = {
            "ids": ["e1"],
            "metadatas": [{"rating": "up", "target_node": "copywriter"}],
            "documents": ["great copy"],
        }
        mw = GeekCatMiddleware(mem)
        state = _make_state()
        config = _make_config()

        result = mw.before_agent(state, config)
        assert "human_feedback" in result
        assert "great copy" in result["human_feedback"]


# ═══════════════════════════════════════════════════════
#  before_model
# ═══════════════════════════════════════════════════════

class TestBeforeModel:
    def test_injects_context_into_system_message(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        messages = [SystemMessage(content="You are a marketing assistant.")]
        state = _make_state(
            ltm_context=["User likes cats"],
            brand_rules={"tone": "sarcastic"},
            product_skus=["SKU-1"],
            product_context=["SKU=SKU-1 | NAME=Test"],
        )

        result = mw.before_model(messages, state)

        assert len(result) == 1
        assert isinstance(result[0], SystemMessage)
        content = result[0].content
        assert "User likes cats" in content
        assert "sarcastic" in content
        assert "SKU-1" in content

    def test_prepends_system_message_if_missing(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        messages = [HumanMessage(content="Hola")]
        state = _make_state(ltm_context=["User fact"])

        result = mw.before_model(messages, state)

        assert isinstance(result[0], SystemMessage)
        assert "User fact" in result[0].content
        assert isinstance(result[1], HumanMessage)

    def test_no_context_no_change(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        messages = [HumanMessage(content="Hola")]
        state = _make_state()

        result = mw.before_model(messages, state)

        assert len(result) == 1  # no system message prepended
        assert isinstance(result[0], HumanMessage)

    def test_trims_to_last_20_messages(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        messages = [HumanMessage(content=f"msg {i}") for i in range(25)]
        state = _make_state()

        result = mw.before_model(messages, state)
        assert len(result) == 20

    def test_trims_after_injection(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        messages = [SystemMessage(content="Original")] + [HumanMessage(content=f"msg {i}") for i in range(22)]
        state = _make_state(ltm_context=["Some context"])

        result = mw.before_model(messages, state)
        assert len(result) == 20

    def test_skips_flush_when_not_needed(self):
        mem = _make_mock_memory()
        mem.should_flush.return_value = False
        mw = GeekCatMiddleware(mem)
        messages = [HumanMessage(content="test")]
        state = _make_state(user_id="u_test")

        mw.before_model(messages, state)

        mem.should_flush.assert_called_once()
        mem.flush_before_compaction.assert_not_called()

    def test_runs_flush_when_needed(self):
        mem = _make_mock_memory()
        mem.should_flush.return_value = True
        mw = GeekCatMiddleware(mem)
        messages = [HumanMessage(content="test")]
        state = _make_state(user_id="u_test")

        mw.before_model(messages, state)

        mem.should_flush.assert_called_once()
        mem.flush_before_compaction.assert_called_once_with("u_test", messages)


# ═══════════════════════════════════════════════════════
#  wrap_model_call
# ═══════════════════════════════════════════════════════

class TestWrapModelCall:
    def setup_method(self):
        _request_current_node.set(None)

    def test_calls_invoke_with_correct_messages(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        messages = [HumanMessage(content="test")]
        state = _make_state(_current_node="copywriter")
        invoked = []

        def fake_invoke(msgs):
            invoked.append(msgs)
            return AIMessage(content="response")

        result = mw.wrap_model_call(fake_invoke, messages, state)
        assert len(invoked) == 1
        assert result.content == "response"

    def test_retries_with_fallback_on_error(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        messages = [HumanMessage(content="test")]
        state = _make_state(_current_node="copywriter")
        call_count = [0]

        def failing_then_succeeding(msgs):
            call_count[0] += 1
            if call_count[0] == 1:
                raise ValueError("API error")
            return AIMessage(content="fallback response")

        with patch("backend.middleware.geekcat.ChatOpenAI") as mock_chat:
            mock_instance = MagicMock()
            mock_instance.invoke.return_value = AIMessage(content="fallback response")
            mock_chat.return_value = mock_instance

            result = mw.wrap_model_call(failing_then_succeeding, messages, state)

        assert result.content == "fallback response"

    def test_raises_on_research_node_error(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        messages = [HumanMessage(content="test")]
        state = _make_state(_current_node="research")

        def failing(msgs):
            raise ValueError("API error")

        try:
            mw.wrap_model_call(failing, messages, state)
            assert False, "Should have raised"
        except ValueError:
            pass


# ═══════════════════════════════════════════════════════
#  wrap_tool_call
# ═══════════════════════════════════════════════════════

class TestWrapToolCall:
    def test_allows_approved_publish(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        state = _make_state(approval_status="approved")
        called = [False]

        def fake_tool(**args):
            called[0] = True
            return {"success": True}

        result = mw.wrap_tool_call(fake_tool, "simulate_post", {"content": "x"}, state)
        assert called[0]
        assert result["success"] is True

    def test_blocks_unapproved_publish(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        state = _make_state(approval_status="pending")

        import pytest
        with pytest.raises(PermissionError, match="Cannot publish"):
            mw.wrap_tool_call(lambda **a: {}, "simulate_post", {}, state)

    def test_reraises_tool_error(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        state = _make_state(approval_status="approved")

        def failing(**args):
            raise RuntimeError("tool crashed")

        import pytest
        with pytest.raises(RuntimeError, match="tool crashed"):
            mw.wrap_tool_call(failing, "some_tool", {}, state)


# ═══════════════════════════════════════════════════════
#  after_model
# ═══════════════════════════════════════════════════════

class TestAfterModel:
    def test_validates_german_characters(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        response = AIMessage(content="äöüß Deutsch text mit Hashtags #cat #geek")
        result = mw.after_model(response, _make_state())
        assert result._validation["has_german"] is True
        assert result._validation["hashtag_count"] >= 2
        assert result._validation["char_count"] > 0

    def test_detects_missing_german(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        response = AIMessage(content="English only text #cat #geek")
        result = mw.after_model(response, _make_state())
        assert result._validation["has_german"] is False

    def test_detects_few_hashtags(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        response = AIMessage(content="German text ohne hashtags")
        result = mw.after_model(response, _make_state())
        assert result._validation["hashtag_count"] < 2

    def test_detects_long_content(self):
        mw = GeekCatMiddleware(_make_mock_memory())
        long_text = "äöüß " * 500
        response = AIMessage(content=long_text)
        result = mw.after_model(response, _make_state())
        assert result._validation["char_count"] > 2200


# ═══════════════════════════════════════════════════════
#  after_agent
# ═══════════════════════════════════════════════════════

class TestAfterAgent:
    def test_flushes_and_saves_analytics(self):
        mem = _make_mock_memory()
        mw = GeekCatMiddleware(mem)
        state = _make_state(messages=[HumanMessage(content="test")])
        config = _make_config()

        result = mw.after_agent(state, config)

        mem.save_analytics.assert_called_once()
        mem.rebuild_bm25_index.assert_called_once()
        # Temp fields stripped
        assert "_analytics_log" not in result
        assert "ltm_context" not in result
