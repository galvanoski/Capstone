"""Tests for all graph nodes: research, image_prompt, image_generator, seo, publisher."""

import json
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage, HumanMessage

from backend.graph.nodes.research import research_node, _build_research_query
from backend.graph.nodes.image_prompt import image_prompt_node
from backend.graph.nodes.image_generator import (
    image_generator_node,
    _save_base64_image,
    _generate_image_prompt,
)
from backend.graph.nodes.seo import seo_node
from backend.graph.nodes.publisher import publisher_node


# ── Shared fakes ──

class _FakeResponse:
    def __init__(self, content: str):
        self.content = content

class _FakeChatOpenAI:
    responses: list[str] = []
    def __init__(self, *args, **kwargs):
        self._cursor = 0
    def invoke(self, _messages):
        if self._cursor >= len(self.responses):
            raise AssertionError(f"Fake LLM out of responses (cursor={self._cursor})")
        content = self.responses[self._cursor]
        self._cursor += 1
        return _FakeResponse(content)
    def astream(self, messages):
        for chunk_str in self.responses:
            yield _FakeResponse(chunk_str)


def _make_state(**overrides) -> dict:
    base = {
        "messages": [HumanMessage(content="Haz un post sobre Bitcoin")],
        "user_id": "u_test",
        "thread_id": "t-1",
        "product_skus": [],
        "product_context": [],
        "trend_insights": "",
        "meme_references": [],
        "draft_copy_de": "",
        "copy_metadata": {},
        "approval_status": None,
        "human_feedback": "",
        "human_feedback_copywriter": "",
        "human_feedback_image_prompt_generator": "",
        "human_feedback_image_generator": "",
        "human_feedback_seo_generator": "",
        "publication_result": None,
        "seo_title": "",
        "seo_keywords": [],
        "seo_description": "",
        "meta_description": "",
        "url_slug": "",
        "alt_text": "",
        "image_prompt_instruction": None,
        "image_prompt_result": "",
        "image_url": None,
        "image_generation_requested": None,
        "run_copywriter_requested": None,
        "_entry_node": "",
        "brand_rules": {},
        "ltm_context": [],
        "_rag_trace": [],
        "_analytics_log": [],
        "_current_node": "",
    }
    base.update(overrides)
    return base


# ═══════════════════════════════════════════════════════
#  research_node
# ═══════════════════════════════════════════════════════

class TestResearchNode:
    def test_build_research_query_renders_last_turns(self):
        state = _make_state(messages=[
            HumanMessage(content="Producto uno"),
            AIMessage(content="Respuesta uno"),
            HumanMessage(content="Producto dos"),
        ])
        query = _build_research_query(state, max_messages=3)
        assert "user: Producto uno" in query
        assert "assistant: Respuesta uno" in query
        assert "user: Producto dos" in query

    def test_build_research_query_empty_messages(self):
        assert _build_research_query(_make_state(messages=[])) == ""

    def test_research_node_runs_with_fake_rag(self, monkeypatch):
        state = _make_state()
        import backend.graph.nodes.research as mod
        fake_products = [
            {"id": "p1", "text": "Bitcoin T-Shirt", "score": 0.9,
             "metadata": {"sku": "BTC-001", "name": "Bitcoin Tee", "category": "t-shirt"}}
        ]
        fake_memes = [
            {"id": "m1", "text": "Cat meme about crypto", "score": 0.8, "metadata": {}}
        ]
        monkeypatch.setattr(mod, "query_product_catalog", lambda q, top_k=3: fake_products)
        monkeypatch.setattr(mod, "query_meme_repository", lambda q, top_k=2: fake_memes)

        result = research_node(state)

        assert "product_skus" in result
        assert "BTC-001" in result["product_skus"]
        assert "product_context" in result
        assert len(result["product_context"]) == 1
        assert "trend_insights" in result
        assert "meme_references" in result
        assert result["_current_node"] == "research"
        assert len(result["_rag_trace"]) == 2  # product_search + meme_search

    def test_research_node_with_no_products(self, monkeypatch):
        state = _make_state()
        import backend.graph.nodes.research as mod
        monkeypatch.setattr(mod, "query_product_catalog", lambda q, top_k=3: [])
        monkeypatch.setattr(mod, "query_meme_repository", lambda q, top_k=2: [])
        result = research_node(state)
        assert result["product_skus"] == []
        assert result["product_context"] == []
        assert result["meme_references"] == []


# ═══════════════════════════════════════════════════════
#  image_prompt_node
# ═══════════════════════════════════════════════════════

class TestImagePromptNode:
    def test_generates_prompt_from_instruction(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_prompt as mod
        monkeypatch.setattr(mod, "ChatOpenAI", _FakeChatOpenAI)
        _FakeChatOpenAI.responses = ["A cat wearing a VR headset coding in Python"]

        state = _make_state(image_prompt_instruction="a cat programmer logo")
        result = image_prompt_node(state)

        assert "image_prompt_result" in result
        assert "cat" in result["image_prompt_result"].lower()
        assert result["_current_node"] == "image_prompt_generator"
        assert len(result["_rag_trace"]) >= 1

    def test_falls_back_to_default_instruction(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_prompt as mod
        monkeypatch.setattr(mod, "ChatOpenAI", _FakeChatOpenAI)
        _FakeChatOpenAI.responses = ["Default cat logo prompt"]

        state = _make_state(image_prompt_instruction="")
        result = image_prompt_node(state)
        assert result["image_prompt_result"] == "Default cat logo prompt"

    def test_includes_feedback_in_prompt(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_prompt as mod
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _FakeResponse("Improved prompt")
        monkeypatch.setattr(mod, "ChatOpenAI", lambda *a, **kw: mock_llm)

        state = _make_state(
            image_prompt_instruction="cat logo",
            human_feedback_image_prompt_generator="too dark, make it brighter",
        )
        image_prompt_node(state)

        call_args = mock_llm.invoke.call_args[0][0]
        system_msg = [m for m in call_args if hasattr(m, "content") and "IMPORTANT USER FEEDBACK" in m.content]
        assert len(system_msg) == 1
        assert "too dark" in system_msg[0].content


# ═══════════════════════════════════════════════════════
#  image_generator_node
# ═══════════════════════════════════════════════════════

class TestImageGeneratorNode:
    def test_uses_existing_prompt(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_generator as mod
        monkeypatch.setattr(mod, "_call_openrouter_image", lambda prompt, timeout=120: ("http://example.com/img.png", {"prompt_tokens": 10, "completion_tokens": 5}))

        state = _make_state(
            draft_copy_de="Great post about cats",
            image_prompt_result="A cat with a laptop",
        )
        result = image_generator_node(state)
        assert result["image_url"] == "http://example.com/img.png"
        assert result["_current_node"] == "image_generator"

    def test_generates_prompt_when_missing(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_generator as mod
        monkeypatch.setattr(mod, "_call_openrouter_image", lambda prompt, timeout=120: ("http://example.com/img.png", None))
        monkeypatch.setattr(mod, "_generate_image_prompt", lambda source, feedback="": "Generated prompt from draft")

        state = _make_state(draft_copy_de="Bitcoin HODL cat design")
        result = image_generator_node(state)
        assert result["image_url"] == "http://example.com/img.png"
        assert result["image_prompt_result"] == "Generated prompt from draft"

    def test_handles_image_failure(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_generator as mod
        monkeypatch.setattr(mod, "_call_openrouter_image", lambda prompt, timeout=120: (None, None))
        monkeypatch.setattr(mod, "_generate_image_prompt", lambda source, feedback="": "prompt")

        state = _make_state(draft_copy_de="Some draft", image_prompt_result="Existing prompt")
        result = image_generator_node(state)
        assert result["image_url"] == ""
        assert "image_prompt_result" not in result  # not saved if no URL

    def test_fallback_when_no_draft_no_prompt(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_generator as mod
        monkeypatch.setattr(mod, "_call_openrouter_image", lambda prompt, timeout=120: ("http://img.url", None))

        state = _make_state()
        result = image_generator_node(state)
        assert result["image_url"] == "http://img.url"

    def test_save_base64_image_success(self, monkeypatch, tmp_path):
        img_data = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        monkeypatch.setattr("pathlib.Path.mkdir", lambda self, parents=False, exist_ok=False: None)
        monkeypatch.setattr("pathlib.Path.write_bytes", lambda self, data: None)
        monkeypatch.setenv("API_BASE_URL", "http://localhost:8000")
        url = _save_base64_image(img_data)
        assert url is not None
        assert url.startswith("http://localhost:8000/static/images/")

    def test_save_base64_image_invalid_data(self):
        assert _save_base64_image("not-an-image") is None

    def test_save_base64_image_empty(self):
        assert _save_base64_image("") is None

    def test_generate_image_prompt_calls_llm(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_generator as mod
        monkeypatch.setattr(mod, "ChatOpenAI", _FakeChatOpenAI)
        _FakeChatOpenAI.responses = ["A cat mining Bitcoin on a laptop"]
        result = _generate_image_prompt("Bitcoin cat post")
        assert "Bitcoin" in result or "cat" in result

    def test_generate_image_prompt_with_feedback(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.image_generator as mod
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _FakeResponse("Improved: cat with glasses")
        monkeypatch.setattr(mod, "ChatOpenAI", lambda *a, **kw: mock_llm)

        result = _generate_image_prompt("Old post", feedback="Make it funnier")
        call_args = mock_llm.invoke.call_args[0][0]
        system_msg = [m for m in call_args if hasattr(m, "content") and "IMPORTANT USER FEEDBACK" in m.content]
        assert len(system_msg) == 1
        assert "Make it funnier" in system_msg[0].content


# ═══════════════════════════════════════════════════════
#  seo_node
# ═══════════════════════════════════════════════════════

class TestSeoNode:
    def test_skips_when_no_product_data(self):
        state = _make_state(product_skus=[], product_context=[])
        result = seo_node(state)
        assert result["_current_node"] == "seo_generator"

    def test_generates_seo_with_product_context(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.seo as mod
        monkeypatch.setattr(mod, "ChatOpenAI", _FakeChatOpenAI)
        _FakeChatOpenAI.responses = [json.dumps({
            "seo_title": "Bitcoin Cat Tee | The Geek Cat",
            "focus_keyword": "Bitcoin t-shirt",
            "secondary_keywords": ["crypto shirt", "cat tee"],
            "meta_description": "Lustiges Bitcoin Motiv auf 100% Baumwolle",
            "seo_description": "## Bitcoin Cat Tee\n\nThis is a 600+ word description..." + "x" * 600,
            "url_slug": "bitcoin-cat-tee",
            "alt_text": "Cat holding Bitcoin on t-shirt",
            "score_estimation": "90/100",
        })]

        state = _make_state(
            product_skus=["BTC-001"],
            product_context=["SKU=BTC-001 | NAME=Bitcoin Tee | CATEGORY=t-shirt"],
            draft_copy_de="Great Bitcoin cat shirt!",
        )
        result = seo_node(state)
        assert result["seo_title"] == "Bitcoin Cat Tee | The Geek Cat"
        assert "Bitcoin" in result["seo_keywords"][0]
        assert result["url_slug"] == "bitcoin-cat-tee"
        assert result["_current_node"] == "seo_generator"

    def test_includes_feedback(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.seo as mod
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _FakeResponse(json.dumps({
            "seo_title": "T", "focus_keyword": "k", "secondary_keywords": [],
            "meta_description": "d", "seo_description": "d", "url_slug": "s", "alt_text": "a",
        }))
        monkeypatch.setattr(mod, "ChatOpenAI", lambda *a, **kw: mock_llm)

        state = _make_state(
            product_skus=["SKU-1"],
            product_context=["product"],
            human_feedback_seo_generator="keyword too generic",
        )
        seo_node(state)
        call_args = mock_llm.invoke.call_args[0][0]
        system_msg = [m for m in call_args if hasattr(m, "content") and "IMPORTANT USER FEEDBACK" in m.content]
        assert len(system_msg) >= 1
        assert "keyword too generic" in system_msg[0].content

    def test_handles_json_in_code_block(self, monkeypatch):
        monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
        import backend.graph.nodes.seo as mod
        mock_llm = MagicMock()
        mock_llm.invoke.return_value = _FakeResponse(
            "```json\n{\"seo_title\": \"Code Block Title\", \"focus_keyword\": \"code\", "
            "\"secondary_keywords\": [], \"meta_description\": \"desc\", "
            "\"seo_description\": \"desc\", \"url_slug\": \"slug\", \"alt_text\": \"alt\"}\n```"
        )
        monkeypatch.setattr(mod, "ChatOpenAI", lambda *a, **kw: mock_llm)

        state = _make_state(product_skus=["S1"], product_context=["p"])
        result = seo_node(state)
        assert result["seo_title"] == "Code Block Title"


# ═══════════════════════════════════════════════════════
#  publisher_node
# ═══════════════════════════════════════════════════════

class TestPublisherNode:
    def test_skips_when_not_approved(self):
        state = _make_state(approval_status="pending", draft_copy_de="Draft content")
        result = publisher_node(state)
        assert result["publication_result"]["success"] is False
        assert "Not approved" in result["publication_result"]["error"]
        assert result["_current_node"] == "publisher"

    def test_skips_when_no_status(self):
        state = _make_state(draft_copy_de="Draft content")
        result = publisher_node(state)
        assert result["publication_result"]["success"] is False

    def test_publishes_when_approved(self, monkeypatch):
        import backend.graph.nodes.publisher as mod
        fake_result = {"success": True, "platform": "instagram", "post_id": "123", "simulated": True}
        monkeypatch.setattr(mod, "simulate_post", lambda platform, content, user_id: fake_result)

        state = _make_state(approval_status="approved", draft_copy_de="Final approved copy")
        result = publisher_node(state)
        assert result["publication_result"]["success"] is True
        assert result["publication_result"]["platform"] == "instagram"
        assert result["_current_node"] == "publisher"

    def test_publishes_with_platform_from_metadata(self, monkeypatch):
        import backend.graph.nodes.publisher as mod
        fake_result = {"success": True, "platform": "facebook", "post_id": "456"}
        monkeypatch.setattr(mod, "simulate_post", lambda platform, content, user_id: fake_result)

        state = _make_state(
            approval_status="approved",
            draft_copy_de="Post content",
            copy_metadata={"platform": "facebook"},
        )
        result = publisher_node(state)
        assert result["publication_result"]["platform"] == "facebook"
