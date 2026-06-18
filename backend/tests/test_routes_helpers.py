"""Tests for pure helper functions extracted from routes.py.

Tests for content_utils, relevance, and message_utils modules.
"""

import json
from types import SimpleNamespace

from backend.api.message_utils import (
    build_thread_payload, compute_suggestions, compose_copy_from_parts,
    derive_thread_title_from_messages, extract_sources,
    filter_internal_user_messages, format_recent_conversation,
    latest_assistant_text, merge_thread_messages, normalize_thread_messages,
    sanitize_title_seed, _coerce_plain_assistant_content,
    _extract_state_messages, _strip_leading_user_echo,
)
from backend.api.content_utils import (
    html_to_text, extract_urls, encode_sse, stream_chunks, detect_language,
)
from backend.api.relevance import (
    is_geekcat_related, is_creation_request, has_product_context,
    determine_evaluation_target_node,
)


# ═══════════════════════════════════════════════════════
#  _is_geekcat_related
# ═══════════════════════════════════════════════════════

class TestIsGeekcatRelated:
    def test_geekcat_keywords_return_true(self):
        assert is_geekcat_related("camiseta de gato programador")

    def test_irrelevant_topics_return_false(self):
        assert not is_geekcat_related("try this recipe for pasta")
        assert not is_geekcat_related("hospital surgery recovery")

    def test_empty_or_short_text_returns_true(self):
        assert is_geekcat_related("")
        assert is_geekcat_related("ab")

    def test_sports_return_false(self):
        assert not is_geekcat_related("football match result today")

    def test_politics_return_false(self):
        assert not is_geekcat_related("election campaign speech")

    def test_health_return_false(self):
        assert not is_geekcat_related("hospital surgery recovery")

    def test_known_domain_allowed(self):
        assert is_geekcat_related("check out thegeekcat.de for merch")

    def test_mixed_content_with_relevant_keyword(self):
        assert is_geekcat_related("I like cats and programming")

    def test_german_geek_content(self):
        assert is_geekcat_related("Programmierer Humor und Katzen")

    def test_english_merchandise(self):
        assert is_geekcat_related("funny cat t-shirt design")


# ═══════════════════════════════════════════════════════
#  _detect_language
# ═══════════════════════════════════════════════════════

class TestDetectLanguage:
    def test_german_with_umlauts(self):
        assert detect_language("äöüß") == "de"

    def test_spanish_with_accents(self):
        assert detect_language("ññ") == "es"
        assert detect_language("crea una publicación") == "es"
        assert detect_language("necesito un diseño") == "es"

    def test_english_default(self):
        assert detect_language("hello world") == "en"

    def test_empty_defaults_to_english(self):
        assert detect_language("") == "en"


# ═══════════════════════════════════════════════════════
#  _is_creation_request
# ═══════════════════════════════════════════════════════

class TestIsCreationRequest:
    def test_create_post(self):
        assert is_creation_request("Create a post for Instagram")

    def test_german_erstelle(self):
        assert is_creation_request("Erstelle einen Beitrag für Social Media")

    def test_spanish_crea(self):
        assert is_creation_request("Crea una publicación para Instagram")

    def test_generate_image(self):
        assert is_creation_request("Genera una imagen de un gato")

    def test_seo_request(self):
        assert is_creation_request("Generate SEO metadata for my product")

    def test_non_creation(self):
        assert not is_creation_request("Was ist der Bitcoin Kurs heute?")

    def test_empty(self):
        assert not is_creation_request("")


# ═══════════════════════════════════════════════════════
#  _has_product_context
# ═══════════════════════════════════════════════════════

class TestHasProductContext:
    def test_no_thread_dict_uses_instruction(self):
        assert has_product_context(None, "some instruction")
        assert not has_product_context(None, "")

    def test_image_prompt_message_is_sufficient(self):
        thread = {"messages": [{"is_image_prompt": True}]}
        assert has_product_context(thread)

    def test_image_url_message(self):
        thread = {"messages": [{"image_url": "http://img.url"}]}
        assert has_product_context(thread)

    def test_uploaded_image_url_in_thread(self):
        thread = {"uploaded_image_url": "http://img.url"}
        assert has_product_context(thread)

    def test_product_context_in_thread(self):
        thread = {"product_context": ["some product"]}
        assert has_product_context(thread)

    def test_product_skus_in_thread(self):
        thread = {"product_skus": ["SKU-1"]}
        assert has_product_context(thread)

    def test_url_in_instruction(self):
        assert has_product_context({"messages": []}, "https://thegeekcat.de/product/test")

    def test_no_context_returns_false(self):
        assert not has_product_context({"messages": []}, "")

    def test_instruction_alone_not_product_context(self):
        assert not has_product_context({"messages": []}, "generate seo")


# ═══════════════════════════════════════════════════════
#  _extract_messages
# ═══════════════════════════════════════════════════════

class TestExtractMessages:
    def test_maps_human_to_user(self):
        values = {"messages": [SimpleNamespace(type="human", content="Hi")]}
        result = _extract_state_messages(values)
        assert result[0]["role"] == "user"

    def test_maps_ai_to_assistant(self):
        values = {"messages": [SimpleNamespace(type="ai", content="Hello")]}
        result = _extract_state_messages(values)
        assert result[0]["role"] == "assistant"

    def test_skips_tool_messages(self):
        values = {
            "messages": [
                SimpleNamespace(type="human", content="Hi"),
                SimpleNamespace(type="tool", content="tool result"),
                SimpleNamespace(type="ai", content="Response"),
            ]
        }
        result = _extract_state_messages(values)
        assert len(result) == 2

    def test_skips_internal_user_messages(self):
        values = {
            "messages": [
                SimpleNamespace(type="human", content="Hi"),
                SimpleNamespace(type="human", content="Bitte regeneriere den copy"),
                SimpleNamespace(type="ai", content="New version"),
            ]
        }
        result = _extract_state_messages(values)
        assert len(result) == 2  # Hi + New version

    def test_creates_synthetic_assistant_from_image_prompt(self):
        values = {
            "messages": [SimpleNamespace(type="human", content="Logo please")],
            "image_prompt_result": "A cat with glasses prompt",
        }
        result = _extract_state_messages(values)
        assert any(m["role"] == "assistant" for m in result)
        assert any(m.get("is_image_prompt") for m in result if m["role"] == "assistant")

    def test_attaches_image_url_to_last_assistant(self):
        values = {
            "messages": [
                SimpleNamespace(type="human", content="Hi"),
                SimpleNamespace(type="ai", content="Response"),
            ],
            "image_url": "http://img.url",
        }
        result = _extract_state_messages(values)
        last = [m for m in result if m["role"] == "assistant"][-1]
        assert last["image_url"] == "http://img.url"


# ═══════════════════════════════════════════════════════
#  _compute_suggestions
# ═══════════════════════════════════════════════════════

class TestComputeSuggestions:
    def test_nothing_no_suggestions(self):
        assert compute_suggestions({}) == []

    def test_has_draft_shows_image_prompt_and_seo_and_trends(self):
        state = {"draft_copy_de": "Draft text", "product_skus": ["S1"]}
        suggestions = compute_suggestions(state)
        actions = [s["action"] for s in suggestions]
        assert "generate_image_prompt" in actions
        assert "generate_seo" in actions
        assert "research_trends" in actions

    def test_has_image_prompt_no_image(self):
        state = {"image_prompt_result": "prompt text", "image_url": ""}
        suggestions = compute_suggestions(state)
        actions = [s["action"] for s in suggestions]
        assert "generate_image" in actions
        assert "generate_seo" in actions
        assert "create_post" in actions

    def test_has_image_no_seo(self):
        state = {"image_url": "http://img.url", "seo_title": ""}
        suggestions = compute_suggestions(state)
        actions = [s["action"] for s in suggestions]
        assert "generate_seo" in actions
        assert "create_post" in actions

    def test_has_seo_no_draft_no_prompt(self):
        state = {"seo_title": "SEO Title", "draft_copy_de": "", "image_prompt_result": ""}
        suggestions = compute_suggestions(state)
        actions = [s["action"] for s in suggestions]
        assert "generate_image_prompt" in actions
        assert "create_post" in actions

    def test_has_product_no_draft(self):
        state = {"product_skus": ["S1"]}
        suggestions = compute_suggestions(state)
        actions = [s["action"] for s in suggestions]
        assert "create_post" in actions


# ═══════════════════════════════════════════════════════
#  _coerce_plain_assistant_content
# ═══════════════════════════════════════════════════════

class TestCoercePlainAssistantContent:
    def test_plain_text_passthrough(self):
        text = "Just a plain text response"
        assert _coerce_plain_assistant_content(text) == text

    def test_extracts_parts_from_json(self):
        text = json.dumps({"hook": "Hook text", "body": "Body text", "cta": "CTA text", "hashtags": ["#cat", "#geek"]})
        result = _coerce_plain_assistant_content(text)
        assert "Hook text" in result
        assert "Body text" in result
        assert "CTA text" in result
        assert "#cat" in result
        assert "#geek" in result

    def test_extracts_from_code_block(self):
        text = "```json\n{\"hook\": \"H\", \"body\": \"B\", \"cta\": \"C\"}\n```"
        result = _coerce_plain_assistant_content(text)
        assert "H" in result
        assert "B" in result
        assert "C" in result

    def test_empty_returns_empty(self):
        assert _coerce_plain_assistant_content("") == ""

    def test_plain_with_hashtags_only(self):
        text = json.dumps({"hook": "", "body": "", "cta": "", "hashtags": ["#cat"]})
        result = _coerce_plain_assistant_content(text)
        assert "#cat" in result


# ═══════════════════════════════════════════════════════
#  _strip_leading_user_echo
# ═══════════════════════════════════════════════════════

class TestStripLeadingUserEcho:
    def test_strips_matching_first_line(self):
        messages = [{"role": "user", "content": "Create a post about Bitcoin"}]
        text = "Create a post about Bitcoin\n\nHere is your copy..."
        result = _strip_leading_user_echo(text, messages)
        assert "Create a post about Bitcoin" not in result.split("\n")[0]
        assert "Here is your copy" in result

    def test_strips_with_colon(self):
        messages = [{"role": "user", "content": "Copy for hoodie"}]
        text = "Copy for hoodie: here is the content"
        result = _strip_leading_user_echo(text, messages)
        assert "here is the content" in result

    def test_keeps_when_no_match(self):
        messages = [{"role": "user", "content": "Different prompt"}]
        text = "Completely different response text"
        result = _strip_leading_user_echo(text, messages)
        assert result == "Completely different response text"

    def test_empty_messages_returns_unchanged(self):
        assert _strip_leading_user_echo("Some text", []) == "Some text"


# ═══════════════════════════════════════════════════════
#  _sanitize_title_seed
# ═══════════════════════════════════════════════════════

class TestSanitizeTitleSeed:
    def test_removes_spanish_prefixes(self):
        result = sanitize_title_seed("Necesito un post para Instagram")
        assert "un post para instagram" in result.lower()

    def test_removes_german_prefixes(self):
        assert "Social Media Beitrag" in sanitize_title_seed("Erstelle einen Social Media Beitrag")

    def test_removes_english_prefixes(self):
        assert "marketing post" in sanitize_title_seed("Create a marketing post")

    def test_capitalizes_first_letter(self):
        result = sanitize_title_seed("post para instagram")
        assert result[0].isupper()

    def test_empty_returns_empty(self):
        assert sanitize_title_seed("") == ""

    def test_whitespace_only_returns_empty(self):
        assert sanitize_title_seed("   ") == ""


# ═══════════════════════════════════════════════════════
#  _derive_thread_title_from_messages
# ═══════════════════════════════════════════════════════

class TestDeriveThreadTitle:
    def test_single_user_message(self):
        messages = [{"role": "user", "content": "Necesito copy para Bitcoin"}]
        title = derive_thread_title_from_messages(messages)
        assert "Bitcoin" in title

    def test_joins_first_and_last_with_pipe(self):
        messages = [
            {"role": "user", "content": "Primer mensaje"},
            {"role": "assistant", "content": "Respuesta"},
            {"role": "user", "content": "Ultimo mensaje"},
        ]
        title = derive_thread_title_from_messages(messages)
        assert "Primer mensaje" in title
        assert "Ultimo mensaje" in title
        assert "|" in title

    def test_truncates_long_titles(self):
        messages = [{"role": "user", "content": "A" * 100}]
        title = derive_thread_title_from_messages(messages)
        assert len(title) <= 75  # max_len=72 + 3 for "..."

    def test_no_user_messages_returns_default(self):
        assert derive_thread_title_from_messages([]) == "Konversation"
        assert derive_thread_title_from_messages([{"role": "assistant", "content": "Hi"}]) == "Konversation"


# ═══════════════════════════════════════════════════════
#  _html_to_text
# ═══════════════════════════════════════════════════════

class TestHtmlToText:
    def test_strips_html_tags(self):
        assert html_to_text("<p>Hello</p>") == "Hello"

    def test_converts_br_to_newline(self):
        result = html_to_text("Line1<br>Line2")
        assert "\n" in result

    def test_removes_scripts(self):
        result = html_to_text("Hello<script>alert('x')</script>World")
        assert "Hello" in result
        assert "World" in result
        assert "alert" not in result

    def test_empty_returns_empty(self):
        assert html_to_text("") == ""

    def test_plain_text_unchanged(self):
        assert html_to_text("Just text") == "Just text"


# ═══════════════════════════════════════════════════════
#  _extract_urls
# ═══════════════════════════════════════════════════════

class TestExtractUrls:
    def test_finds_http_urls(self):
        urls = extract_urls("Check https://thegeekcat.de/product/test for details")
        assert "https://thegeekcat.de/product/test" in urls

    def test_finds_multiple_urls(self):
        text = "Site1: https://example.com/a and Site2: https://example.org/b"
        urls = extract_urls(text)
        assert len(urls) == 2

    def test_no_urls_returns_empty(self):
        assert extract_urls("Just text without URLs") == []

    def test_empty_text_returns_empty(self):
        assert extract_urls("") == []


# ═══════════════════════════════════════════════════════
#  _merge_thread_messages
# ═══════════════════════════════════════════════════════

class TestMergeThreadMessages:
    def test_empty_existing_returns_extracted(self):
        existing = []
        extracted = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}]
        assert merge_thread_messages(existing, extracted) == extracted

    def test_empty_extracted_returns_existing(self):
        existing = [{"role": "user", "content": "Hi"}]
        assert merge_thread_messages(existing, []) == existing

    def test_merges_new_tail_after_overlap(self):
        existing = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        extracted = [
            {"role": "assistant", "content": "Hello"},
            {"role": "user", "content": "Follow up"},
            {"role": "assistant", "content": "Response"},
        ]
        merged = merge_thread_messages(existing, extracted)
        assert len(merged) == 4
        assert merged[-1]["content"] == "Response"

    def test_no_overlap_appends_unique(self):
        existing = [{"role": "user", "content": "Hi"}]
        extracted = [{"role": "assistant", "content": "Response"}]
        merged = merge_thread_messages(existing, extracted)
        assert len(merged) == 2

    def test_complete_duplicate_keeps_existing(self):
        existing = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        extracted = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello"},
        ]
        merged = merge_thread_messages(existing, extracted)
        assert merged == existing


# ═══════════════════════════════════════════════════════
#  _normalize_thread_messages
# ═══════════════════════════════════════════════════════

class TestNormalizeThreadMessages:
    def test_coerces_assistant_content(self):
        messages = [{"role": "assistant", "content": json.dumps({"hook": "H", "body": "B"})}]
        result = normalize_thread_messages(messages)
        assert "H" in result[0]["content"]
        assert "B" in result[0]["content"]

    def test_removes_immediate_duplicates(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "user", "content": "Hi"},
        ]
        result = normalize_thread_messages(messages)
        assert len(result) == 1

    def test_assigns_sequential_ids(self):
        messages = [{"role": "user", "content": "A"}, {"role": "assistant", "content": "B"}]
        result = normalize_thread_messages(messages)
        assert result[0]["id"] == "0"
        assert result[1]["id"] == "1"

    def test_strips_user_echo(self):
        messages = [
            {"role": "user", "content": "Create a post"},
            {"role": "assistant", "content": "Create a post\n\nHere is the copy"},
        ]
        result = normalize_thread_messages(messages)
        assert not result[1]["content"].startswith("Create a post")


# ═══════════════════════════════════════════════════════
#  _extract_sources
# ═══════════════════════════════════════════════════════

class TestExtractSources:
    def test_extracts_from_copy_metadata_sources(self):
        values = {"copy_metadata": {"sources": [{"label": "Source 1", "url": "https://example.com"}]}}
        sources = extract_sources(values)
        assert len(sources) == 1
        assert sources[0]["label"] == "Source 1"

    def test_extracts_from_product_context(self):
        values = {"product_context": ["SKU=SKU-1 | NAME=Bitcoin Tee | CATEGORY=t-shirt"]}
        sources = extract_sources(values)
        assert len(sources) >= 1
        assert sources[0]["type"] == "product"

    def test_deduplicates_by_label_url(self):
        values = {
            "copy_metadata": {"sources": [{"label": "Same", "url": ""}]},
            "product_context": ["NAME=Same"],
        }
        sources = extract_sources(values)
        names = [s["label"] for s in sources]
        assert names.count("Same") == 1

    def test_limits_to_6_sources(self):
        many_sources = [{"label": f"S{i}", "url": f"http://e{i}.com"} for i in range(10)]
        sources = extract_sources({"copy_metadata": {"sources": many_sources}})
        assert len(sources) <= 6


# ═══════════════════════════════════════════════════════
#  _build_thread_payload
# ═══════════════════════════════════════════════════════

class TestBuildThreadPayload:
    def test_active_thread_no_values(self):
        thread = {"id": "t1", "status": "active", "messages": []}
        payload = build_thread_payload(thread)
        assert payload["status"] == "active"

    def test_awaiting_approval_when_draft_exists(self):
        thread = {"id": "t1", "status": "active", "messages": []}
        values = {"draft_copy_de": "Draft text", "copy_metadata": {"hashtags": ["#cat"]}}
        payload = build_thread_payload(thread, values)
        assert payload["status"] == "awaiting_approval"
        assert payload["pending_copy"]["content"] == "Draft text"

    def test_published_when_approved(self):
        thread = {"id": "t1", "status": "active", "messages": []}
        values = {"draft_copy_de": "Approved copy", "approval_status": "approved"}
        payload = build_thread_payload(thread, values)
        assert payload["status"] == "published"

    def test_normalizes_messages(self):
        thread = {"id": "t1", "status": "active", "messages": [{"role": "user", "content": "Hi"}]}
        payload = build_thread_payload(thread)
        assert "id" in payload["messages"][0]


# ═══════════════════════════════════════════════════════
#  _determine_evaluation_target_node
# ═══════════════════════════════════════════════════════

class TestDetermineEvaluationTargetNode:
    def test_copywriter_default(self):
        messages = [{"role": "assistant", "content": "Some post text"}]
        assert determine_evaluation_target_node(messages) == "copywriter"

    def test_image_prompt(self):
        messages = [{"role": "assistant", "content": "🎨 Image prompt result"}]
        assert determine_evaluation_target_node(messages) == "image_prompt_generator"

    def test_image_generator(self):
        messages = [{"role": "assistant", "content": "", "image_url": "http://img.url"}]
        assert determine_evaluation_target_node(messages) == "image_generator"

    def test_is_image_prompt_flag(self):
        messages = [{"role": "assistant", "content": "prompt", "is_image_prompt": True}]
        assert determine_evaluation_target_node(messages) == "image_prompt_generator"

    def test_seo_prefix(self):
        messages = [{"role": "assistant", "content": "🔎 SEO Metadata"}]
        assert determine_evaluation_target_node(messages) == "seo_generator"

    def test_empty_messages_returns_copywriter(self):
        assert determine_evaluation_target_node([]) == "copywriter"


# ═══════════════════════════════════════════════════════
#  _filter_internal_user_messages
# ═══════════════════════════════════════════════════════

class TestFilterInternalUserMessages:
    def test_removes_internal_messages(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "user", "content": "Bitte regeneriere den copy"},
            {"role": "assistant", "content": "OK"},
        ]
        result = filter_internal_user_messages(messages)
        assert len(result) == 2

    def test_keeps_normal_messages(self):
        messages = [{"role": "user", "content": "Normal query"}, {"role": "assistant", "content": "Response"}]
        assert filter_internal_user_messages(messages) == messages


# ═══════════════════════════════════════════════════════
#  _format_recent_conversation
# ═══════════════════════════════════════════════════════

class TestFormatRecentConversation:
    def test_formats_user_assistant_pairs(self):
        messages = [
            {"role": "user", "content": "Hola"},
            {"role": "assistant", "content": json.dumps({"hook": "H", "body": "B"})},
        ]
        result = format_recent_conversation(messages)
        assert "User: Hola" in result
        assert "Assistant:" in result

    def test_empty_messages(self):
        assert format_recent_conversation([]) == ""


# ═══════════════════════════════════════════════════════
#  _compose_copy_from_parts
# ═══════════════════════════════════════════════════════

class TestComposeCopyFromParts:
    def test_composes_full_copy(self):
        text = compose_copy_from_parts({"hook": "H", "body": "B", "cta": "C"}, ["#cat", "#geek"])
        assert "H" in text
        assert "B" in text
        assert "C" in text
        assert "#cat" in text

    def test_handles_empty_parts(self):
        assert compose_copy_from_parts({}) == ""


# ═══════════════════════════════════════════════════════
#  _encode_sse / _stream_chunks / _latest_assistant_text
# ═══════════════════════════════════════════════════════

class TestSseHelpers:
    def test_encode_sse_format(self):
        result = encode_sse("test_event", {"key": "value"})
        assert "event: test_event" in result
        assert '"key": "value"' in result

    def test_stream_chunks_splits_text(self):
        chunks = stream_chunks("abcdefgh", chunk_size=3)
        assert chunks == ["abc", "def", "gh"]

    def test_stream_chunks_empty(self):
        assert stream_chunks("") == []

    def test_latest_assistant_text(self):
        messages = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": ""},
            {"role": "assistant", "content": "Last response"},
        ]
        assert latest_assistant_text(messages) == "Last response"

    def test_latest_assistant_text_empty(self):
        assert latest_assistant_text([]) == ""
