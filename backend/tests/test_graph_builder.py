"""Tests for graph builder conditions and entry router."""

from backend.graph.conditions import (
    should_generate_image,
    _image_generator_router,
    should_run_copywriter,
    _seo_generator_router,
    has_published,
)
from backend.graph.builder import _entry_router


def _state(**overrides) -> dict:
    base = {
        "image_url": None,
        "image_generation_requested": None,
        "_entry_node": "",
        "draft_copy_de": "",
        "image_prompt_result": None,
        "approval_status": None,
        "run_copywriter_requested": None,
        "_current_node": "",
    }
    base.update(overrides)
    return base


# ═══════════════════════════════════════════════════════
#  _entry_router
# ═══════════════════════════════════════════════════════

class TestEntryRouter:
    def test_routes_to_research_by_default(self):
        assert _entry_router(_state()) == "research"

    def test_routes_to_image_prompt_when_set(self):
        s = _state(_current_node="image_prompt_generator")
        assert _entry_router(s) == "image_prompt_generator"

    def test_routes_to_research_when_other_node_set(self):
        s = _state(_current_node="copywriter")
        assert _entry_router(s) == "research"


# ═══════════════════════════════════════════════════════
#  should_generate_image
# ═══════════════════════════════════════════════════════

class TestShouldGenerateImage:
    def test_skip_when_not_requested(self):
        assert should_generate_image(_state()) == "skip_image"

    def test_generate_when_url_exists(self):
        s = _state(image_url="http://example.com/img.png")
        assert should_generate_image(s) == "image_generator"

    def test_generate_when_requested(self):
        s = _state(image_generation_requested=True)
        assert should_generate_image(s) == "image_generator"

    def test_generate_when_both_set(self):
        s = _state(image_url="http://img.url", image_generation_requested=True)
        assert should_generate_image(s) == "image_generator"


# ═══════════════════════════════════════════════════════
#  _image_generator_router
# ═══════════════════════════════════════════════════════

class TestImageGeneratorRouter:
    def test_ends_when_entry_is_copywriter(self):
        s = _state(_entry_node="copywriter")
        assert _image_generator_router(s) == "end"

    def test_routes_to_seo_from_image_prompt_without_draft(self):
        s = _state(_entry_node="image_prompt_generator")
        assert _image_generator_router(s) == "seo_generator"

    def test_ends_when_both_draft_and_prompt_exist_second_pass(self):
        s = _state(
            _entry_node="image_prompt_generator",
            draft_copy_de="Draft exists",
            image_prompt_result="Prompt exists",
        )
        assert _image_generator_router(s) == "end"

    def test_ends_when_unknown_entry(self):
        s = _state(_entry_node="unknown")
        assert _image_generator_router(s) == "end"

    def test_ends_when_no_entry(self):
        s = _state(_entry_node="")
        assert _image_generator_router(s) == "end"


# ═══════════════════════════════════════════════════════
#  should_run_copywriter
# ═══════════════════════════════════════════════════════

class TestShouldRunCopywriter:
    def test_ends_when_not_requested(self):
        assert should_run_copywriter(_state()) == "end"

    def test_runs_when_requested(self):
        s = _state(run_copywriter_requested=True)
        assert should_run_copywriter(s) == "copywriter"


# ═══════════════════════════════════════════════════════
#  _seo_generator_router
# ═══════════════════════════════════════════════════════

class TestSeoGeneratorRouter:
    def test_flow_a_ends_at_human_feedback(self):
        s = _state(_entry_node="copywriter", approval_status=None)
        assert _seo_generator_router(s) == "human_feedback"

    def test_flow_a_publishes_when_approved(self):
        s = _state(_entry_node="copywriter", approval_status="approved")
        assert _seo_generator_router(s) == "publisher"

    def test_flow_b_ends_default(self):
        s = _state(_entry_node="image_prompt_generator")
        assert _seo_generator_router(s) == "end"

    def test_flow_b_runs_copywriter_when_requested(self):
        s = _state(_entry_node="image_prompt_generator", run_copywriter_requested=True)
        assert _seo_generator_router(s) == "copywriter"

    def test_flow_a_pending_returns_human_feedback(self):
        s = _state(_entry_node="copywriter", approval_status="pending")
        assert _seo_generator_router(s) == "human_feedback"

    def test_flow_a_rejected_returns_human_feedback(self):
        s = _state(_entry_node="copywriter", approval_status="rejected")
        assert _seo_generator_router(s) == "human_feedback"


# ═══════════════════════════════════════════════════════
#  has_published
# ═══════════════════════════════════════════════════════

class TestHasPublished:
    def test_always_ends(self):
        assert has_published(_state()) == "end"
        assert has_published(_state(approval_status="approved")) == "end"
        assert has_published(_state(draft_copy_de="anything")) == "end"
