"""Tests for RAG loader seed functions."""

from unittest.mock import MagicMock

from backend.rag.loader import (
    seed_pod_catalog,
    seed_meme_repo,
    seed_brand_guidelines,
    seed_user_rules,
    POD_PRODUCTS,
    MEMES,
    BRAND_GUIDELINES,
)


class TestSeedPodCatalog:
    def test_skips_when_already_seeded(self):
        store = MagicMock()
        store.search_global.return_value = [{"id": "existing"}]
        count = seed_pod_catalog(store)
        assert count == 0
        store.add_global_items.assert_not_called()

    def test_seeds_when_empty(self):
        store = MagicMock()
        store.search_global.return_value = []
        store.add_global_items.return_value = len(POD_PRODUCTS)
        count = seed_pod_catalog(store)
        assert count == len(POD_PRODUCTS)
        store.add_global_items.assert_called_once()


class TestSeedMemeRepo:
    def test_skips_when_already_seeded(self):
        store = MagicMock()
        store.search_global.return_value = [{"id": "existing"}]
        count = seed_meme_repo(store)
        assert count == 0

    def test_seeds_when_empty(self):
        store = MagicMock()
        store.search_global.return_value = []
        store.add_global_items.return_value = len(MEMES)
        count = seed_meme_repo(store)
        assert count == len(MEMES)


class TestSeedBrandGuidelines:
    def test_skips_when_already_seeded(self):
        store = MagicMock()
        store.search_global.return_value = [{"id": "tone"}]
        count = seed_brand_guidelines(store)
        assert count == 0

    def test_seeds_when_empty(self):
        store = MagicMock()
        store.search_global.return_value = []
        store.add_global_items.return_value = len(BRAND_GUIDELINES)
        count = seed_brand_guidelines(store)
        assert count == len(BRAND_GUIDELINES)


class TestSeedUserRules:
    def test_skips_when_all_rules_exist(self):
        store = MagicMock()
        store.search_user_memories.return_value = [
            {"id": "r1", "text": "sarcastic", "metadata": {"key": "tone"}},
            {"id": "r2", "text": "instagram", "metadata": {"key": "preferred_platform"}},
            {"id": "r3", "text": "3x", "metadata": {"key": "posting_frequency"}},
            {"id": "r4", "text": "politics", "metadata": {"key": "excluded_topics"}},
            {"id": "r5", "text": "dark humor", "metadata": {"key": "preferred_meme_style"}},
        ]
        store.add_memory.return_value = "doc-id"
        count = seed_user_rules(store, "user1")
        assert count == 0

    def test_seeds_missing_rules(self):
        store = MagicMock()
        store.search_user_memories.return_value = []  # no existing rules
        store.add_memory.return_value = "doc-id"
        count = seed_user_rules(store, "user1")
        assert count > 0


# ── Data integrity tests ──

class TestDataIntegrity:
    def test_pod_products_have_required_fields(self):
        for product in POD_PRODUCTS:
            assert "text" in product, f"Product {product.get('metadata', {}).get('sku', '?')} missing text"
            assert "metadata" in product
            meta = product["metadata"]
            assert "sku" in meta, f"Product missing SKU"

    def test_memes_have_required_fields(self):
        for meme in MEMES:
            assert "text" in meme
            assert "metadata" in meme

    def test_brand_guidelines_have_required_fields(self):
        for guideline in BRAND_GUIDELINES:
            assert "key" in guideline
            assert "text" in guideline
