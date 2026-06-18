"""Tests for API endpoints in routes.py (non-SSE).

Endpoints that require full graph/middleware integration use minimal fakes.
SSE stream endpoints are not tested here (require async generator iteration).
"""

import os
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.api import routes as R


# ── Fakes ──

class _FakeMiddleware:
    def before_agent(self, state, config):
        state.setdefault("brand_rules", {})
        state.setdefault("ltm_context", [])
        state.setdefault("_rag_trace", [])
        state.setdefault("_analytics_log", [])
        state.setdefault("_entry_node", state.get("_current_node", ""))
        return state

    def after_agent(self, state, config):
        state.pop("_analytics_log", None)
        state.pop("ltm_context", None)
        return state

    def before_model(self, messages, state):
        return messages[-20:]

    def after_model(self, response, state):
        return response

    def wrap_model_call(self, invoke_func, messages, state):
        return invoke_func(messages)

    def wrap_tool_call(self, tool_func, tool_name, args, state):
        if tool_name == "simulate_post" and state.get("approval_status") != "approved":
            raise PermissionError("Cannot publish")
        return tool_func(**args)


class _FakeGraph:
    def __init__(self):
        self._state = {
            "messages": [],
            "approval_status": None,
            "draft_copy_de": "",
            "copy_metadata": {},
            "product_skus": [],
            "product_context": [],
            "trend_insights": "",
            "meme_references": [],
            "_rag_trace": [],
        }

    async def ainvoke(self, initial_state, config):
        self._state.update(initial_state)
        msgs = initial_state.get("messages") or [None]
        prompt = msgs[-1] if msgs else None
        content = getattr(prompt, "content", "") if prompt else ""
        self._state["draft_copy_de"] = f"Borrador para: {content}"
        self._state["copy_metadata"] = {"hashtags": ["#geekcat"]}
        self._state["approval_status"] = "pending"
        self._state["messages"] = initial_state.get("messages", [])
        return dict(self._state)

    async def aget_state(self, config):
        return SimpleNamespace(values=dict(self._state))

    async def astream_events(self, initial_state, config, version="v2"):
        yield {"event": "on_chat_model_stream", "name": "ChatOpenAI",
               "data": {"chunk": SimpleNamespace(content="")}, "metadata": {"langgraph_node": "copywriter"}}
        yield {"event": "on_llm_end", "name": "ChatOpenAI",
               "data": {"output": SimpleNamespace(
                   usage_metadata=None,
                   response_metadata={"model": "gpt-5-mini"},
               )}}


class _FakeMemory:
    def __init__(self):
        self.ltm = MagicMock()
        self.ltm.save.return_value = "doc-id"
        self.ltm.vector_store.get_user_collection.return_value.get.return_value = None
        self.ltm.delete.return_value = None
        self.list_memories = MagicMock(return_value=[])
        self.get_brand_rules = MagicMock(return_value={})
        self.save_brand_rule = MagicMock(return_value=None)
        self.save_analytics = MagicMock(return_value=None)
        self.delete_memory = MagicMock(return_value=None)


# ── Test client builder ──

@pytest.fixture(autouse=True)
def _reset_globals():
    R._service = None
    R._memory = None
    os.environ["DB_PATH"] = tempfile.mktemp(suffix=".db")


def _build_client() -> TestClient:
    os.environ["DB_PATH"] = tempfile.mktemp(suffix=".db")
    R.init_routes(_FakeGraph(), _FakeMiddleware(), _FakeMemory())
    app = FastAPI()
    app.include_router(R.router)
    return TestClient(app)


# ═══════════════════════════════════════════════════════
#  List Threads
# ═══════════════════════════════════════════════════════

class TestListThreads:
    def test_empty_list(self):
        client = _build_client()
        resp = client.get("/api/chat/threads", params={"user_id": "u_test"})
        assert resp.status_code == 200
        assert resp.json() == []

    def test_lists_created_thread(self):
        client = _build_client()
        client.post("/api/chat/threads", json={"user_id": "u_test"})
        resp = client.get("/api/chat/threads", params={"user_id": "u_test"})
        data = resp.json()
        assert len(data) == 1
        assert data[0]["title"] is not None


# ═══════════════════════════════════════════════════════
#  Create Thread
# ═══════════════════════════════════════════════════════

class TestCreateThread:
    def test_creates_thread_with_uuid(self):
        client = _build_client()
        resp = client.post("/api/chat/threads", json={"user_id": "u_test"})
        assert resp.status_code == 200
        data = resp.json()
        assert data["id"] is not None
        assert data["user_id"] == "u_test"
        assert data["status"] == "active"

    def test_creates_multiple_threads(self):
        client = _build_client()
        r1 = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        r2 = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        assert r1["id"] != r2["id"]


# ═══════════════════════════════════════════════════════
#  Get Thread
# ═══════════════════════════════════════════════════════

class TestGetThread:
    def test_gets_existing_thread(self):
        client = _build_client()
        created = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        resp = client.get(f"/api/chat/threads/{created['id']}", params={"user_id": "u_test"})
        assert resp.status_code == 200
        assert resp.json()["id"] == created["id"]

    def test_404_for_missing_thread(self):
        client = _build_client()
        resp = client.get("/api/chat/threads/nonexistent", params={"user_id": "u_test"})
        assert resp.status_code == 404


# ═══════════════════════════════════════════════════════
#  Delete Thread
# ═══════════════════════════════════════════════════════

class TestDeleteThread:
    def test_deletes_existing_thread(self):
        client = _build_client()
        created = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        resp = client.delete(f"/api/chat/threads/{created['id']}", params={"user_id": "u_test"})
        assert resp.status_code == 200
        assert resp.json()["status"] == "deleted"
        # Verify gone
        get_resp = client.get(f"/api/chat/threads/{created['id']}", params={"user_id": "u_test"})
        assert get_resp.status_code == 404

    def test_404_for_missing_delete(self):
        client = _build_client()
        resp = client.delete("/api/chat/threads/nonexistent", params={"user_id": "u_test"})
        assert resp.status_code == 404


# ═══════════════════════════════════════════════════════
#  Send Message (non-streaming)
# ═══════════════════════════════════════════════════════

class TestSendMessage:
    def test_sends_and_gets_draft_back(self):
        client = _build_client()
        thread = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        resp = client.post(
            f"/api/chat/threads/{thread['id']}/messages",
            json={"user_id": "u_test", "content": "Necesito copy para Bitcoin"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "awaiting_approval"
        assert "pending_copy" in data
        assert "Bitcoin" in data["pending_copy"]["content"]

    def test_503_without_graph(self):
        R._service = None
        app = FastAPI()
        app.include_router(R.router)
        client = TestClient(app)
        resp = client.post(
            "/api/chat/threads/t1/messages",
            json={"user_id": "u_test", "content": "test"},
        )
        assert resp.status_code == 503


# ═══════════════════════════════════════════════════════
#  Approve Copy
# ═══════════════════════════════════════════════════════

class TestApproveCopy:
    def test_approve_saves_evaluation(self):
        client = _build_client()
        thread = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        client.post(
            f"/api/chat/threads/{thread['id']}/messages",
            json={"user_id": "u_test", "content": "Genera copy"},
        )
        resp = client.post(
            f"/api/chat/threads/{thread['id']}/approve",
            json={"user_id": "u_test", "edited_copy": "Edited content"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "active"

    def test_approve_404_missing_thread(self):
        client = _build_client()
        resp = client.post("/api/chat/threads/nonexistent/approve", json={"user_id": "u_test"})
        assert resp.status_code == 404


# ═══════════════════════════════════════════════════════
#  Reject Copy
# ═══════════════════════════════════════════════════════

class TestRejectCopy:
    def test_reject_saves_evaluation_with_feedback(self):
        client = _build_client()
        thread = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        client.post(
            f"/api/chat/threads/{thread['id']}/messages",
            json={"user_id": "u_test", "content": "Genera copy"},
        )
        resp = client.post(
            f"/api/chat/threads/{thread['id']}/reject",
            json={"user_id": "u_test", "feedback": "too generic"},
        )
        assert resp.status_code == 200

    def test_reject_404_missing_thread(self):
        client = _build_client()
        resp = client.post("/api/chat/threads/nonexistent/reject", json={"user_id": "u_test"})
        assert resp.status_code == 404


# ═══════════════════════════════════════════════════════
#  Regenerate
# ═══════════════════════════════════════════════════════

class TestRegenerate:
    def test_regenerate_returns_new_copy(self):
        client = _build_client()
        thread = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        client.post(
            f"/api/chat/threads/{thread['id']}/messages",
            json={"user_id": "u_test", "content": "Genera copy"},
        )
        resp = client.post(
            f"/api/chat/threads/{thread['id']}/regenerate",
            json={"user_id": "u_test", "instruction": "nuevo angulo"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "awaiting_approval"
        assert data["pending_copy"]["content"] != ""


# ═══════════════════════════════════════════════════════
#  Memory Endpoints
# ═══════════════════════════════════════════════════════

class TestMemoryEndpoints:
    def test_list_memories_empty(self):
        client = _build_client()
        resp = client.get("/api/memory/u_test")
        assert resp.status_code == 200
        data = resp.json()
        assert data["total"] == 0
        assert data["items"] == []

    def test_get_brand_rules_empty(self):
        client = _build_client()
        resp = client.get("/api/memory/u_test/brand-rules")
        assert resp.status_code == 200
        assert resp.json()["rules"] == {}

    def test_save_brand_rule(self):
        client = _build_client()
        resp = client.post(
            "/api/memory/u_test/brand-rules",
            json={"user_id": "u_test", "key": "tone", "value": "sarcastic"},
        )
        assert resp.status_code == 200
        assert resp.json()["status"] == "saved"

    def test_delete_memory_404_graceful(self):
        client = _build_client()
        resp = client.delete("/api/memory/u_test/nonexistent-id")
        assert resp.status_code == 200

    def test_503_without_memory(self):
        R._memory = None
        app = FastAPI()
        app.include_router(R.router)
        client = TestClient(app)
        resp = client.get("/api/memory/u_test")
        assert resp.status_code == 503


# ═══════════════════════════════════════════════════════
#  Catalog Bulk Load
# ═══════════════════════════════════════════════════════

class TestCatalogBulkLoad:
    def test_bulk_load_empty(self):
        client = _build_client()
        resp = client.post("/api/catalog/products/bulk", json={"items": []})
        assert resp.status_code == 200
        assert resp.json()["loaded"] == 0

    def test_bulk_load_with_items(self, monkeypatch):
        client = _build_client()
        monkeypatch.setattr(R, "load_products_to_catalog", lambda items: len(items))
        resp = client.post(
            "/api/catalog/products/bulk",
            json={"items": [{"text": "Product 1", "metadata": {"sku": "S1"}}]},
        )
        assert resp.status_code == 200
        assert resp.json()["loaded"] == 1


# ═══════════════════════════════════════════════════════
#  Thread State
# ═══════════════════════════════════════════════════════

class TestThreadState:
    def test_get_thread_state(self):
        client = _build_client()
        thread = client.post("/api/chat/threads", json={"user_id": "u_test"}).json()
        client.post(
            f"/api/chat/threads/{thread['id']}/messages",
            json={"user_id": "u_test", "content": "Genera copy"},
        )
        resp = client.get(f"/api/chat/threads/{thread['id']}/state", params={"user_id": "u_test"})
        assert resp.status_code == 200
        data = resp.json()
        assert "status" in data
        assert "messages" in data


# ═══════════════════════════════════════════════════════
#  Upload Image
# ═══════════════════════════════════════════════════════

class TestUploadImage:
    def test_upload_invalid_extension(self):
        client = _build_client()
        resp = client.post(
            "/api/chat/threads/t1/upload-image?user_id=u_test",
            files={"file": ("test.txt", b"content", "text/plain")},
        )
        assert resp.status_code == 400
        assert "Unsupported" in resp.text

    def test_upload_no_filename(self):
        client = _build_client()
        resp = client.post(
            "/api/chat/threads/t1/upload-image?user_id=u_test",
            files={"file": ("", b"content", "image/png")},
        )
        assert resp.status_code in (400, 422)
