"""The MCP server, exercised through a real MCP client connected in-process (in-memory Qdrant, fake models)."""
import dataclasses
import json

import pytest
from mcp import Client

from semantic_rag import ingest, mcp_server, router, settings

DOC_A = "# Caching\n\n" + "HTTP caches store responses. The no-store directive forbids storing responses. " * 8
DOC_B = "# Tables\n\n" + "Delta Lake checkpoints live in the delta log directory of the table. " * 8


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def indexed(tmp_path, memory_qdrant, monkeypatch):
    (tmp_path / "a.md").write_text(DOC_A, encoding="utf-8")
    (tmp_path / "b.md").write_text(DOC_B, encoding="utf-8")
    patched = dataclasses.replace(settings.get_settings(), docs_dirs=[tmp_path], chunk_tokens=60,
                                  chunk_overlap_tokens=0, min_relevance=0.3)
    for mod in ("ingest", "cache", "index_meta", "retrieval", "pipeline", "router", "catalog", "embeddings",
                "qdrant_db", "settings"):
        m = __import__(f"semantic_rag.{mod}", fromlist=["get_settings"])
        if hasattr(m, "get_settings"):
            monkeypatch.setattr(m, "get_settings", lambda: patched)
    ingest.ingest()
    monkeypatch.setattr(mcp_server, "_startup_error", [])
    monkeypatch.setattr(mcp_server, "_warmup_started", True)  # tests skip the background warm-up
    mcp_server._ready.set()
    monkeypatch.setattr(mcp_server.telemetry, "log_request", lambda record: None)
    return tmp_path


def _structured(result):
    assert not result.is_error, result.content
    return result.structured_content


@pytest.mark.anyio
async def test_lists_tools_resource_and_prompt(indexed):
    async with Client(mcp_server.server) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
        assert set(tools) == {"ask_documents", "search_documents", "list_documents", "ingest_documents"}
        assert tools["search_documents"].annotations.read_only_hint is True
        assert "question" in tools["ask_documents"].input_schema["properties"]
        assert [str(r.uri) for r in (await client.list_resources()).resources] == ["rag://documents"]
        assert [p.name for p in (await client.list_prompts()).prompts] == ["grounded_answer"]


@pytest.mark.anyio
async def test_search_returns_passages_from_the_right_document(indexed):
    async with Client(mcp_server.server) as client:
        data = _structured(await client.call_tool("search_documents",
                                                  {"query": "What does the no-store directive forbid?"}))
    assert data["relevant_enough"] is True and data["top_document"] == "a.md"
    assert data["passages"] and all(p["file"] == "a.md" for p in data["passages"])


@pytest.mark.anyio
async def test_ask_refuses_without_llm_when_nothing_is_relevant(indexed, monkeypatch):
    monkeypatch.setattr(router, "_call", lambda *a, **k: pytest.fail("LLM must not be called"))
    async with Client(mcp_server.server) as client:
        data = _structured(await client.call_tool("ask_documents", {"question": "Who won the 1990 world cup?"}))
    assert data["status"] == "not_found" and data["sources"] == [] and data["cost_usd"] == 0.0


@pytest.mark.anyio
async def test_ask_returns_cited_answer(indexed, monkeypatch):
    monkeypatch.setattr(router, "_call", lambda model, messages, json_mode=True: {
        "content": '{"answerable": true, "answer": "Storing responses [S1].", "citations": ["S1"]}',
        "prompt_tokens": 10, "completion_tokens": 5, "cost": 0.0})
    async with Client(mcp_server.server) as client:
        data = _structured(await client.call_tool("ask_documents",
                                                  {"question": "What does no-store forbid for HTTP caches?",
                                                   "use_cache": False}))
    assert data["status"] == "answered" and data["answer"] == "Storing responses [S1]."
    assert data["sources"][0]["file"] == "a.md" and data["sources"][0]["label"] == "S1"


@pytest.mark.anyio
async def test_unknown_domain_is_a_clear_tool_error(indexed):
    async with Client(mcp_server.server) as client:
        result = await client.call_tool("search_documents", {"query": "x", "domains": ["astrology"]})
    assert result.is_error and "Valid domains" in result.content[0].text


@pytest.mark.anyio
async def test_catalogue_tool_and_resource_agree(indexed):
    async with Client(mcp_server.server) as client:
        data = _structured(await client.call_tool("list_documents", {}))
        resource = await client.read_resource("rag://documents")
    files = sorted(d["file"] for g in data["domains"] for d in g["documents"])
    assert files == ["a.md", "b.md"]
    assert json.loads(resource.contents[0].text)["corpus_version"] == data["corpus_version"]
