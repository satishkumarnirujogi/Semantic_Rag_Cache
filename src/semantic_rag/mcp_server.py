"""MCP server: exposes the document collection to any MCP-capable AI assistant
(Claude Desktop, Claude Code, Cursor, VS Code, ...).

Tools
  ask_documents     full grounded pipeline: answer with citations, or "not found" (uses OpenRouter)
  search_documents  ranked passages only, no LLM call: the assistant writes the answer itself
  list_documents    indexed documents grouped by domain, plus files that were rejected
  ingest_documents  (re)index the folders in DOCS_DIRS
Resource
  rag://documents   the same catalogue as list_documents
Prompt
  grounded_answer   instructs the assistant to answer only from search_documents results

Run:  python -m semantic_rag.mcp_server                                   (stdio, for desktop assistants)
      python -m semantic_rag.mcp_server --transport streamable-http --port 8765
"""
import argparse
import contextlib
import sys
import threading
from typing import Dict, List, Optional

import anyio
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import BaseModel, Field

from semantic_rag import catalog, pipeline, telemetry
from semantic_rag.cache import ensure_cache_collection
from semantic_rag.embeddings import get_embedder, get_reranker
from semantic_rag.index_meta import read_manifest
from semantic_rag.ingest import ensure_chunks_collection, ingest
from semantic_rag.retrieval import retrieve

TENANT = "mcp"  # cache scope for requests coming through MCP

INSTRUCTIONS = """Searches a private, multi-domain document collection: AI governance & regulation (NIST),
SEC 10-K filings (Apple, Microsoft FY2025), cloud & DevOps (AWS, Kubernetes, RFC 9111, GitHub Actions),
data engineering (Delta Lake, Iceberg, Parquet, Arrow, Spark, Airflow, PostgreSQL), software (Python,
PEP 484, pandas, OpenAPI) and German immigration & student law (English and German).
Use ask_documents for a finished, cited answer, or search_documents to get passages and answer yourself.
Only state what the returned passages support; if the tool reports status "not_found", say the documents
do not contain the answer instead of using outside knowledge."""

_ready = threading.Event()
_warmup_lock = threading.Lock()
_warmup_started = False
_startup_error: List[BaseException] = []


def _warm_up() -> None:
    """Load models and open the index once; tool calls wait for this instead of each paying for it."""
    try:
        telemetry.init_db()
        get_embedder()
        get_reranker()
        ensure_chunks_collection()
        ensure_cache_collection()
    except BaseException as e:  # surfaced on the first tool call, not swallowed
        _startup_error.append(e)
    finally:
        _ready.set()


@contextlib.asynccontextmanager
async def _lifespan(_server):
    # Started here, not before run(): the stdio transport has claimed the real stdout by now and points
    # fd 1 at stderr, so nothing printed while loading can corrupt the protocol stream. Loading runs in the
    # background so the client's handshake is answered immediately.
    global _warmup_started
    with _warmup_lock:
        if not _warmup_started:
            _warmup_started = True
            threading.Thread(target=_warm_up, name="rag-warmup", daemon=True).start()
    yield {}


server = MCPServer(name="semantic-rag", title="Multi-Domain Document RAG", version="3.0",
                   instructions=INSTRUCTIONS, lifespan=_lifespan, log_level="WARNING")


def _blocking(fn, *args, **kwargs):
    _ready.wait()
    if _startup_error:
        raise ToolError(f"RAG server failed to start: {_startup_error[0]}")
    return fn(*args, **kwargs)


async def _run(fn, *args, **kwargs):
    return await anyio.to_thread.run_sync(lambda: _blocking(fn, *args, **kwargs))


def _check_domains(domains: Optional[List[str]]) -> Optional[List[str]]:
    if not domains:
        return None
    known = catalog.domains()
    unknown = [d for d in domains if d not in known]
    if unknown:
        raise ToolError(f"Unknown domain(s) {unknown}. Valid domains: {sorted(known)}")
    return domains


# ---------------------------------------------------------------- result models

class Source(BaseModel):
    label: str = Field(description="Citation label used in the answer, e.g. S1")
    document: str = Field(description="Document title")
    file: str
    domain: str
    location: str = Field(description="Page number or section path")
    relevance: float


class AskResult(BaseModel):
    status: str = Field(description="answered | cache_hit | not_found")
    answer: str
    domain: str = Field(description="Detected domain of the question (empty when not found)")
    primary_document: str
    sources: List[Source]
    model: str
    cost_usd: float
    latency_ms: float


class Passage(BaseModel):
    rank: int
    document: str
    file: str
    domain: str
    location: str
    relevance: float = Field(description="Cross-encoder relevance, 0-1")
    text: str


class SearchResult(BaseModel):
    query: str
    detected_domain: str
    top_document: str
    relevant_enough: bool = Field(description="False means nothing in the collection is likely to answer this")
    passages: List[Passage]


class DocumentInfo(BaseModel):
    file: str
    title: str
    format: str
    language: str
    chunks: int


class DomainInfo(BaseModel):
    domain: str
    label: str
    documents: List[DocumentInfo]


class Catalogue(BaseModel):
    corpus_version: str
    total_chunks: int
    domains: List[DomainInfo]
    rejected_files: Dict[str, str] = Field(description="Files not indexed, with the reason")


class IngestResult(BaseModel):
    corpus_version: str
    indexed: List[str]
    unchanged: List[str]
    removed: List[str]
    rejected: Dict[str, str]
    total_chunks: int
    cache_cleared: bool
    seconds: float


def _catalogue() -> Catalogue:
    manifest = read_manifest(fresh=True) or {}
    grouped: Dict[str, DomainInfo] = {}
    for name, info in sorted(manifest.get("files", {}).items()):
        d = grouped.setdefault(info["domain"], DomainInfo(domain=info["domain"],
                                                          label=catalog.domain_label(info["domain"]), documents=[]))
        d.documents.append(DocumentInfo(file=name, title=info["title"], format=info["format"],
                                        language=info["language"], chunks=info["chunks"]))
    return Catalogue(corpus_version=manifest.get("corpus_version", "none"),
                     total_chunks=manifest.get("total_chunks", 0), domains=list(grouped.values()),
                     rejected_files={k: v["reason"] for k, v in manifest.get("rejected", {}).items()})


# ---------------------------------------------------------------- tools

@server.tool(
    title="Ask the documents",
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=True),
    description=(
        "Answer a question from the indexed documents with citations. Retrieval finds the right domain "
        "and document; the answer uses only those passages. Returns status 'not_found' (and no answer) "
        "when the documents do not contain it - relay that instead of answering from general knowledge. "
        "English and German. Optional `domains` restricts the search (see list_documents)."
    ),
)
async def ask_documents(question: str, domains: Optional[List[str]] = None, use_cache: bool = True) -> AskResult:
    domains = _check_domains(domains)
    r = await _run(pipeline.answer, question, tenant_id=TENANT, use_cache=use_cache, domains=domains)
    if r.status == pipeline.STATUS_ERROR:
        raise ToolError(f"Answer generation failed: {r.error or 'unknown error'}")
    return AskResult(
        status=r.status, answer=r.answer, domain=r.domain_label, primary_document=r.primary_document,
        sources=[Source(label=s.get("label", ""), document=s.get("title") or s.get("source", ""),
                        file=s.get("source", ""), domain=catalog.domain_label(s.get("domain", "")),
                        location=s.get("location") or "", relevance=float(s.get("score", 0.0)))
                 for s in r.sources],
        model=r.model_used, cost_usd=r.cost, latency_ms=r.latency_ms,
    )


@server.tool(
    title="Search the documents",
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    description=(
        "Find the most relevant passages for a query without generating an answer (no LLM cost). "
        "Hybrid search + reranking, restricted to the best-matching document(s). Answer only from the "
        "returned passages and cite document + location; if `relevant_enough` is false, say the documents "
        "do not cover the question."
    ),
)
async def search_documents(query: str, domains: Optional[List[str]] = None, top_k: int = 6) -> SearchResult:
    from semantic_rag.settings import get_settings

    domains = _check_domains(domains)
    top_k = max(1, min(int(top_k), 20))

    def run() -> SearchResult:
        res = retrieve(query, get_embedder().encode_query(query), domains=domains, context_k=top_k)
        passages = [Passage(rank=i, document=c.get("title", c["source"]), file=c["source"],
                            domain=catalog.domain_label(c.get("domain", "")), location=c.get("location") or "",
                            relevance=round(float(c["score"]), 4), text=c.get("text", ""))
                    for i, c in enumerate(res.context, start=1)]
        return SearchResult(query=query, detected_domain=res.domain_label, top_document=res.primary_document,
                            relevant_enough=res.top_relevance >= get_settings().min_relevance,
                            passages=passages)

    return await _run(run)


@server.tool(
    title="List indexed documents",
    annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False),
    description="List the indexed documents grouped by domain (domain keys work as `domains` filters), "
                "plus files that could not be indexed and why.",
)
async def list_documents() -> Catalogue:
    return await _run(_catalogue)


@server.tool(
    title="Re-index documents",
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True,
                                openWorldHint=False),
    description=(
        "Index new or changed files from the configured document folders (DOCS_DIRS). Incremental: unchanged "
        "files are skipped. reset=true rebuilds the whole index (slow: tens of minutes on CPU)."
    ),
)
async def ingest_documents(reset: bool = False) -> IngestResult:
    report = await _run(ingest, reset=reset)
    return IngestResult(**{k: v for k, v in report.as_dict().items() if k in IngestResult.model_fields})


# ---------------------------------------------------------------- resource & prompt

@server.resource("rag://documents", name="documents", title="Document catalogue", mime_type="application/json",
              description="Indexed documents grouped by domain, with rejected files.")
async def documents_resource() -> str:
    return (await _run(_catalogue)).model_dump_json(indent=2)


@server.prompt(title="Grounded answer", description="Answer a question strictly from the document collection.")
def grounded_answer(question: str) -> str:
    return (
        f"Answer this question using only the document collection: {question}\n\n"
        "1. Call search_documents with the question.\n"
        "2. If relevant_enough is false, or the passages do not contain the answer, reply exactly: "
        "\"I couldn't find an answer to this question in the indexed documents.\"\n"
        "3. Otherwise answer concisely in the question's language, using only facts from the passages, "
        "and cite each fact as (document, location). Do not add outside knowledge."
    )


# ---------------------------------------------------------------- entry point

def main() -> None:
    parser = argparse.ArgumentParser(description="Run the document RAG as an MCP server.")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP only. Keep 127.0.0.1 unless you add auth.")
    parser.add_argument("--port", type=int, default=8765, help="HTTP only")
    args = parser.parse_args()

    if args.transport == "stdio":
        server.run("stdio")
    else:
        print(f"MCP endpoint: http://{args.host}:{args.port}/mcp", file=sys.stderr)
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
